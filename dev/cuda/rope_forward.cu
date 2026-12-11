/*
Kernels for RoPE forward (gpt.py apply_rotary_emb, half-split layout), in place on packed GQA qkv.
qkv (B,T, (NH + 2*NKV) * HS): [q: NH heads | k: NKV heads | v: NKV heads], RoPE applies to q and k heads.
Per head, x1 = x[:HS/2], x2 = x[HS/2:]:
y1 =  x1 * cos + x2 * sin
y2 = -x1 * sin + x2 * cos
cos/sin table (T, HS/2): angle = t * base^(-2i/HS), base = 10000

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt rope_forward.cu -o rope_forward

version 1 is thread per rotation pair (b, t, head, i), cos/sin from the precomputed table
./rope_forward 1

version 2 is thread per 4 pairs with 128-bit loads/stores (HS/2 % 4 == 0)
./rope_forward 2

the table is built once by precompute_freqs_kernel in double precision:
--use_fast_math turns float sinf/cosf into low-accuracy intrinsics, bad for angles up to T radians
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void precompute_freqs_cpu(float* cos_t, float* sin_t, int T, int HS, float base) {
    int half = HS / 2;
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < half; i++) {
            // same as gpt.py: fp32 inv_freq and fp32 angle = t * inv_freq, then accurate cos/sin
            float exponent = (float)((double)(2 * i) / HS);
            float inv_freq = (float)(1.0 / (double)(float)pow((double)base, (double)exponent));
            float angle = (float)t * inv_freq;
            cos_t[t * half + i] = (float)cos((double)angle);
            sin_t[t * half + i] = (float)sin((double)angle);
        }
    }
}

void rope_forward_cpu(float* qkv, const float* cos_t, const float* sin_t, int B, int T, int NH, int NKV, int HS) {
    int half = HS / 2;
    int row = (NH + 2 * NKV) * HS;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH + NKV; h++) { // q heads then k heads, contiguous
                float* x = qkv + ((size_t)b * T + t) * row + h * HS;
                for (int i = 0; i < half; i++) {
                    float x1 = x[i];
                    float x2 = x[i + half];
                    float c = cos_t[t * half + i];
                    float s = sin_t[t * half + i];
                    x[i] = x1 * c + x2 * s;
                    x[i + half] = -x1 * s + x2 * c;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// thread per (t, i); double precision so the table is exact to fp32 regardless of fast-math
__global__ void precompute_freqs_kernel(float* cos_t, float* sin_t, int T, int HS, float base) {
    int half = HS / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * half) return;
    int t = idx / half;
    int i = idx % half;
    // fp32 values like torch; divisions done in double then rounded (fast-math fp32 division is approximate)
    float exponent = (float)((double)(2 * i) / HS);
    float inv_freq = (float)(1.0 / (double)(float)pow((double)base, (double)exponent));
    float angle = (float)t * inv_freq;                                     // fp32 product like torch.outer
    cos_t[idx] = (float)cos((double)angle);
    sin_t[idx] = (float)sin((double)angle);
}

// v1: thread per rotation pair; idx -> (bt, head, i), consecutive i -> coalesced
__global__ void rope_forward_kernel1(float* qkv, const float* cos_t, const float* sin_t, int B, int T, int NH, int NKV, int HS) {
    int half = HS / 2;
    int heads = NH + NKV; // only q and k get rotated
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * heads * half) return;
    int i = idx % half;
    int h = (idx / half) % heads;
    int bt = idx / (half * heads);
    int t = bt % T;
    float* x = qkv + (size_t)bt * (NH + 2 * NKV) * HS + h * HS;
    float x1 = x[i];
    float x2 = x[i + half];
    float c = cos_t[t * half + i];
    float s = sin_t[t * half + i];
    x[i] = x1 * c + x2 * s;
    x[i + half] = -x1 * s + x2 * c;
}

// v2: thread per 4 consecutive pairs, f128 on both halves and on the table
__global__ void rope_forward_kernel2(float* qkv, const float* cos_t, const float* sin_t, int B, int T, int NH, int NKV, int HS) {
    int half = HS / 2;
    int heads = NH + NKV;
    int groups = half / f128::size; // 4-pair groups per head
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * heads * groups) return;
    int i = (idx % groups) * f128::size;
    int h = (idx / groups) % heads;
    int bt = idx / (groups * heads);
    int t = bt % T;
    float* x = qkv + (size_t)bt * (NH + 2 * NKV) * HS + h * HS;
    f128 x1 = load128(x + i);
    f128 x2 = load128(x + i + half);
    f128 c = load128(cos_t + t * half + i); // table is small, stays in L2
    f128 s = load128(sin_t + t * half + i);
    f128 y1, y2;
    for (int k = 0; k < f128::size; k++) {
        y1[k] = x1[k] * c[k] + x2[k] * s[k];
        y2[k] = -x1[k] * s[k] + x2[k] * c[k];
    }
    store128(x + i, y1);
    store128(x + i + half, y2);
}

// ----------------------------------------------------------------------------
// kernel launchers

void rope_forward(int kernel_num, float* qkv, const float* cos_t, const float* sin_t,
                  int B, int T, int NH, int NKV, int HS, int block_size) {
    int pairs = B * T * (NH + NKV) * (HS / 2);
    switch (kernel_num) {
        case 1:
            rope_forward_kernel1<<<ceil_div(pairs, block_size), block_size>>>(qkv, cos_t, sin_t, B, T, NH, NKV, HS);
            break;
        case 2:
            assert((HS / 2) % f128::size == 0);
            rope_forward_kernel2<<<ceil_div(pairs / f128::size, block_size), block_size>>>(qkv, cos_t, sin_t, B, T, NH, NKV, HS);
            break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    int B = 8;
    int T = 1024;
    int NH = 12;  // query heads
    int NKV = 2;  // key/value heads (GQA), GPTConfig.num_kv_heads
    int HS = 64;
    float base = 10000.0f;
    size_t n = (size_t)B * T * (NH + 2 * NKV) * HS;
    int half = HS / 2;

    float* qkv = make_random_float(n);
    float* out = (float*)malloc(n * sizeof(float));
    memcpy(out, qkv, n * sizeof(float));
    float* cos_t = (float*)malloc(T * half * sizeof(float));
    float* sin_t = (float*)malloc(T * half * sizeof(float));
    precompute_freqs_cpu(cos_t, sin_t, T, HS, base);
    rope_forward_cpu(out, cos_t, sin_t, B, T, NH, NKV, HS);

    float *d_qkv, *d_qkv_orig, *d_cos, *d_sin;
    cudaCheck(cudaMalloc(&d_qkv, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_qkv_orig, n * sizeof(float))); // kernels work in place, keep the input
    cudaCheck(cudaMalloc(&d_cos, T * half * sizeof(float)));
    cudaCheck(cudaMalloc(&d_sin, T * half * sizeof(float)));
    cudaCheck(cudaMemcpy(d_qkv_orig, qkv, n * sizeof(float), cudaMemcpyHostToDevice));

    // check the GPU table on its own first
    precompute_freqs_kernel<<<ceil_div(T * half, 256), 256>>>(d_cos, d_sin, T, HS, base);
    cudaCheck(cudaGetLastError());
    validate_result(d_cos, cos_t, "cos", T * half, 1e-6f);
    validate_result(d_sin, sin_t, "sin", T * half, 1e-6f);

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemcpy(d_qkv, d_qkv_orig, n * sizeof(float), cudaMemcpyDeviceToDevice));
        rope_forward(kernel_num, d_qkv, d_cos, d_sin, B, T, NH, NKV, HS, block_size);
        validate_result(d_qkv, out, "qkv", n, 1e-5f); // v part must be untouched
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(1000, rope_forward, kernel_num, d_qkv, d_cos, d_sin, B, T, NH, NKV, HS, block_size);
        long memory_ops = 2L * B * T * (NH + NKV) * HS * 4; // read + write q,k
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_ops / elapsed_time / 1e6);
    }

    free(qkv); free(out); free(cos_t); free(sin_t);
    cudaCheck(cudaFree(d_qkv)); cudaCheck(cudaFree(d_qkv_orig));
    cudaCheck(cudaFree(d_cos)); cudaCheck(cudaFree(d_sin));
    return 0;
}
