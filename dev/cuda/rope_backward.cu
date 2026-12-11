/*
Kernels for RoPE backward, in place on packed GQA dqkv (B,T,(NH + 2*NKV)*HS).
Forward is a rotation R per pair; backward multiplies by R^T (rotation the other way):
dx1 = dy1 * cos - dy2 * sin
dx2 = dy1 * sin + dy2 * cos
Only q and k heads are touched, dv passes through.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt rope_backward.cu -o rope_backward

version 1 is thread per rotation pair, cos/sin from the table
./rope_backward 1

version 2 is thread per 4 pairs with 128-bit loads/stores
./rope_backward 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

// same table as rope_forward.cu
void precompute_freqs_cpu(float* cos_t, float* sin_t, int T, int HS, float base) {
    int half = HS / 2;
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < half; i++) {
            float exponent = (float)((double)(2 * i) / HS);
            float inv_freq = (float)(1.0 / (double)(float)pow((double)base, (double)exponent));
            float angle = (float)t * inv_freq;
            cos_t[t * half + i] = (float)cos((double)angle);
            sin_t[t * half + i] = (float)sin((double)angle);
        }
    }
}

void rope_backward_cpu(float* dqkv, const float* cos_t, const float* sin_t, int B, int T, int NH, int NKV, int HS) {
    int half = HS / 2;
    int row = (NH + 2 * NKV) * HS;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH + NKV; h++) {
                float* d = dqkv + ((size_t)b * T + t) * row + h * HS;
                for (int i = 0; i < half; i++) {
                    float dy1 = d[i];
                    float dy2 = d[i + half];
                    float c = cos_t[t * half + i];
                    float s = sin_t[t * half + i];
                    d[i] = dy1 * c - dy2 * s;
                    d[i + half] = dy1 * s + dy2 * c;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per pair, consecutive i -> coalesced
__global__ void rope_backward_kernel1(float* dqkv, const float* cos_t, const float* sin_t, int B, int T, int NH, int NKV, int HS) {
    int half = HS / 2;
    int heads = NH + NKV;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * heads * half) return;
    int i = idx % half;
    int h = (idx / half) % heads;
    int bt = idx / (half * heads);
    int t = bt % T;
    float* d = dqkv + (size_t)bt * (NH + 2 * NKV) * HS + h * HS;
    float dy1 = d[i];
    float dy2 = d[i + half];
    float c = cos_t[t * half + i];
    float s = sin_t[t * half + i];
    d[i] = dy1 * c - dy2 * s;
    d[i + half] = dy1 * s + dy2 * c;
}

// v2: thread per 4 pairs, f128
__global__ void rope_backward_kernel2(float* dqkv, const float* cos_t, const float* sin_t, int B, int T, int NH, int NKV, int HS) {
    int half = HS / 2;
    int heads = NH + NKV;
    int groups = half / f128::size;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * heads * groups) return;
    int i = (idx % groups) * f128::size;
    int h = (idx / groups) % heads;
    int bt = idx / (groups * heads);
    int t = bt % T;
    float* d = dqkv + (size_t)bt * (NH + 2 * NKV) * HS + h * HS;
    f128 dy1 = load128(d + i);
    f128 dy2 = load128(d + i + half);
    f128 c = load128(cos_t + t * half + i);
    f128 s = load128(sin_t + t * half + i);
    f128 dx1, dx2;
    for (int k = 0; k < f128::size; k++) {
        dx1[k] = dy1[k] * c[k] - dy2[k] * s[k];
        dx2[k] = dy1[k] * s[k] + dy2[k] * c[k];
    }
    store128(d + i, dx1);
    store128(d + i + half, dx2);
}

// ----------------------------------------------------------------------------
// kernel launchers

void rope_backward(int kernel_num, float* dqkv, const float* cos_t, const float* sin_t,
                   int B, int T, int NH, int NKV, int HS, int block_size) {
    int pairs = B * T * (NH + NKV) * (HS / 2);
    switch (kernel_num) {
        case 1:
            rope_backward_kernel1<<<ceil_div(pairs, block_size), block_size>>>(dqkv, cos_t, sin_t, B, T, NH, NKV, HS);
            break;
        case 2:
            assert((HS / 2) % f128::size == 0);
            rope_backward_kernel2<<<ceil_div(pairs / f128::size, block_size), block_size>>>(dqkv, cos_t, sin_t, B, T, NH, NKV, HS);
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
    int NH = 12;
    int NKV = 2;
    int HS = 64;
    float base = 10000.0f;
    size_t n = (size_t)B * T * (NH + 2 * NKV) * HS;
    int half = HS / 2;

    float* dqkv = make_random_float(n);
    float* expected = (float*)malloc(n * sizeof(float));
    memcpy(expected, dqkv, n * sizeof(float));
    float* cos_t = (float*)malloc(T * half * sizeof(float));
    float* sin_t = (float*)malloc(T * half * sizeof(float));
    precompute_freqs_cpu(cos_t, sin_t, T, HS, base);
    rope_backward_cpu(expected, cos_t, sin_t, B, T, NH, NKV, HS);

    float *d_dqkv, *d_dqkv_orig, *d_cos, *d_sin;
    cudaCheck(cudaMalloc(&d_dqkv, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dqkv_orig, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_cos, T * half * sizeof(float)));
    cudaCheck(cudaMalloc(&d_sin, T * half * sizeof(float)));
    cudaCheck(cudaMemcpy(d_dqkv_orig, dqkv, n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_cos, cos_t, T * half * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_sin, sin_t, T * half * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemcpy(d_dqkv, d_dqkv_orig, n * sizeof(float), cudaMemcpyDeviceToDevice));
        rope_backward(kernel_num, d_dqkv, d_cos, d_sin, B, T, NH, NKV, HS, block_size);
        validate_result(d_dqkv, expected, "dqkv", n, 1e-5f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(1000, rope_backward, kernel_num, d_dqkv, d_cos, d_sin, B, T, NH, NKV, HS, block_size);
        long memory_ops = 2L * B * T * (NH + NKV) * HS * 4;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_ops / elapsed_time / 1e6);
    }

    free(dqkv); free(expected); free(cos_t); free(sin_t);
    cudaCheck(cudaFree(d_dqkv)); cudaCheck(cudaFree(d_dqkv_orig));
    cudaCheck(cudaFree(d_cos)); cudaCheck(cudaFree(d_sin));
    return 0;
}
