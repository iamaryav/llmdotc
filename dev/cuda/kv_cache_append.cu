/*
Kernel for appending new tokens' k, v to a sliding-window KV cache (gpt.py CausalSelfAttention, kv_cache=True).
qkv (B,Tn,(NH + 2*NKV)*HS) packed [q | k | v] for Tn new tokens, RoPE + QK-norm already applied
k_cache, v_cache (B,NKV,W,HS) ring buffers: the token at absolute position p lives in slot p % W
pos (B) absolute position of each sequence's first new token (sequences can be at different lengths)
gpt.py keeps the last W keys with torch.cat + slicing; a ring buffer is the same thing without the copy.
If Tn > W, only the last W new tokens are written (earlier ones would be overwritten in the same call).

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt kv_cache_append.cu -o kv_cache_append

version 1 is thread per float
./kv_cache_append 1

version 2 is thread per 4 floats with 128-bit loads/stores
./kv_cache_append 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void kv_cache_append_cpu(float* k_cache, float* v_cache, const float* qkv, const int* pos,
                         int B, int Tn, int NH, int NKV, int HS, int W) {
    int row = (NH + 2 * NKV) * HS;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < Tn; t++) {
            if (t < Tn - W) continue; // slot reused later in this chunk
            int slot = (pos[b] + t) % W;
            const float* src = qkv + ((size_t)b * Tn + t) * row;
            for (int kvh = 0; kvh < NKV; kvh++) {
                size_t dst = (((size_t)b * NKV + kvh) * W + slot) * HS;
                for (int d = 0; d < HS; d++) {
                    k_cache[dst + d] = src[(NH + kvh) * HS + d];
                    v_cache[dst + d] = src[(NH + NKV + kvh) * HS + d];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per (b,t,kvh,d), adjacent threads -> adjacent d, coalesced on both sides
__global__ void kv_cache_append_kernel1(float* k_cache, float* v_cache, const float* qkv, const int* pos,
                                        int B, int Tn, int NH, int NKV, int HS, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * Tn * NKV * HS) return;
    int d = idx % HS;
    int kvh = (idx / HS) % NKV;
    int t = (idx / (HS * NKV)) % Tn;
    int b = idx / (HS * NKV * Tn);
    if (t < Tn - W) return;
    int slot = (pos[b] + t) % W;
    const float* src = qkv + ((size_t)b * Tn + t) * (NH + 2 * NKV) * HS;
    size_t dst = (((size_t)b * NKV + kvh) * W + slot) * HS + d;
    k_cache[dst] = src[(NH + kvh) * HS + d];
    v_cache[dst] = src[(NH + NKV + kvh) * HS + d];
}

// v2: thread per 4 floats, f128 loads/stores (HS % 4 == 0 keeps every row 16-byte aligned)
__global__ void kv_cache_append_kernel2(float* k_cache, float* v_cache, const float* qkv, const int* pos,
                                        int B, int Tn, int NH, int NKV, int HS, int W) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * f128::size;
    if (idx >= B * Tn * NKV * HS) return;
    int d = idx % HS;
    int kvh = (idx / HS) % NKV;
    int t = (idx / (HS * NKV)) % Tn;
    int b = idx / (HS * NKV * Tn);
    if (t < Tn - W) return;
    int slot = (pos[b] + t) % W;
    const float* src = qkv + ((size_t)b * Tn + t) * (NH + 2 * NKV) * HS;
    size_t dst = (((size_t)b * NKV + kvh) * W + slot) * HS + d;
    store128(k_cache + dst, load128cs(src + (NH + kvh) * HS + d)); // new tokens are read once
    store128(v_cache + dst, load128cs(src + (NH + NKV + kvh) * HS + d));
}

// ----------------------------------------------------------------------------
// kernel launchers

void kv_cache_append(int kernel_num, float* k_cache, float* v_cache, const float* qkv, const int* pos,
                     int B, int Tn, int NH, int NKV, int HS, int W, int block_size) {
    int n = B * Tn * NKV * HS;
    switch (kernel_num) {
        case 1:
            kv_cache_append_kernel1<<<ceil_div(n, block_size), block_size>>>(k_cache, v_cache, qkv, pos, B, Tn, NH, NKV, HS, W);
            break;
        case 2:
            assert(HS % f128::size == 0);
            kv_cache_append_kernel2<<<ceil_div(n / f128::size, block_size), block_size>>>(k_cache, v_cache, qkv, pos, B, Tn, NH, NKV, HS, W);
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

    int B = 4;
    int NH = 12;
    int NKV = 2;
    int HS = 64;
    int W = 512;
    int row = (NH + 2 * NKV) * HS;
    size_t cache_n = (size_t)B * NKV * W * HS;
    int pos[] = {0, 300, 700, 1000}; // empty cache, partly full, wrapped, wrapped

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    float* k_cache = make_random_float(cache_n); // stands in for earlier tokens
    float* v_cache = make_random_float(cache_n);
    float *d_k_cache, *d_v_cache, *d_qkv;
    int* d_pos;
    int max_Tn = 1024;
    cudaCheck(cudaMalloc(&d_k_cache, cache_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_v_cache, cache_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_qkv, (size_t)B * max_Tn * row * sizeof(float)));
    cudaCheck(cudaMalloc(&d_pos, B * sizeof(int)));
    cudaCheck(cudaMemcpy(d_pos, pos, B * sizeof(int), cudaMemcpyHostToDevice));

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    // decode (1 token), prefill chunk, chunk longer than the window
    int chunk_sizes[] = {1, 256, 1024};

    for (int c = 0; c < sizeof(chunk_sizes) / sizeof(int); c++) {
        int Tn = chunk_sizes[c];
        float* qkv = make_random_float((size_t)B * Tn * row);
        float* k_ref = (float*)malloc(cache_n * sizeof(float));
        float* v_ref = (float*)malloc(cache_n * sizeof(float));
        memcpy(k_ref, k_cache, cache_n * sizeof(float));
        memcpy(v_ref, v_cache, cache_n * sizeof(float));
        kv_cache_append_cpu(k_ref, v_ref, qkv, pos, B, Tn, NH, NKV, HS, W);
        cudaCheck(cudaMemcpy(d_qkv, qkv, (size_t)B * Tn * row * sizeof(float), cudaMemcpyHostToDevice));
        for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
            int block_size = block_sizes[j];
            printf("Checking Tn %d, block size %d.\n", Tn, block_size);
            // fresh copy of the old cache so untouched slots are checked too
            cudaCheck(cudaMemcpy(d_k_cache, k_cache, cache_n * sizeof(float), cudaMemcpyHostToDevice));
            cudaCheck(cudaMemcpy(d_v_cache, v_cache, cache_n * sizeof(float), cudaMemcpyHostToDevice));
            kv_cache_append(kernel_num, d_k_cache, d_v_cache, d_qkv, d_pos, B, Tn, NH, NKV, HS, W, block_size);
            validate_result(d_k_cache, k_ref, "k_cache", cache_n, 0.0f); // pure copy, must be exact
            validate_result(d_v_cache, v_ref, "v_cache", cache_n, 0.0f);
        }
        free(qkv); free(k_ref); free(v_ref);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int c = 0; c < sizeof(chunk_sizes) / sizeof(int); c++) {
        int Tn = chunk_sizes[c];
        for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
            int block_size = block_sizes[j];
            int repeat_times = 100;
            float elapsed_time = benchmark_kernel(repeat_times, kv_cache_append, kernel_num,
                                                  d_k_cache, d_v_cache, d_qkv, d_pos, B, Tn, NH, NKV, HS, W, block_size);
            // read k, v of the written tokens + write them
            long memory_ops = 2L * 2 * B * (Tn < W ? Tn : W) * NKV * HS * 4;
            float memory_bandwidth = memory_ops / elapsed_time / 1e6;
            printf("Tn %4d | block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", Tn, block_size, elapsed_time, memory_bandwidth);
        }
    }

    free(k_cache); free(v_cache);
    cudaCheck(cudaFree(d_k_cache)); cudaCheck(cudaFree(d_v_cache)); cudaCheck(cudaFree(d_qkv)); cudaCheck(cudaFree(d_pos));
    return 0;
}
