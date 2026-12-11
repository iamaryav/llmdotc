/*
Permute packed qkv for attention: inp (B,T,3,NH,HS) -> q,k,v each (B,NH,T,HS), plus the inverse
unpermute (B,NH,T,HS) -> (B,T,NH,HS). Pure data movement: the goal is full memory bandwidth.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt permute.cu -o permute

version 1 is thread per output element, index math decodes (b,h,t,d)
./permute 1

version 2 is thread per 4 elements with 128-bit loads/stores (HS % 4 == 0 keeps chunks inside a row)
./permute 2

version 3 is block per (b,t): reads the whole contiguous 3C input row once, scatters 4-float chunks to q/k/v
./permute 3
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void permute_cpu(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int HS) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                for (int d = 0; d < HS; d++) {
                    size_t src = (size_t)b * T * 3 * NH * HS + (size_t)t * 3 * NH * HS + h * HS + d;
                    size_t dst = (size_t)b * NH * T * HS + (size_t)h * T * HS + (size_t)t * HS + d;
                    q[dst] = inp[src];
                    k[dst] = inp[src + NH * HS];
                    v[dst] = inp[src + 2 * NH * HS];
                }
            }
        }
    }
}

void unpermute_cpu(float* out, const float* inp, int B, int T, int NH, int HS) {
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t = 0; t < T; t++) {
                for (int d = 0; d < HS; d++) {
                    out[(size_t)b * T * NH * HS + (size_t)t * NH * HS + h * HS + d] =
                        inp[(size_t)b * NH * T * HS + (size_t)h * T * HS + (size_t)t * HS + d];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per output element; consecutive threads -> consecutive d, so reads and writes are coalesced in HS runs
__global__ void permute_kernel1(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * HS) return;
    int d = idx % HS;
    int t = (idx / HS) % T;
    int h = (idx / (HS * T)) % NH;
    int b = idx / (HS * T * NH);
    int src = b * T * 3 * NH * HS + t * 3 * NH * HS + h * HS + d;
    q[idx] = inp[src];
    k[idx] = inp[src + NH * HS];
    v[idx] = inp[src + 2 * NH * HS];
}

__global__ void unpermute_kernel1(float* out, const float* inp, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // index into inp (B,NH,T,HS)
    if (idx >= B * NH * T * HS) return;
    int d = idx % HS;
    int t = (idx / HS) % T;
    int h = (idx / (HS * T)) % NH;
    int b = idx / (HS * T * NH);
    out[b * T * NH * HS + t * NH * HS + h * HS + d] = inp[idx];
}

// v2: same mapping, 4 floats per thread -> fewer instructions and 128-bit transactions
__global__ void permute_kernel2(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int HS) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * f128::size;
    if (idx >= B * NH * T * HS) return;
    int d = idx % HS;
    int t = (idx / HS) % T;
    int h = (idx / (HS * T)) % NH;
    int b = idx / (HS * T * NH);
    int src = b * T * 3 * NH * HS + t * 3 * NH * HS + h * HS + d;
    store128(q + idx, load128cs(inp + src));
    store128(k + idx, load128cs(inp + src + NH * HS));
    store128(v + idx, load128cs(inp + src + 2 * NH * HS));
}

__global__ void unpermute_kernel2(float* out, const float* inp, int B, int T, int NH, int HS) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * f128::size;
    if (idx >= B * NH * T * HS) return;
    int d = idx % HS;
    int t = (idx / HS) % T;
    int h = (idx / (HS * T)) % NH;
    int b = idx / (HS * T * NH);
    store128(out + b * T * NH * HS + t * NH * HS + h * HS + d, load128cs(inp + idx));
}

// v3: block per (b,t) input row of 3*NH*HS floats; chunk c of 4 floats goes to (which, h, d)
__global__ void permute_kernel3(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int HS) {
    int bt = blockIdx.x;
    int b = bt / T;
    int t = bt % T;
    int C = NH * HS;
    const float* row = inp + (size_t)bt * 3 * C;
    for (int c = threadIdx.x * f128::size; c < 3 * C; c += blockDim.x * f128::size) {
        int which = c / C;      // 0=q 1=k 2=v
        int h = (c % C) / HS;
        int d = c % HS;
        float* dst = (which == 0) ? q : (which == 1) ? k : v;
        store128(dst + (size_t)b * NH * T * HS + (size_t)h * T * HS + (size_t)t * HS + d, load128cs(row + c));
    }
}

// v3 inverse: block per (b,t) output row, gathers 4-float chunks from each head
__global__ void unpermute_kernel3(float* out, const float* inp, int B, int T, int NH, int HS) {
    int bt = blockIdx.x;
    int b = bt / T;
    int t = bt % T;
    int C = NH * HS;
    float* row = out + (size_t)bt * C;
    for (int c = threadIdx.x * f128::size; c < C; c += blockDim.x * f128::size) {
        int h = c / HS;
        int d = c % HS;
        store128(row + c, load128cs(inp + (size_t)b * NH * T * HS + (size_t)h * T * HS + (size_t)t * HS + d));
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void permute_and_back(int kernel_num, float* q, float* k, float* v, float* out, const float* inp,
                      int B, int T, int NH, int HS, int block_size) {
    int n = B * NH * T * HS;
    switch (kernel_num) {
        case 1:
            permute_kernel1<<<ceil_div(n, block_size), block_size>>>(q, k, v, inp, B, T, NH, HS);
            unpermute_kernel1<<<ceil_div(n, block_size), block_size>>>(out, q, B, T, NH, HS);
            break;
        case 2:
            assert(HS % f128::size == 0);
            permute_kernel2<<<ceil_div(n / f128::size, block_size), block_size>>>(q, k, v, inp, B, T, NH, HS);
            unpermute_kernel2<<<ceil_div(n / f128::size, block_size), block_size>>>(out, q, B, T, NH, HS);
            break;
        case 3:
            assert(HS % f128::size == 0);
            permute_kernel3<<<B * T, block_size>>>(q, k, v, inp, B, T, NH, HS);
            unpermute_kernel3<<<B * T, block_size>>>(out, q, B, T, NH, HS);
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
    int HS = 64;
    size_t n = (size_t)B * T * NH * HS;

    float* inp = make_random_float(3 * n);
    float* q = (float*)malloc(n * sizeof(float));
    float* k = (float*)malloc(n * sizeof(float));
    float* v = (float*)malloc(n * sizeof(float));
    float* out = (float*)malloc(n * sizeof(float));
    permute_cpu(q, k, v, inp, B, T, NH, HS);
    unpermute_cpu(out, q, B, T, NH, HS); // round trip of q only: out == q-part of inp

    float *d_inp, *d_q, *d_k, *d_v, *d_out;
    cudaCheck(cudaMalloc(&d_inp, 3 * n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_q, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_k, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_v, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, n * sizeof(float)));
    cudaCheck(cudaMemcpy(d_inp, inp, 3 * n * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        permute_and_back(kernel_num, d_q, d_k, d_v, d_out, d_inp, B, T, NH, HS, block_size);
        validate_result(d_q, q, "q", n, 0.0f); // exact copies
        validate_result(d_k, k, "k", n, 0.0f);
        validate_result(d_v, v, "v", n, 0.0f);
        validate_result(d_out, out, "out", n, 0.0f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;
        float elapsed_time = benchmark_kernel(repeat_times, permute_and_back, kernel_num,
                                              d_q, d_k, d_v, d_out, d_inp, B, T, NH, HS, block_size);
        // permute: read 3n, write 3n; unpermute: read n, write n
        long memory_ops = 8L * n * 4;
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(inp); free(q); free(k); free(v); free(out);
    cudaCheck(cudaFree(d_inp)); cudaCheck(cudaFree(d_q)); cudaCheck(cudaFree(d_k));
    cudaCheck(cudaFree(d_v)); cudaCheck(cudaFree(d_out));
    return 0;
}
