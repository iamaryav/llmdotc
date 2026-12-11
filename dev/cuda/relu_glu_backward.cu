/*
Kernels for the gated MLP activation backward. Forward: h = relu(g) * u, gu = [g | u] per row
dg = dh * u * (g > 0)
du = dh * relu(g)
dgu (B,T,2*I) is overwritten: gu only feeds this op, so there is nothing to accumulate into.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt relu_glu_backward.cu -o relu_glu_backward

version 1 is thread per (row, i) pair, writes both dg and du
./relu_glu_backward 1

version 2 is thread per 4 pairs with 128-bit loads/stores
./relu_glu_backward 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void relu_glu_backward_cpu(float* dgu, const float* dout, const float* gu, int N, int I) {
    for (int n = 0; n < N; n++) {
        const float* g = gu + (size_t)n * 2 * I;
        const float* u = g + I;
        float* dg = dgu + (size_t)n * 2 * I;
        float* du = dg + I;
        const float* dh = dout + (size_t)n * I;
        for (int i = 0; i < I; i++) {
            dg[i] = (g[i] > 0.0f) ? dh[i] * u[i] : 0.0f;
            du[i] = dh[i] * fmaxf(g[i], 0.0f);
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per pair, reads g, u, dh once and writes dg, du
__global__ void relu_glu_backward_kernel1(float* dgu, const float* dout, const float* gu, int N, int I) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * I) return;
    int n = idx / I;
    int i = idx % I;
    size_t row = (size_t)n * 2 * I;
    float g = gu[row + i];
    float u = gu[row + I + i];
    float dh = dout[idx];
    dgu[row + i] = (g > 0.0f) ? dh * u : 0.0f;
    dgu[row + I + i] = dh * fmaxf(g, 0.0f);
}

// v2: thread per 4 pairs
__global__ void relu_glu_backward_kernel2(float* dgu, const float* dout, const float* gu, int N, int I) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * f128::size;
    if (idx >= N * I) return;
    int n = idx / I;
    int i = idx % I;
    size_t row = (size_t)n * 2 * I;
    f128 g = load128cs(gu + row + i);
    f128 u = load128cs(gu + row + I + i);
    f128 dh = load128cs(dout + idx);
    f128 dg, du;
    for (int k = 0; k < f128::size; k++) {
        dg[k] = (g[k] > 0.0f) ? dh[k] * u[k] : 0.0f;
        du[k] = dh[k] * fmaxf(g[k], 0.0f);
    }
    store128(dgu + row + i, dg); // read next by the matmul backward
    store128(dgu + row + I + i, du);
}

// ----------------------------------------------------------------------------
// kernel launchers

void relu_glu_backward(int kernel_num, float* dgu, const float* dout, const float* gu, int N, int I, int block_size) {
    switch (kernel_num) {
        case 1:
            relu_glu_backward_kernel1<<<ceil_div(N * I, block_size), block_size>>>(dgu, dout, gu, N, I);
            break;
        case 2:
            assert(I % f128::size == 0);
            relu_glu_backward_kernel2<<<ceil_div(N * I / f128::size, block_size), block_size>>>(dgu, dout, gu, N, I);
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
    int C = 768;
    int I = 4 * C;
    int N = B * T;
    size_t nI = (size_t)N * I;

    float* gu = make_random_float(2 * nI);
    float* dout = make_random_float(nI);
    float* dgu = (float*)malloc(2 * nI * sizeof(float));
    relu_glu_backward_cpu(dgu, dout, gu, N, I);

    float *d_gu, *d_dout, *d_dgu;
    cudaCheck(cudaMalloc(&d_gu, 2 * nI * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dout, nI * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dgu, 2 * nI * sizeof(float)));
    cudaCheck(cudaMemcpy(d_gu, gu, 2 * nI * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_dout, dout, nI * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        relu_glu_backward(kernel_num, d_dgu, d_dout, d_gu, N, I, block_size);
        validate_result(d_dgu, dgu, "dgu", 2 * nI, 1e-5f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(100, relu_glu_backward, kernel_num, d_dgu, d_dout, d_gu, N, I, block_size);
        long memory_ops = 5L * N * I * 4; // read g, u, dh; write dg, du
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_ops / elapsed_time / 1e6);
    }

    free(gu); free(dout); free(dgu);
    cudaCheck(cudaFree(d_gu)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_dgu));
    return 0;
}
