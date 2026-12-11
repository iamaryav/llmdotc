/*
Kernels for the gated MLP activation in gpt.py MLP: h = relu(gate) * up
gate and up come from one fused matmul: gu (B,T,2*I) laid out as [gate (I) | up (I)] per row
out h (B,T,I)

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt relu_glu_forward.cu -o relu_glu_forward

version 1 is thread per output element
./relu_glu_forward 1

version 2 is thread per 4 outputs with 128-bit loads/stores (I % 4 == 0)
./relu_glu_forward 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void relu_glu_forward_cpu(float* out, const float* gu, int N, int I) {
    for (int n = 0; n < N; n++) {
        const float* g = gu + (size_t)n * 2 * I;
        const float* u = g + I;
        for (int i = 0; i < I; i++) {
            out[(size_t)n * I + i] = fmaxf(g[i], 0.0f) * u[i];
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per output; row n = idx / I, gate and up are I floats apart
__global__ void relu_glu_forward_kernel1(float* out, const float* gu, int N, int I) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * I) return;
    int n = idx / I;
    int i = idx % I;
    const float* g = gu + (size_t)n * 2 * I;
    out[idx] = fmaxf(g[i], 0.0f) * g[i + I];
}

// v2: thread per 4 outputs; I % 4 == 0 keeps each chunk inside one row
__global__ void relu_glu_forward_kernel2(float* out, const float* gu, int N, int I) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * f128::size;
    if (idx >= N * I) return;
    int n = idx / I;
    int i = idx % I;
    const float* g = gu + (size_t)n * 2 * I;
    f128 gv = load128cs(g + i);     // read once
    f128 uv = load128cs(g + i + I);
    f128 o;
    for (int k = 0; k < f128::size; k++) { o[k] = fmaxf(gv[k], 0.0f) * uv[k]; }
    store128(out + idx, o); // consumed by the next matmul, keep cached
}

// ----------------------------------------------------------------------------
// kernel launchers

void relu_glu_forward(int kernel_num, float* out, const float* gu, int N, int I, int block_size) {
    switch (kernel_num) {
        case 1:
            relu_glu_forward_kernel1<<<ceil_div(N * I, block_size), block_size>>>(out, gu, N, I);
            break;
        case 2:
            assert(I % f128::size == 0);
            relu_glu_forward_kernel2<<<ceil_div(N * I / f128::size, block_size), block_size>>>(out, gu, N, I);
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
    int I = 4 * C; // GPTConfig.intermediate_size
    int N = B * T;

    float* gu = make_random_float((size_t)N * 2 * I);
    float* out = (float*)malloc((size_t)N * I * sizeof(float));
    relu_glu_forward_cpu(out, gu, N, I);

    float *d_gu, *d_out;
    cudaCheck(cudaMalloc(&d_gu, (size_t)N * 2 * I * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, (size_t)N * I * sizeof(float)));
    cudaCheck(cudaMemcpy(d_gu, gu, (size_t)N * 2 * I * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        relu_glu_forward(kernel_num, d_out, d_gu, N, I, block_size);
        validate_result(d_out, out, "out", (size_t)N * I, 1e-5f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(100, relu_glu_forward, kernel_num, d_out, d_gu, N, I, block_size);
        long memory_ops = 3L * N * I * 4; // read gate, up; write out
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_ops / elapsed_time / 1e6);
    }

    free(gu); free(out);
    cudaCheck(cudaFree(d_gu)); cudaCheck(cudaFree(d_out));
    return 0;
}
