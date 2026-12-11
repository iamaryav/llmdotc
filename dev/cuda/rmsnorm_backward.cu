/*
Kernels for RMSNorm backward without learnable params.
Forward: y = x * r, r = 1/sqrt(mean(x^2) + eps)
Backward: dx = r * (dy - x * r^2 * mean(dy * x))    (accumulated: dinp +=)

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt rmsnorm_backward.cu -o rmsnorm_backward

version 1 is naive: thread per row
./rmsnorm_backward 1

version 2 is warp per row, shuffle reduce for mean(dy * x)
./rmsnorm_backward 2

version 3 is warp per row with 128-bit loads/stores (C % 4 == 0)
./rmsnorm_backward 3
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <float.h>
#include "common.h"

#define RMS_EPS FLT_EPSILON

// ----------------------------------------------------------------------------
// CPU code reference

void rmsnorm_forward_cpu(float* out, float* rstd, const float* inp, int N, int C) {
    for (int i = 0; i < N; i++) {
        const float* x = inp + (size_t)i * C;
        float ss = 0.0f;
        for (int c = 0; c < C; c++) { ss += x[c] * x[c]; }
        float s = 1.0f / sqrtf(ss / C + RMS_EPS);
        for (int c = 0; c < C; c++) { out[(size_t)i * C + c] = x[c] * s; }
        rstd[i] = s;
    }
}

void rmsnorm_backward_cpu(float* dinp, const float* dout, const float* inp, const float* rstd, int N, int C) {
    for (int i = 0; i < N; i++) {
        const float* x = inp + (size_t)i * C;
        const float* dy = dout + (size_t)i * C;
        float* dx = dinp + (size_t)i * C;
        float r = rstd[i];
        float dot = 0.0f;
        for (int c = 0; c < C; c++) { dot += dy[c] * x[c]; }
        dot /= C;
        for (int c = 0; c < C; c++) {
            dx[c] += r * (dy[c] - x[c] * r * r * dot);
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// kernel 1: thread per row
__global__ void rmsnorm_backward_kernel1(float* dinp, const float* dout, const float* inp, const float* rstd, int N, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    const float* dy = dout + (size_t)i * C;
    float* dx = dinp + (size_t)i * C;
    float r = rstd[i];
    float dot = 0.0f;
    for (int c = 0; c < C; c++) { dot += dy[c] * x[c]; }
    float k = r * r * dot / C; // hoisted: x coefficient is the same for the whole row
    for (int c = 0; c < C; c++) { dx[c] += r * (dy[c] - x[c] * k); }
}

// kernel 2: warp per row, lanes stride over C
__global__ void rmsnorm_backward_kernel2(float* dinp, const float* dout, const float* inp, const float* rstd, int N, int C) {
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    const float* dy = dout + (size_t)i * C;
    float* dx = dinp + (size_t)i * C;
    float r = rstd[i];
    float dot = 0.0f;
    for (int c = lane; c < C; c += 32) { dot += dy[c] * x[c]; }
    dot = warp_reduce_sum(dot);
    float k = r * r * dot / C;
    for (int c = lane; c < C; c += 32) { dx[c] += r * (dy[c] - x[c] * k); }
}

// kernel 3: warp per row, 4 floats per lane per step
__global__ void rmsnorm_backward_kernel3(float* dinp, const float* dout, const float* inp, const float* rstd, int N, int C) {
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    const float* dy = dout + (size_t)i * C;
    float* dx = dinp + (size_t)i * C;
    float r = rstd[i];
    float dot = 0.0f;
    for (int c = lane * f128::size; c < C; c += 32 * f128::size) {
        f128 xv = load128(x + c);
        f128 dv = load128(dy + c);
        for (int k = 0; k < f128::size; k++) { dot += dv[k] * xv[k]; }
    }
    dot = warp_reduce_sum(dot);
    float kx = r * r * dot / C;
    for (int c = lane * f128::size; c < C; c += 32 * f128::size) {
        f128 xv = load128cs(x + c); // last reads
        f128 dv = load128cs(dy + c);
        f128 acc = load128(dx + c);
        for (int k = 0; k < f128::size; k++) { acc[k] += r * (dv[k] - xv[k] * kx); }
        store128(dx + c, acc);
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void rmsnorm_backward(int kernel_num, float* dinp, const float* dout, const float* inp, const float* rstd,
                      int N, int C, int block_size) {
    switch (kernel_num) {
        case 1:
            rmsnorm_backward_kernel1<<<ceil_div(N, block_size), block_size>>>(dinp, dout, inp, rstd, N, C);
            break;
        case 2:
            assert(block_size % 32 == 0);
            rmsnorm_backward_kernel2<<<ceil_div(N * 32, block_size), block_size>>>(dinp, dout, inp, rstd, N, C);
            break;
        case 3:
            assert(block_size % 32 == 0 && C % f128::size == 0);
            rmsnorm_backward_kernel3<<<ceil_div(N * 32, block_size), block_size>>>(dinp, dout, inp, rstd, N, C);
            break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------

void run_shape(int kernel_num, const char* label, int N, int C) {
    printf("\n== %s: N=%d rows of C=%d\n", label, N, C);
    size_t n = (size_t)N * C;
    float* inp = make_random_float(n);
    float* out = (float*)malloc(n * sizeof(float));
    float* rstd = (float*)malloc(N * sizeof(float));
    float* dout = make_random_float(n);
    float* dinp = make_zeros_float(n);
    rmsnorm_forward_cpu(out, rstd, inp, N, C);
    rmsnorm_backward_cpu(dinp, dout, inp, rstd, N, C);

    float *d_inp, *d_rstd, *d_dout, *d_dinp;
    cudaCheck(cudaMalloc(&d_inp, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_rstd, N * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dout, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dinp, n * sizeof(float)));
    cudaCheck(cudaMemcpy(d_inp, inp, n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_rstd, rstd, N * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_dout, dout, n * sizeof(float), cudaMemcpyHostToDevice));

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemset(d_dinp, 0, n * sizeof(float))); // += semantics
        rmsnorm_backward(kernel_num, d_dinp, d_dout, d_inp, d_rstd, N, C, block_size);
        validate_result(d_dinp, dinp, "dinp", n, 1e-4f);
    }
    printf("All results match. Starting benchmarks.\n\n");
    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(1000, rmsnorm_backward, kernel_num, d_dinp, d_dout, d_inp, d_rstd, N, C, block_size);
        long memory_ops = 4L * N * C * 4; // read x, dy, dinp; write dinp
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_ops / elapsed_time / 1e6);
    }
    free(inp); free(out); free(rstd); free(dout); free(dinp);
    cudaCheck(cudaFree(d_inp)); cudaCheck(cudaFree(d_rstd)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_dinp));
}

int main(int argc, char **argv) {
    setup_main();

    int B = 8;
    int T = 1024;
    int C = 768;
    int NH = 12;

    int kernel_num = 3;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    run_shape(kernel_num, "final norm", B * T, C);
    run_shape(kernel_num, "qk norm", B * T * NH, C / NH);
    return 0;
}
