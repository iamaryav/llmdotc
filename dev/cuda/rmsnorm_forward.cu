/*
Kernels for RMSNorm forward without learnable params (gpt.py norm(): F.rms_norm(x, (x.size(-1),)))
out = x * rstd, rstd = 1 / sqrt(mean(x^2) + eps), eps = FLT_EPSILON (torch default for fp32)
rstd is saved per row for the backward pass.
Used for QK-norm (rows of head_dim=64) and the final norm (rows of C=768).

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt rmsnorm_forward.cu -o rmsnorm_forward

version 1 is naive: thread per row
./rmsnorm_forward 1

version 2 is warp per row, shuffle reduce for sum of squares
./rmsnorm_forward 2

version 3 is warp per row with 128-bit loads/stores (C % 4 == 0)
./rmsnorm_forward 3

version 4 is block per row, for long rows: warp reduce, then reduce across warps in smem
./rmsnorm_forward 4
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
        float* o = out + (size_t)i * C;
        for (int c = 0; c < C; c++) { o[c] = x[c] * s; }
        rstd[i] = s;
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

// kernel 1: thread per row, two passes over the row
__global__ void rmsnorm_forward_kernel1(float* out, float* rstd, const float* inp, int N, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    float ss = 0.0f;
    for (int c = 0; c < C; c++) { ss += x[c] * x[c]; }
    float s = rsqrtf(ss / C + RMS_EPS);
    float* o = out + (size_t)i * C;
    for (int c = 0; c < C; c++) { o[c] = x[c] * s; }
    rstd[i] = s;
}

// kernel 2: warp per row, lanes stride over C (coalesced)
__global__ void rmsnorm_forward_kernel2(float* out, float* rstd, const float* inp, int N, int C) {
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    float ss = 0.0f;
    for (int c = lane; c < C; c += 32) { ss += x[c] * x[c]; }
    ss = warp_reduce_sum(ss);
    float s = rsqrtf(ss / C + RMS_EPS);
    float* o = out + (size_t)i * C;
    for (int c = lane; c < C; c += 32) { o[c] = x[c] * s; }
    if (lane == 0) { rstd[i] = s; }
}

// kernel 3: warp per row, 4 floats per lane per step; second read hits cache
__global__ void rmsnorm_forward_kernel3(float* out, float* rstd, const float* inp, int N, int C) {
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    float ss = 0.0f;
    for (int c = lane * f128::size; c < C; c += 32 * f128::size) {
        f128 v = load128(x + c);
        for (int k = 0; k < f128::size; k++) { ss += v[k] * v[k]; }
    }
    ss = warp_reduce_sum(ss);
    float s = rsqrtf(ss / C + RMS_EPS);
    float* o = out + (size_t)i * C;
    for (int c = lane * f128::size; c < C; c += 32 * f128::size) {
        f128 v = load128cs(x + c); // last read
        f128 r;
        for (int k = 0; k < f128::size; k++) { r[k] = v[k] * s; }
        store128cs(o + c, r);
    }
    if (lane == 0) { rstd[i] = s; }
}

// kernel 4: block per row; every warp re-reduces the per-warp sums so all threads get the total
__global__ void rmsnorm_forward_kernel4(float* out, float* rstd, const float* inp, int N, int C) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    int i = blockIdx.x;
    const float* x = inp + (size_t)i * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) { ss += x[c] * x[c]; }
    ss = warp_reduce_sum(ss);
    if (lane == 0) { shared[warp_id] = ss; }
    __syncthreads();
    ss = (lane < num_warps) ? shared[lane] : 0.0f;
    ss = warp_reduce_sum(ss);
    float s = rsqrtf(ss / C + RMS_EPS);
    float* o = out + (size_t)i * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) { o[c] = x[c] * s; }
    if (threadIdx.x == 0) { rstd[i] = s; }
}

// ----------------------------------------------------------------------------
// kernel launchers

void rmsnorm_forward(int kernel_num, float* out, float* rstd, const float* inp, int N, int C, int block_size) {
    switch (kernel_num) {
        case 1:
            rmsnorm_forward_kernel1<<<ceil_div(N, block_size), block_size>>>(out, rstd, inp, N, C);
            break;
        case 2:
            assert(block_size % 32 == 0);
            rmsnorm_forward_kernel2<<<ceil_div(N * 32, block_size), block_size>>>(out, rstd, inp, N, C);
            break;
        case 3:
            assert(block_size % 32 == 0 && C % f128::size == 0);
            rmsnorm_forward_kernel3<<<ceil_div(N * 32, block_size), block_size>>>(out, rstd, inp, N, C);
            break;
        case 4:
            assert(block_size % 32 == 0);
            rmsnorm_forward_kernel4<<<N, block_size>>>(out, rstd, inp, N, C);
            break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------

// validate + benchmark one shape
void run_shape(int kernel_num, const char* label, int N, int C) {
    printf("\n== %s: N=%d rows of C=%d\n", label, N, C);
    float* inp = make_random_float((size_t)N * C);
    float* out = (float*)malloc((size_t)N * C * sizeof(float));
    float* rstd = (float*)malloc(N * sizeof(float));
    rmsnorm_forward_cpu(out, rstd, inp, N, C);

    float *d_inp, *d_out, *d_rstd;
    cudaCheck(cudaMalloc(&d_inp, (size_t)N * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, (size_t)N * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_rstd, N * sizeof(float)));
    cudaCheck(cudaMemcpy(d_inp, inp, (size_t)N * C * sizeof(float), cudaMemcpyHostToDevice));

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        rmsnorm_forward(kernel_num, d_out, d_rstd, d_inp, N, C, block_size);
        validate_result(d_out, out, "out", (size_t)N * C, 1e-5f);
        validate_result(d_rstd, rstd, "rstd", N, 1e-5f);
    }
    printf("All results match. Starting benchmarks.\n\n");
    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(1000, rmsnorm_forward, kernel_num, d_out, d_rstd, d_inp, N, C, block_size);
        long memory_ops = 2L * N * C * 4; // read x, write out
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_ops / elapsed_time / 1e6);
    }
    free(inp); free(out); free(rstd);
    cudaCheck(cudaFree(d_inp)); cudaCheck(cudaFree(d_out)); cudaCheck(cudaFree(d_rstd));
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
