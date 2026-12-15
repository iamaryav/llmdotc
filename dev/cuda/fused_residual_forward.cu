/*
Fused residual add + layernorm forward:
residual = inp1 + inp2
normed   = layernorm(residual) * weight + bias, also writes mean and rstd for backward
Saves one full write+read of residual compared to separate kernels.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt fused_residual_forward.cu -o fused_residual_forward
add -DENABLE_BF16 or -DENABLE_FP16 for 16-bit tensors (mean/rstd and math stay fp32)

version 1 is unfused: elementwise residual kernel, then naive thread-per-row layernorm
./fused_residual_forward 1

version 2 is fused, thread per row
./fused_residual_forward 2

version 3 is fused, warp per row, later passes re-read residual from cache
./fused_residual_forward 3

version 4 is version 3 with 128-bit loads/stores
./fused_residual_forward 4

version 5 is warp per row with weight/bias/residual row cached in shared memory, 128-bit loads/stores
./fused_residual_forward 5
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <assert.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
// #define ENABLE_BF16
#include "common.h"

namespace cg = cooperative_groups;

// ----------------------------------------------------------------------------
// CPU code reference

void residual_forward_cpu(float* out, const float* inp1, const float* inp2, int N) {
    for (int i = 0; i < N; i++) {
        out[i] = inp1[i] + inp2[i];
    }
}

void layernorm_forward_cpu(float* out, float* mean, float* rstd, const float* inp, const float* weight, const float* bias, int B, int T, int C) {
    float eps = 1e-5f;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float* x = inp + b * T * C + t * C;
            float m = 0.0f;
            for (int i = 0; i < C; i++) { m += x[i]; }
            m = m / C;
            float v = 0.0f;
            for (int i = 0; i < C; i++) { float d = x[i] - m; v += d * d; }
            v = v / C;
            float s = 1.0f / sqrtf(v + eps);
            float* out_bt = out + b * T * C + t * C;
            for (int i = 0; i < C; i++) {
                out_bt[i] = (s * (x[i] - m)) * weight[i] + bias[i];
            }
            mean[b * T + t] = m;
            rstd[b * T + t] = s;
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels
// tensors are floatX, mean/rstd and all math stay fp32; residual is rounded once and every pass reads the rounded value

// thread per element residual add
__global__ void residual_forward_kernel(floatX* out, const floatX* inp1, const floatX* inp2, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        out[idx] = (floatX)((float)inp1[idx] + (float)inp2[idx]);
    }
}

// thread per row layernorm (same as layernorm_forward kernel 1)
__global__ void layernorm_forward_kernel1(floatX* out, float* mean, float* rstd, const floatX* inp,
                                          const floatX* weight, const floatX* bias, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const floatX* x = inp + idx * C;
    float m = 0.0f;
    for (int i = 0; i < C; i++) { m += (float)x[i]; }
    m = m / C;
    float v = 0.0f;
    for (int i = 0; i < C; i++) { float d = (float)x[i] - m; v += d * d; }
    v = v / C;
    float s = 1.0f / sqrtf(v + 1e-5f);
    floatX* o = out + idx * C;
    for (int i = 0; i < C; i++) {
        o[i] = (floatX)((s * ((float)x[i] - m)) * (float)weight[i] + (float)bias[i]);
    }
    mean[idx] = m;
    rstd[idx] = s;
}

// kernel 2: thread per row, residual computed and written in the first pass, then read back for var/normalize
__global__ void fused_residual_forward_kernel2(floatX* residual, floatX* normed, float* mean, float* rstd,
                                               const floatX* inp1, const floatX* inp2,
                                               const floatX* weight, const floatX* bias, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const floatX* x1 = inp1 + idx * C;
    const floatX* x2 = inp2 + idx * C;
    floatX* res = residual + idx * C;
    float m = 0.0f;
    for (int i = 0; i < C; i++) {
        floatX r = (floatX)((float)x1[i] + (float)x2[i]);
        res[i] = r;
        m += (float)r;
    }
    m = m / C;
    float v = 0.0f;
    for (int i = 0; i < C; i++) { float d = (float)res[i] - m; v += d * d; }
    v = v / C;
    float s = 1.0f / sqrtf(v + 1e-5f);
    floatX* o = normed + idx * C;
    for (int i = 0; i < C; i++) {
        o[i] = (floatX)((s * ((float)res[i] - m)) * (float)weight[i] + (float)bias[i]);
    }
    mean[idx] = m;
    rstd[idx] = s;
}

// kernel 3: warp per row; pass 1 writes residual + sums, passes 2/3 re-read residual (hot in L1/L2)
__global__ void fused_residual_forward_kernel3(floatX* residual, floatX* normed, float* mean, float* rstd,
                                               const floatX* inp1, const floatX* inp2,
                                               const floatX* weight, const floatX* bias, int N, int C) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
    if (idx >= N) return;
    const floatX* x1 = inp1 + idx * C;
    const floatX* x2 = inp2 + idx * C;
    floatX* res = residual + idx * C;

    float sum = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        floatX r = (floatX)((float)x1[i] + (float)x2[i]);
        res[i] = r;
        sum += (float)r;
    }
    float m = cg::reduce(warp, sum, cg::plus<float>{}) / C;

    float v = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        float d = (float)res[i] - m; // same lane wrote it, so no sync needed
        v += d * d;
    }
    v = cg::reduce(warp, v, cg::plus<float>{}) / C;
    float s = rsqrtf(v + 1e-5f);

    floatX* o = normed + idx * C;
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        o[i] = (floatX)((s * ((float)res[i] - m)) * (float)weight[i] + (float)bias[i]);
    }
    if (warp.thread_rank() == 0) {
        mean[idx] = m;
        rstd[idx] = s;
    }
}

// kernel 4: kernel 3 with x128 (4 fp32 or 8 bf16/fp16 per lane per step), C % (32 * x128::size) == 0
__global__ void fused_residual_forward_kernel4(floatX* residual, floatX* normed, float* mean, float* rstd,
                                               const floatX* inp1, const floatX* inp2,
                                               const floatX* weight, const floatX* bias, int N, int C) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();
    if (idx >= N) return;
    const floatX* x1 = inp1 + idx * C;
    const floatX* x2 = inp2 + idx * C;
    floatX* res = residual + idx * C;
    int step = warp.size() * x128::size;

    float sum = 0.0f;
    for (int c = warp.thread_rank() * x128::size; c < C; c += step) {
        x128 a = load128cs(x1 + c); // read once
        x128 b = load128cs(x2 + c);
        x128 r;
        for (int k = 0; k < x128::size; k++) {
            r[k] = (floatX)((float)a[k] + (float)b[k]);
            sum += (float)r[k];
        }
        store128(res + c, r); // keep cached, re-read below
    }
    float m = cg::reduce(warp, sum, cg::plus<float>{}) / C;

    float v = 0.0f;
    for (int c = warp.thread_rank() * x128::size; c < C; c += step) {
        x128 r = load128(res + c);
        for (int k = 0; k < x128::size; k++) {
            float d = (float)r[k] - m;
            v += d * d;
        }
    }
    v = cg::reduce(warp, v, cg::plus<float>{}) / C;
    float s = rsqrtf(v + 1e-5f);

    floatX* o = normed + idx * C;
    for (int c = warp.thread_rank() * x128::size; c < C; c += step) {
        x128 r = load128cs(res + c); // last use
        x128 w = load128(weight + c);
        x128 bb = load128(bias + c);
        x128 out;
        for (int k = 0; k < x128::size; k++) {
            out[k] = (floatX)((s * ((float)r[k] - m)) * (float)w[k] + (float)bb[k]);
        }
        store128cs(o + c, out);
    }
    if (warp.thread_rank() == 0) {
        mean[idx] = m;
        rstd[idx] = s;
    }
}

// kernel 5: blockDim = (32, block_y); smem = [weight C][bias C][residual row C per warp], all floatX
__global__ void fused_residual_forward_kernel5(floatX* residual, floatX* normed, float* mean, float* rstd,
                                               const floatX* inp1, const floatX* inp2,
                                               const floatX* weight, const floatX* bias, int N, int C) {
    extern __shared__ char params[];
    x128* s_weight = reinterpret_cast<x128*>(params);
    x128* s_bias = s_weight + C / x128::size;
    x128* s_res = s_weight + (2 + threadIdx.y) * C / x128::size; // this warp's row

    // all threads load weight/bias before any exits
    int sidx = (threadIdx.x + 32 * threadIdx.y) * x128::size;
    for (int i = sidx; i < C; i += blockDim.y * 32 * x128::size) {
        s_weight[i / x128::size] = load128(weight + i);
        s_bias[i / x128::size] = load128(bias + i);
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= N) return;
    const floatX* x1 = inp1 + idx * C;
    const floatX* x2 = inp2 + idx * C;
    floatX* res = residual + idx * C;

    // pass 1: residual to global (needed by backward) and to smem (reused below)
    float sum = 0.0f;
    for (int c = threadIdx.x * x128::size; c < C; c += 32 * x128::size) {
        x128 a = load128cs(x1 + c);
        x128 b = load128cs(x2 + c);
        x128 r;
        for (int k = 0; k < x128::size; k++) {
            r[k] = (floatX)((float)a[k] + (float)b[k]);
            sum += (float)r[k];
        }
        s_res[c / x128::size] = r;
        store128cs(res + c, r);
    }
    for (int offset = 16; offset > 0; offset /= 2) { sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset); }
    float m = sum / C;

    // pass 2: exact variance from smem
    float v = 0.0f;
    for (int c = threadIdx.x * x128::size; c < C; c += 32 * x128::size) {
        x128 r = s_res[c / x128::size];
        for (int k = 0; k < x128::size; k++) {
            float d = (float)r[k] - m;
            v += d * d;
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) { v += __shfl_xor_sync(0xFFFFFFFF, v, offset); }
    float s = rsqrtf(v / C + 1e-5f);

    // pass 3: normalize from smem
    floatX* o = normed + idx * C;
    for (int c = threadIdx.x * x128::size; c < C; c += 32 * x128::size) {
        x128 r = s_res[c / x128::size];
        x128 w = s_weight[c / x128::size];
        x128 bb = s_bias[c / x128::size];
        x128 out;
        for (int k = 0; k < x128::size; k++) {
            out[k] = (floatX)((s * ((float)r[k] - m)) * (float)w[k] + (float)bb[k]);
        }
        store128cs(o + c, out);
    }
    if (threadIdx.x == 0) {
        mean[idx] = m;
        rstd[idx] = s;
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void fused_residual_forward1(floatX* residual, floatX* normed, float* mean, float* rstd,
                             const floatX* inp1, const floatX* inp2, const floatX* weight, const floatX* bias,
                             int N, int C, int block_size) {
    residual_forward_kernel<<<ceil_div(N * C, block_size), block_size>>>(residual, inp1, inp2, N * C);
    cudaCheck(cudaGetLastError());
    layernorm_forward_kernel1<<<ceil_div(N, block_size), block_size>>>(normed, mean, rstd, residual, weight, bias, N, C);
    cudaCheck(cudaGetLastError());
}

void fused_residual_forward2(floatX* residual, floatX* normed, float* mean, float* rstd,
                             const floatX* inp1, const floatX* inp2, const floatX* weight, const floatX* bias,
                             int N, int C, int block_size) {
    fused_residual_forward_kernel2<<<ceil_div(N, block_size), block_size>>>(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C);
    cudaCheck(cudaGetLastError());
}

void fused_residual_forward3(floatX* residual, floatX* normed, float* mean, float* rstd,
                             const floatX* inp1, const floatX* inp2, const floatX* weight, const floatX* bias,
                             int N, int C, int block_size) {
    assert(block_size % 32 == 0);
    fused_residual_forward_kernel3<<<ceil_div(N * 32, block_size), block_size>>>(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C);
    cudaCheck(cudaGetLastError());
}

void fused_residual_forward4(floatX* residual, floatX* normed, float* mean, float* rstd,
                             const floatX* inp1, const floatX* inp2, const floatX* weight, const floatX* bias,
                             int N, int C, int block_size) {
    assert(block_size % 32 == 0);
    assert(C % (32 * x128::size) == 0);
    fused_residual_forward_kernel4<<<ceil_div(N * 32, block_size), block_size>>>(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C);
    cudaCheck(cudaGetLastError());
}

void fused_residual_forward5(floatX* residual, floatX* normed, float* mean, float* rstd,
                             const floatX* inp1, const floatX* inp2, const floatX* weight, const floatX* bias,
                             int N, int C, int block_size) {
    assert(block_size % 32 == 0);
    assert(C % x128::size == 0);
    int block_y = block_size / 32;
    size_t smem = (2 + block_y) * C * sizeof(floatX);
    // >48KB needs opt-in; if the GPU can't give it, use kernel 4 instead
    cudaError_t status = cudaFuncSetAttribute(fused_residual_forward_kernel5, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaGetLastError(); // clear the error a failed attribute call leaves behind
    if (status == cudaSuccess) {
        fused_residual_forward_kernel5<<<ceil_div(N, block_y), dim3(32, block_y), smem>>>(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C);
    } else {
        fused_residual_forward_kernel4<<<ceil_div(N * 32, block_size), block_size>>>(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C);
    }
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void fused_residual_forward(int kernel_num, floatX* residual, floatX* normed, float* mean, float* rstd,
                            const floatX* inp1, const floatX* inp2, const floatX* weight, const floatX* bias,
                            int N, int C, int block_size) {
    switch (kernel_num) {
        case 1: fused_residual_forward1(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C, block_size); break;
        case 2: fused_residual_forward2(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C, block_size); break;
        case 3: fused_residual_forward3(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C, block_size); break;
        case 4: fused_residual_forward4(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C, block_size); break;
        case 5: fused_residual_forward5(residual, normed, mean, rstd, inp1, inp2, weight, bias, N, C, block_size); break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    int B = 8;
    int T = 1024;
    int C = 768;
    int N = B * T;

    float* residual = (float*)malloc(N * C * sizeof(float));
    float* normed = (float*)malloc(N * C * sizeof(float));
    float* mean = (float*)malloc(N * sizeof(float));
    float* rstd = (float*)malloc(N * sizeof(float));
    float* inp1 = make_random_float(N * C);
    float* inp2 = make_random_float(N * C);
    float* weight = make_random_float(C);
    float* bias = make_random_float(C);

    // reference sees the same 16-bit rounding as the GPU: inputs, params and the stored residual
    for (int i = 0; i < N * C; i++) { inp1[i] = (float)(floatX)inp1[i]; inp2[i] = (float)(floatX)inp2[i]; }
    for (int i = 0; i < C; i++) { weight[i] = (float)(floatX)weight[i]; bias[i] = (float)(floatX)bias[i]; }
    residual_forward_cpu(residual, inp1, inp2, N * C);
    for (int i = 0; i < N * C; i++) { residual[i] = (float)(floatX)residual[i]; }
    layernorm_forward_cpu(normed, mean, rstd, residual, weight, bias, B, T, C);

    floatX *d_residual, *d_normed, *d_inp1, *d_inp2, *d_weight, *d_bias;
    float *d_mean, *d_rstd;
    cudaCheck(cudaMalloc(&d_residual, N * C * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_normed, N * C * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_mean, N * sizeof(float)));
    cudaCheck(cudaMalloc(&d_rstd, N * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp1, N * C * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_inp2, N * C * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_weight, C * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_bias, C * sizeof(floatX)));
    cudaCheck(memcpy_convert(d_inp1, inp1, N * C));
    cudaCheck(memcpy_convert(d_inp2, inp2, N * C));
    cudaCheck(memcpy_convert(d_weight, weight, C));
    cudaCheck(memcpy_convert(d_bias, bias, C));

    int kernel_num = 1;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

#if !defined(ENABLE_BF16) && !defined(ENABLE_FP16)
    float tol = 1e-5f;
    float tol_out = 1e-5f;
#else
    float tol = 1e-4f;     // mean/rstd are fp32 from the same rounded residual
    float tol_out = 1e-2f; // normed is rounded to 16 bits on store
#endif

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        fused_residual_forward(kernel_num, d_residual, d_normed, d_mean, d_rstd, d_inp1, d_inp2, d_weight, d_bias, N, C, block_size);
        validate_result(d_residual, residual, "residual", N * C, tol);
        validate_result(d_normed, normed, "normed", N * C, tol_out);
        validate_result(d_mean, mean, "mean", N, tol);
        validate_result(d_rstd, rstd, "rstd", N, tol);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 1000;
        float elapsed_time = benchmark_kernel(repeat_times, fused_residual_forward, kernel_num,
                                              d_residual, d_normed, d_mean, d_rstd, d_inp1, d_inp2, d_weight, d_bias,
                                              N, C, block_size);
        // minimum traffic: read inp1, inp2; write residual, normed
        long memory_ops = 4L * N * C * sizeof(floatX);
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(residual); free(normed); free(mean); free(rstd);
    free(inp1); free(inp2); free(weight); free(bias);
    cudaCheck(cudaFree(d_residual)); cudaCheck(cudaFree(d_normed));
    cudaCheck(cudaFree(d_mean)); cudaCheck(cudaFree(d_rstd));
    cudaCheck(cudaFree(d_inp1)); cudaCheck(cudaFree(d_inp2));
    cudaCheck(cudaFree(d_weight)); cudaCheck(cudaFree(d_bias));
    return 0;
}
