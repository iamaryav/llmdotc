/*
Triangular matmul for causal attention scores: preatt[b,h,t1,t2] = q[b,t1,h,:] . k[b,t2,h,:] * scale, for t2 <= t1
qkv (B,T,3C) packed as [q | k | v], NH heads, HS = C / NH, preatt (B,NH,T,T)
Upper triangle (t2 > t1) is masked later by softmax, so kernels may leave it as anything.

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt trimat_forward.cu -o trimat_forward

version 1 is naive: thread per (b,h,t1,t2), reads qkv directly, skips the upper triangle
OMP_NUM_THREADS=8 ./trimat_forward 1

version 2 permutes q,k to (B,NH,T,HS) then one cuBLAS strided batched gemm (computes the full square, 2x waste)
OMP_NUM_THREADS=8 ./trimat_forward 2

version 3 is smem tiled 16x16, blocks above the diagonal exit early
OMP_NUM_THREADS=8 ./trimat_forward 3

version 4 is register blocked 64x64 tiles (4x4 per thread) reading qkv directly, skipping upper tiles
OMP_NUM_THREADS=8 ./trimat_forward 4
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <float.h>
#include <omp.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void trimat_cpu(float* preatt, const float* qkv, int B, int T, int C, int NH) {
    int C3 = 3 * C;
    int hs = C / NH;
    float scale = 1.0f / sqrtf(hs);
    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t1 = 0; t1 < T; t1++) {
                const float* q = qkv + b * T * C3 + t1 * C3 + h * hs;
                float* row = preatt + b * NH * T * T + h * T * T + t1 * T;
                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 > t1) {
                        row[t2] = -INFINITY; // masked, skipped by validate_result
                        continue;
                    }
                    const float* k = qkv + b * T * C3 + t2 * C3 + h * hs + C; // +C: k section
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        val += q[i] * k[i];
                    }
                    row[t2] = val * scale;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// kernel 1: thread per output score; x -> t2 so neighbouring threads write neighbouring floats
__global__ void trimat_kernel1(float* preatt, const float* qkv, int B, int T, int C, int NH) {
    int t2 = blockIdx.x * blockDim.x + threadIdx.x;
    int t1 = blockIdx.y;
    int bh = blockIdx.z; // b * NH + h
    if (t2 >= T || t2 > t1) return; // upper triangle: no work
    int b = bh / NH;
    int h = bh % NH;
    int C3 = 3 * C;
    int hs = C / NH;
    const float* q = qkv + b * T * C3 + t1 * C3 + h * hs;
    const float* k = qkv + b * T * C3 + t2 * C3 + h * hs + C;
    float val = 0.0f;
    for (int i = 0; i < hs; i++) {
        val += q[i] * k[i];
    }
    preatt[(size_t)bh * T * T + t1 * T + t2] = val * rsqrtf((float)hs);
}

// (B,T,3,NH,HS) -> q,k as (B,NH,T,HS), so each head is a contiguous (T,HS) matrix
__global__ void permute_qk_kernel(float* q, float* k, const float* qkv, int B, int T, int NH, int hs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // flat index into q/k
    if (idx >= B * NH * T * hs) return;
    int b = idx / (NH * T * hs);
    int rest = idx % (NH * T * hs);
    int h = rest / (T * hs);
    rest = rest % (T * hs);
    int t = rest / hs;
    int d = rest % hs;
    int src = b * T * 3 * NH * hs + t * 3 * NH * hs + h * hs + d;
    q[idx] = qkv[src];
    k[idx] = qkv[src + NH * hs];
}

// kernel 3: block computes a 16x16 tile of one (b,h) score matrix; tiles fully above diagonal return
#define TILE 16
__global__ void trimat_kernel3(float* preatt, const float* qkv, int B, int T, int C, int NH) {
    __shared__ float q_s[TILE][TILE];
    __shared__ float k_s[TILE][TILE + 1]; // padded, read down columns
    int bh = blockIdx.z;
    int t1_0 = blockIdx.y * TILE;
    int t2_0 = blockIdx.x * TILE;
    if (t2_0 > t1_0 + TILE - 1) return; // whole tile is masked, uniform per block so no sync hazard
    int b = bh / NH;
    int h = bh % NH;
    int C3 = 3 * C;
    int hs = C / NH;
    int tx = threadIdx.x; // -> t2
    int ty = threadIdx.y; // -> t1
    const float* base = qkv + b * T * C3 + h * hs;

    float val = 0.0f;
    for (int d0 = 0; d0 < hs; d0 += TILE) {
        // load q rows t1_0..+16 and k rows t2_0..+16, coalesced along d
        q_s[ty][tx] = base[(t1_0 + ty) * C3 + d0 + tx];
        k_s[ty][tx] = base[(t2_0 + ty) * C3 + C + d0 + tx];
        __syncthreads();
        for (int d = 0; d < TILE; d++) {
            val += q_s[ty][d] * k_s[tx][d];
        }
        __syncthreads();
    }
    int t1 = t1_0 + ty;
    int t2 = t2_0 + tx;
    if (t2 <= t1) {
        preatt[(size_t)bh * T * T + t1 * T + t2] = val * rsqrtf((float)hs);
    }
}

// kernel 4: 64x64 tile per block, 16x16 threads, each computes 4x4 scores; d step 16
#define BT 64
#define BD 16
#define TT 4
__global__ void trimat_kernel4(float* preatt, const float* qkv, int B, int T, int C, int NH) {
    __shared__ float q_s[BD][BT]; // d-major so inner loop reads contiguous t
    __shared__ float k_s[BD][BT];
    int bh = blockIdx.z;
    int t1_0 = blockIdx.y * BT;
    int t2_0 = blockIdx.x * BT;
    if (t2_0 > t1_0 + BT - 1) return; // skip ~half the tiles
    int b = bh / NH;
    int h = bh % NH;
    int C3 = 3 * C;
    int hs = C / NH;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const float* base = qkv + b * T * C3 + h * hs;

    float acc[TT][TT] = {0.0f};
    float reg_q[TT];
    float reg_k[TT];
    for (int d0 = 0; d0 < hs; d0 += BD) {
        // 64x16 = 1024 floats per matrix, 4 per thread
        for (int i = 0; i < (BT * BD) / 256; i++) {
            int idx = tid + i * 256;
            int r = idx / BD; // t inside tile
            int c = idx % BD; // d inside tile
            q_s[c][r] = base[(t1_0 + r) * C3 + d0 + c];
            k_s[c][r] = base[(t2_0 + r) * C3 + C + d0 + c];
        }
        __syncthreads();
        for (int d = 0; d < BD; d++) {
            for (int i = 0; i < TT; i++) { reg_q[i] = q_s[d][threadIdx.y * TT + i]; }
            for (int j = 0; j < TT; j++) { reg_k[j] = k_s[d][threadIdx.x * TT + j]; }
            for (int i = 0; i < TT; i++) {
                for (int j = 0; j < TT; j++) {
                    acc[i][j] += reg_q[i] * reg_k[j];
                }
            }
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)hs);
    for (int i = 0; i < TT; i++) {
        int t1 = t1_0 + threadIdx.y * TT + i;
        for (int j = 0; j < TT; j++) {
            int t2 = t2_0 + threadIdx.x * TT + j;
            if (t2 <= t1) {
                preatt[(size_t)bh * T * T + t1 * T + t2] = acc[i][j] * scale;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void trimat_forward1(float* preatt, float* q, float* k, const float* qkv, int B, int T, int C, int NH, int block_size) {
    dim3 grid(ceil_div(T, block_size), T, B * NH);
    trimat_kernel1<<<grid, block_size>>>(preatt, qkv, B, T, C, NH);
    cudaCheck(cudaGetLastError());
}

void trimat_forward2(float* preatt, float* q, float* k, const float* qkv, int B, int T, int C, int NH, int block_size) {
    int hs = C / NH;
    int total = B * NH * T * hs;
    permute_qk_kernel<<<ceil_div(total, block_size), block_size>>>(q, k, qkv, B, T, NH, hs);
    cudaCheck(cudaGetLastError());
    // per head, row-major P = Q K^T  <=>  col-major P^T = K Q^T
    // K row-major (T,hs) is col-major (hs,T) -> OP_T gives (T,hs); Q likewise -> OP_N gives (hs,T)
    const float alpha = 1.0f / sqrtf(hs);
    const float beta = 0.0f;
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                          T, T, hs,
                                          &alpha,
                                          k, hs, T * hs,
                                          q, hs, T * hs,
                                          &beta,
                                          preatt, T, T * T,
                                          B * NH));
}

void trimat_forward3(float* preatt, float* q, float* k, const float* qkv, int B, int T, int C, int NH, int block_size) {
    // block_size unused, tile fixed at 16x16
    assert(T % TILE == 0 && (C / NH) % TILE == 0);
    dim3 grid(T / TILE, T / TILE, B * NH);
    dim3 block(TILE, TILE);
    trimat_kernel3<<<grid, block>>>(preatt, qkv, B, T, C, NH);
    cudaCheck(cudaGetLastError());
}

void trimat_forward4(float* preatt, float* q, float* k, const float* qkv, int B, int T, int C, int NH, int block_size) {
    // block_size unused, 16x16 threads per 64x64 tile
    assert(T % BT == 0 && (C / NH) % BD == 0);
    dim3 grid(T / BT, T / BT, B * NH);
    dim3 block(BT / TT, BT / TT);
    trimat_kernel4<<<grid, block>>>(preatt, qkv, B, T, C, NH);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void trimat_forward(int kernel_num,
                    float* preatt, float* q, float* k, const float* qkv,
                    int B, int T, int C, int NH, int block_size) {
    switch (kernel_num) {
        case 1: trimat_forward1(preatt, q, k, qkv, B, T, C, NH, block_size); break;
        case 2: trimat_forward2(preatt, q, k, qkv, B, T, C, NH, block_size); break;
        case 3: trimat_forward3(preatt, q, k, qkv, B, T, C, NH, block_size); break;
        case 4: trimat_forward4(preatt, q, k, qkv, B, T, C, NH, block_size); break;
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
    int NH = 12;

    size_t att_size = (size_t)B * NH * T * T;
    float* preatt = (float*)malloc(att_size * sizeof(float));
    float* qkv = make_random_float(B * T * 3 * C);

    float *d_preatt, *d_qkv, *d_q, *d_k;
    cudaCheck(cudaMalloc(&d_preatt, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_qkv, B * T * 3 * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_q, B * T * C * sizeof(float))); // permuted copies for version 2
    cudaCheck(cudaMalloc(&d_k, B * T * C * sizeof(float)));
    cudaCheck(cudaMemcpy(d_qkv, qkv, B * T * 3 * C * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 4;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    trimat_cpu(preatt, qkv, B, T, C, NH);

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        trimat_forward(kernel_num, d_preatt, d_q, d_k, d_qkv, B, T, C, NH, block_size);
        validate_result(d_preatt, preatt, "preatt", att_size, 1e-4f); // -inf entries are skipped
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 20;
        float elapsed_time = benchmark_kernel(repeat_times, trimat_forward, kernel_num,
                                              d_preatt, d_q, d_k, d_qkv, B, T, C, NH, block_size);
        // useful flops: only the lower triangle
        float tflops = (float)B * NH * T * T / 2 * (C / NH) * 2 / elapsed_time * 1e3f / 1e12f;
        printf("block_size %4d | time %.4f ms | useful tflops %.2f\n", block_size, elapsed_time, tflops);
    }

    free(preatt);
    free(qkv);
    cudaCheck(cudaFree(d_preatt)); cudaCheck(cudaFree(d_qkv));
    cudaCheck(cudaFree(d_q)); cudaCheck(cudaFree(d_k));
    return 0;
}
