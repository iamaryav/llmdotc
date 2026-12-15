/*
Kernels for matmul backward pass bias only: dbias[o] += sum over (b,t) of dout[b,t,o]

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt matmul_backward_bias.cu -o matmul_backward_bias
add -DENABLE_BF16 or -DENABLE_FP16 for 16-bit dout/dbias (sums stay fp32)

version 1 is naive: thread per output channel, loops over all B*T rows (coalesced, but only OC threads)
./matmul_backward_bias 1

version 2 is block per channel with shared memory tree reduction over rows
./matmul_backward_bias 2

version 3 is block per channel with warp shuffle reductions (cooperative groups)
./matmul_backward_bias 3

version 4 is coalesced: lanes map to adjacent channels, warps split rows, smem reduce across warps
./matmul_backward_bias 4

version 5 splits rows across blocks too (2D grid), writes partials to scratch, second kernel reduces deterministically
./matmul_backward_bias 5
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

void matmul_backward_bias_cpu(float* dbias, const float* dout, int B, int T, int OC) {
    for (int o = 0; o < OC; o++) {
        double sum = 0.0; // double so the reference itself is accurate
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < T; t++) {
                sum += dout[b * T * OC + t * OC + o];
            }
        }
        dbias[o] += sum;
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// kernel 1: thread per channel; neighbouring threads read neighbouring channels so loads are coalesced, but only OC threads total
__global__ void matmul_backward_bias_kernel1(floatX* dbias, const floatX* dout, int N, int OC) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= OC) return;
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        sum += (float)dout[i * OC + o];
    }
    dbias[o] = (floatX)((float)dbias[o] + sum);
}

// kernel 2: block per channel, threads stride rows, smem tree reduction (strided reads -> uncoalesced)
__global__ void matmul_backward_bias_kernel2(floatX* dbias, const floatX* dout, int N, int OC) {
    extern __shared__ float shared[];
    int o = blockIdx.x;
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += (float)dout[i * OC + o];
    }
    shared[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dbias[o] = (floatX)((float)dbias[o] + shared[0]);
    }
}

// kernel 3: same mapping as 2, warp shuffles reduce inside warps, smem only for the per-warp partials
__global__ void matmul_backward_bias_kernel3(floatX* dbias, const floatX* dout, int N, int OC) {
    __shared__ float shared[32]; // one slot per warp
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int o = blockIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int num_warps = blockDim.x / 32;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += (float)dout[i * OC + o];
    }
    sum = cg::reduce(warp, sum, cg::plus<float>{});
    if (lane_id == 0) { shared[warp_id] = sum; }
    __syncthreads();
    // first warp reduces the per-warp sums
    if (warp_id == 0) {
        sum = (lane_id < num_warps) ? shared[lane_id] : 0.0f;
        sum = cg::reduce(warp, sum, cg::plus<float>{});
        if (lane_id == 0) { dbias[o] = (floatX)((float)dbias[o] + sum); }
    }
}

// kernel 4: block covers 32 channels; lane -> channel (coalesced), warp -> row subset; smem reduces over warps
__global__ void matmul_backward_bias_kernel4(floatX* dbias, const floatX* dout, int N, int OC) {
    extern __shared__ float smem[]; // [num_warps][32]
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int num_warps = blockDim.x / 32;
    int o = blockIdx.x * 32 + lane_id; // channel for this lane

    float sum = 0.0f;
    if (o < OC) {
        for (int i = warp_id; i < N; i += num_warps) {
            sum += (float)dout[i * OC + o]; // a warp reads 32 consecutive elements = one coalesced transaction
        }
    }
    smem[warp_id * 32 + lane_id] = sum;
    __syncthreads();
    // warp 0 sums the column of partials for its lane's channel
    if (warp_id == 0 && o < OC) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; w++) {
            total += smem[w * 32 + lane_id];
        }
        dbias[o] = (floatX)((float)dbias[o] + total);
    }
}

// kernel 5 (part 1): grid (OC/32, row_blocks); each block sums its row slice for 32 channels into scratch
__global__ void matmul_backward_bias_kernel5(float* scratch, const floatX* dout, int N, int OC) {
    extern __shared__ float smem[]; // [num_warps][32]
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int num_warps = blockDim.x / 32;
    int o = blockIdx.x * 32 + lane_id;
    int rows_per_block = ceil_div(N, (int)gridDim.y);
    int row_start = blockIdx.y * rows_per_block;
    int row_end = min(N, row_start + rows_per_block);

    float sum = 0.0f;
    if (o < OC) {
        for (int i = row_start + warp_id; i < row_end; i += num_warps) {
            sum += (float)dout[i * OC + o];
        }
    }
    smem[warp_id * 32 + lane_id] = sum;
    __syncthreads();
    if (warp_id == 0 && o < OC) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; w++) {
            total += smem[w * 32 + lane_id];
        }
        scratch[blockIdx.y * OC + o] = total; // partial for this row slice
    }
}

// kernel 5 (part 2): thread per channel sums fp32 row-slice partials in fixed order, one cast to floatX
__global__ void reduce_add_sum_kernel(floatX* dbias, const float* scratch, int num_slices, int OC) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= OC) return;
    float sum = 0.0f;
    for (int s = 0; s < num_slices; s++) {
        sum += scratch[s * OC + o];
    }
    dbias[o] = (floatX)((float)dbias[o] + sum);
}

// ----------------------------------------------------------------------------
// kernel launchers

void matmul_backward_bias1(floatX* dbias, float* scratch, const floatX* dout, int B, int T, int OC, int block_size) {
    matmul_backward_bias_kernel1<<<ceil_div(OC, block_size), block_size>>>(dbias, dout, B * T, OC);
    cudaCheck(cudaGetLastError());
}

void matmul_backward_bias2(floatX* dbias, float* scratch, const floatX* dout, int B, int T, int OC, int block_size) {
    // block per channel
    matmul_backward_bias_kernel2<<<OC, block_size, block_size * sizeof(float)>>>(dbias, dout, B * T, OC);
    cudaCheck(cudaGetLastError());
}

void matmul_backward_bias3(floatX* dbias, float* scratch, const floatX* dout, int B, int T, int OC, int block_size) {
    assert(block_size % 32 == 0);
    matmul_backward_bias_kernel3<<<OC, block_size>>>(dbias, dout, B * T, OC);
    cudaCheck(cudaGetLastError());
}

void matmul_backward_bias4(floatX* dbias, float* scratch, const floatX* dout, int B, int T, int OC, int block_size) {
    assert(block_size % 32 == 0);
    // 32 channels per block
    matmul_backward_bias_kernel4<<<ceil_div(OC, 32), block_size, block_size * sizeof(float)>>>(dbias, dout, B * T, OC);
    cudaCheck(cudaGetLastError());
}

#define BIAS_ROW_SLICES 32 // row splits for kernel 5, scratch holds [slices][OC]
void matmul_backward_bias5(floatX* dbias, float* scratch, const floatX* dout, int B, int T, int OC, int block_size) {
    assert(block_size % 32 == 0);
    dim3 grid(ceil_div(OC, 32), BIAS_ROW_SLICES); // more blocks than kernel 4 -> fills the GPU
    matmul_backward_bias_kernel5<<<grid, block_size, block_size * sizeof(float)>>>(scratch, dout, B * T, OC);
    cudaCheck(cudaGetLastError());
    reduce_add_sum_kernel<<<ceil_div(OC, 256), 256>>>(dbias, scratch, BIAS_ROW_SLICES, OC);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void matmul_backward_bias(int kernel_num, floatX* dbias, float* scratch, const floatX* dout,
                          int B, int T, int OC, int block_size) {
    switch (kernel_num) {
        case 1: matmul_backward_bias1(dbias, scratch, dout, B, T, OC, block_size); break;
        case 2: matmul_backward_bias2(dbias, scratch, dout, B, T, OC, block_size); break;
        case 3: matmul_backward_bias3(dbias, scratch, dout, B, T, OC, block_size); break;
        case 4: matmul_backward_bias4(dbias, scratch, dout, B, T, OC, block_size); break;
        case 5: matmul_backward_bias5(dbias, scratch, dout, B, T, OC, block_size); break;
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
    int OC = 4 * C; // biggest bias in the model (MLP up projection)

    float* dbias = make_zeros_float(OC);
    float* dout = make_random_float(B * T * OC);
    for (int i = 0; i < B * T * OC; i++) { dout[i] = (float)(floatX)dout[i]; } // reference sees the same rounded dout
    matmul_backward_bias_cpu(dbias, dout, B, T, OC);

    floatX *d_dbias, *d_dout;
    float* d_scratch;
    cudaCheck(cudaMalloc(&d_dbias, OC * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_dout, B * T * OC * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_scratch, BIAS_ROW_SLICES * OC * sizeof(float)));
    cudaCheck(memcpy_convert(d_dout, dout, B * T * OC));

    int kernel_num = 5;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

#if !defined(ENABLE_BF16) && !defined(ENABLE_FP16)
    float tol = 5e-3f;
#else
    float tol = 1e-1f; // |dbias| ~ 50, final value is rounded to 16 bits
#endif

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemset(d_dbias, 0, OC * sizeof(floatX))); // += semantics
        matmul_backward_bias(kernel_num, d_dbias, d_scratch, d_dout, B, T, OC, block_size);
        validate_result(d_dbias, dbias, "dbias", OC, tol);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;
        float elapsed_time = benchmark_kernel(repeat_times, matmul_backward_bias, kernel_num,
                                              d_dbias, d_scratch, d_dout, B, T, OC, block_size);
        long memory_ops = (long)B * T * OC * sizeof(floatX); // read dout once
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(dbias);
    free(dout);
    cudaCheck(cudaFree(d_dbias));
    cudaCheck(cudaFree(d_dout));
    cudaCheck(cudaFree(d_scratch));
    return 0;
}
