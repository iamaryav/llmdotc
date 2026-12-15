/*
Global gradient norm for gradient clipping: norm = sqrt(sum_i g[i]^2) over all parameters.
Kernels write the sum of squares; sqrt and the clip scale are done on host/later.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt global_norm.cu -o global_norm
add -DENABLE_BF16 or -DENABLE_FP16 for 16-bit grads (sum of squares stays fp32)

version 1 is grid-stride accumulate, smem block reduce, one atomicAdd per block
./global_norm 1

version 2 is grid-stride accumulate, warp shuffle reduce, one atomicAdd per warp
./global_norm 2

version 3 is deterministic: per-block partials to scratch, second tiny kernel sums them in fixed order
./global_norm 3

version 4 is version 3 with 128-bit loads
./global_norm 4
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <assert.h>
// #define ENABLE_BF16
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

float global_norm_squared_cpu(const float* data, size_t count) {
    double acc = 0.0; // double so the reference is exact enough at ~1e8 terms
    for (size_t i = 0; i < count; i++) {
        acc += (double)data[i] * data[i];
    }
    return (float)acc;
}

// ----------------------------------------------------------------------------
// GPU kernels

__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

// block-wide sum: warps reduce, warp 0 reduces the per-warp sums; result valid in thread 0
__device__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    val = warp_reduce_sum(val);
    if (lane == 0) { shared[warp_id] = val; }
    __syncthreads();
    val = (lane < num_warps) ? shared[lane] : 0.0f;
    if (warp_id == 0) { val = warp_reduce_sum(val); }
    return val;
}

// kernel 1: grid-stride loop, smem tree reduce, atomic per block
__global__ void norm_kernel1(float* out, const floatX* data, size_t count) {
    extern __shared__ float shared[];
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        float v = (float)data[i];
        acc += v * v;
    }
    shared[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        if (threadIdx.x < stride) { shared[threadIdx.x] += shared[threadIdx.x + stride]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { atomicAdd(out, shared[0]); }
}

// kernel 2: grid-stride loop, warp shuffle reduce, atomic per warp (no smem, no __syncthreads)
__global__ void norm_kernel2(float* out, const floatX* data, size_t count) {
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        float v = (float)data[i];
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    if (threadIdx.x % 32 == 0) { atomicAdd(out, acc); }
}

// kernel 3 part 1: each block writes its partial sum (fixed grid -> fixed summation order)
__global__ void norm_kernel3(float* partials, const floatX* data, size_t count) {
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        float v = (float)data[i];
        acc += v * v;
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) { partials[blockIdx.x] = acc; }
}

// kernel 3/4 part 2: one block sums the partials
__global__ void sum_partials_kernel(float* out, const float* partials, int num_partials) {
    float acc = 0.0f;
    for (int i = threadIdx.x; i < num_partials; i += blockDim.x) {
        acc += partials[i];
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) { *out = acc; }
}

// kernel 4 part 1: x128 loads (4 fp32 or 8 bf16/fp16), scalar tail handled separately
__global__ void norm_kernel4(float* partials, const floatX* data, size_t count) {
    float acc = 0.0f;
    size_t count4 = count / x128::size;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count4; i += (size_t)gridDim.x * blockDim.x) {
        x128 v = load128cs(data + i * x128::size); // read-once
        for (int k = 0; k < x128::size; k++) { float x = (float)v[k]; acc += x * x; }
    }
    // leftover count % x128::size elements
    size_t tail = count4 * x128::size + (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tail < count) { float x = (float)data[tail]; acc += x * x; }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) { partials[blockIdx.x] = acc; }
}

// ----------------------------------------------------------------------------
// kernel launchers

// enough blocks to fill the GPU, fixed so versions 3/4 stay deterministic
int norm_grid_size(int block_size) {
    return cuda_num_SMs * (cuda_threads_per_SM / block_size);
}

void global_norm1(float* out, float* partials, const floatX* data, size_t count, int block_size) {
    cudaCheck(cudaMemset(out, 0, sizeof(float))); // atomics accumulate into out
    norm_kernel1<<<norm_grid_size(block_size), block_size, block_size * sizeof(float)>>>(out, data, count);
    cudaCheck(cudaGetLastError());
}

void global_norm2(float* out, float* partials, const floatX* data, size_t count, int block_size) {
    assert(block_size % 32 == 0);
    cudaCheck(cudaMemset(out, 0, sizeof(float)));
    norm_kernel2<<<norm_grid_size(block_size), block_size>>>(out, data, count);
    cudaCheck(cudaGetLastError());
}

void global_norm3(float* out, float* partials, const floatX* data, size_t count, int block_size) {
    assert(block_size % 32 == 0);
    int grid_size = norm_grid_size(block_size);
    norm_kernel3<<<grid_size, block_size>>>(partials, data, count);
    cudaCheck(cudaGetLastError());
    sum_partials_kernel<<<1, 1024>>>(out, partials, grid_size);
    cudaCheck(cudaGetLastError());
}

void global_norm4(float* out, float* partials, const floatX* data, size_t count, int block_size) {
    assert(block_size % 32 == 0);
    int grid_size = norm_grid_size(block_size);
    // tail trick needs grid*block >= count % x128::size
    norm_kernel4<<<grid_size, block_size>>>(partials, data, count);
    cudaCheck(cudaGetLastError());
    sum_partials_kernel<<<1, 1024>>>(out, partials, grid_size);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void global_norm(int kernel_num, float* out, float* partials, const floatX* data, size_t count, int block_size) {
    switch (kernel_num) {
        case 1: global_norm1(out, partials, data, count, block_size); break;
        case 2: global_norm2(out, partials, data, count, block_size); break;
        case 3: global_norm3(out, partials, data, count, block_size); break;
        case 4: global_norm4(out, partials, data, count, block_size); break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    size_t num_params = 124475904 + 3; // ~GPT-2 124M, +3 to exercise the f128 tail path
    float* grads = make_random_float(num_params);
    for (size_t i = 0; i < num_params; i++) { grads[i] = (float)(floatX)grads[i]; } // reference sees the same rounded grads
    float expected = global_norm_squared_cpu(grads, num_params);

    floatX* d_grads;
    float *d_out, *d_partials;
    cudaCheck(cudaMalloc(&d_grads, num_params * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_out, sizeof(float)));
    cudaCheck(cudaMalloc(&d_partials, cuda_num_SMs * (cuda_threads_per_SM / 32) * sizeof(float))); // max grid size
    cudaCheck(memcpy_convert(d_grads, grads, num_params));

    int kernel_num = 4;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        global_norm(kernel_num, d_out, d_partials, d_grads, num_params, block_size);
        // ~4e7 total, fp32 partial sums lose a few digits: compare relatively
        validate_result(d_out, &expected, "norm^2", 1, expected * 1e-5f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;
        float elapsed_time = benchmark_kernel(repeat_times, global_norm, kernel_num,
                                              d_out, d_partials, d_grads, num_params, block_size);
        long memory_ops = num_params * sizeof(floatX); // read every gradient once
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(grads);
    cudaCheck(cudaFree(d_grads));
    cudaCheck(cudaFree(d_out));
    cudaCheck(cudaFree(d_partials));
    return 0;
}
