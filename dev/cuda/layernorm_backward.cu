/*
Kernels for layernorm backward pass.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt layernorm_backward.cu -o layernorm_backward

version 1 is naive port from CPU code: thread per row, atomicAdd for dweight/dbias
./layernorm_backward 1

version 2 is warp per row, cooperative groups reductions, atomicAdd for dweight/dbias
./layernorm_backward 2

version 3 accumulates dweight/dbias in shared memory per block, one atomicAdd per block per channel
./layernorm_backward 3

version 4 is deterministic: per-block partials to scratch, then a second kernel reduces them (no atomics)
./layernorm_backward 4

version 5 is version 4 with 128-bit vectorized loads/stores
./layernorm_backward 5
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include "common.h"

namespace cg = cooperative_groups;

// ----------------------------------------------------------------------------
// CPU code reference

// forward is needed to get mean/rstd for the backward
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

// dinp = rstd * (dnorm - mean(dnorm) - norm * mean(dnorm * norm)), dnorm = weight * dout
void layernorm_backward_cpu(float* dinp, float* dweight, float* dbias,
                            const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                            int B, int T, int C) {
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            const float* dout_bt = dout + b * T * C + t * C;
            const float* inp_bt = inp + b * T * C + t * C;
            float* dinp_bt = dinp + b * T * C + t * C;
            float mean_bt = mean[b * T + t];
            float rstd_bt = rstd[b * T + t];

            // two reductions over the row
            float dnorm_mean = 0.0f;
            float dnorm_norm_mean = 0.0f;
            for (int i = 0; i < C; i++) {
                float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                float dnorm_i = weight[i] * dout_bt[i];
                dnorm_mean += dnorm_i;
                dnorm_norm_mean += dnorm_i * norm_bti;
            }
            dnorm_mean = dnorm_mean / C;
            dnorm_norm_mean = dnorm_norm_mean / C;

            // accumulate grads (+=, grads may already hold values)
            for (int i = 0; i < C; i++) {
                float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                float dnorm_i = weight[i] * dout_bt[i];
                dbias[i] += dout_bt[i];
                dweight[i] += norm_bti * dout_bt[i];
                float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
                dinp_bt[i] += dval * rstd_bt;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// kernel 1: thread per row, same math as CPU, atomics on shared dweight/dbias
__global__ void layernorm_backward_kernel1(float* dinp, float* dweight, float* dbias,
                                           const float* dout, const float* inp, const float* weight,
                                           const float* mean, const float* rstd, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // row
    if (idx >= N) return;
    const float* dout_bt = dout + idx * C;
    const float* inp_bt = inp + idx * C;
    float* dinp_bt = dinp + idx * C;
    float mean_bt = mean[idx];
    float rstd_bt = rstd[idx];

    float dnorm_mean = 0.0f;
    float dnorm_norm_mean = 0.0f;
    for (int i = 0; i < C; i++) {
        float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
        float dnorm_i = weight[i] * dout_bt[i];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
    }
    dnorm_mean = dnorm_mean / C;
    dnorm_norm_mean = dnorm_norm_mean / C;

    for (int i = 0; i < C; i++) {
        float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
        float dnorm_i = weight[i] * dout_bt[i];
        atomicAdd(&dbias[i], dout_bt[i]); // every row hits the same C addresses -> heavy contention
        atomicAdd(&dweight[i], norm_bti * dout_bt[i]);
        float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
        dinp_bt[i] += dval * rstd_bt;
    }
}

// kernel 2: warp per row, lanes stride over C, warp reduce for the two means
__global__ void layernorm_backward_kernel2(float* dinp, float* dweight, float* dbias,
                                           const float* dout, const float* inp, const float* weight,
                                           const float* mean, const float* rstd, int N, int C) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank(); // row
    if (idx >= N) return;
    const float* dout_bt = dout + idx * C;
    const float* inp_bt = inp + idx * C;
    float* dinp_bt = dinp + idx * C;
    float mean_bt = mean[idx];
    float rstd_bt = rstd[idx];

    float dnorm_mean = 0.0f;
    float dnorm_norm_mean = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
        float dnorm_i = weight[i] * dout_bt[i];
        dnorm_mean += dnorm_i;
        dnorm_norm_mean += dnorm_i * norm_bti;
    }
    dnorm_mean = cg::reduce(warp, dnorm_mean, cg::plus<float>{}) / C;
    dnorm_norm_mean = cg::reduce(warp, dnorm_norm_mean, cg::plus<float>{}) / C;

    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
        float dnorm_i = weight[i] * dout_bt[i];
        atomicAdd(&dbias[i], dout_bt[i]); // coalesced, but still N-way contention per channel
        atomicAdd(&dweight[i], norm_bti * dout_bt[i]);
        float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
        dinp_bt[i] += dval * rstd_bt;
    }
}

// kernel 3: warp per row, block accumulates dweight/dbias in smem, flushes with one atomic per channel
__global__ void layernorm_backward_kernel3(float* dinp, float* dweight, float* dbias,
                                           const float* dout, const float* inp, const float* weight,
                                           const float* mean, const float* rstd, int N, int C) {
    extern __shared__ float shared[]; // [dbias C][dweight C]
    float* dbias_shared = shared;
    float* dweight_shared = shared + C;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        dbias_shared[i] = 0.0f;
        dweight_shared[i] = 0.0f;
    }
    __syncthreads();

    // grid-stride over rows so each block processes many rows before flushing
    int warps_per_grid = gridDim.x * warp.meta_group_size();
    for (int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank(); idx < N; idx += warps_per_grid) {
        const float* dout_bt = dout + idx * C;
        const float* inp_bt = inp + idx * C;
        float* dinp_bt = dinp + idx * C;
        float mean_bt = mean[idx];
        float rstd_bt = rstd[idx];

        float dnorm_mean = 0.0f;
        float dnorm_norm_mean = 0.0f;
        for (int i = warp.thread_rank(); i < C; i += warp.size()) {
            float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
            float dnorm_i = weight[i] * dout_bt[i];
            dnorm_mean += dnorm_i;
            dnorm_norm_mean += dnorm_i * norm_bti;
        }
        dnorm_mean = cg::reduce(warp, dnorm_mean, cg::plus<float>{}) / C;
        dnorm_norm_mean = cg::reduce(warp, dnorm_norm_mean, cg::plus<float>{}) / C;

        for (int i = warp.thread_rank(); i < C; i += warp.size()) {
            float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
            float dnorm_i = weight[i] * dout_bt[i];
            atomicAdd(&dbias_shared[i], dout_bt[i]); // smem atomics, contention only between warps of this block
            atomicAdd(&dweight_shared[i], norm_bti * dout_bt[i]);
            float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
            dinp_bt[i] += dval * rstd_bt;
        }
    }
    __syncthreads();
    // one global atomic per channel per block
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        atomicAdd(&dbias[i], dbias_shared[i]);
        atomicAdd(&dweight[i], dweight_shared[i]);
    }
}

// kernel 4 (part 1): like 3, but each block writes its partial dweight/dbias to scratch[block][2C]
__global__ void layernorm_backward_kernel4(float* dinp, float* scratch,
                                           const float* dout, const float* inp, const float* weight,
                                           const float* mean, const float* rstd, int N, int C) {
    extern __shared__ float shared[]; // [dbias C][dweight C]
    float* dbias_shared = shared;
    float* dweight_shared = shared + C;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int num_warps = warp.meta_group_size();
    int warp_id = warp.meta_group_rank();

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        dbias_shared[i] = 0.0f;
        dweight_shared[i] = 0.0f;
    }
    __syncthreads();

    int warps_per_grid = gridDim.x * num_warps;
    for (int idx = blockIdx.x * num_warps + warp_id; idx < N; idx += warps_per_grid) {
        const float* dout_bt = dout + idx * C;
        const float* inp_bt = inp + idx * C;
        float* dinp_bt = dinp + idx * C;
        float mean_bt = mean[idx];
        float rstd_bt = rstd[idx];

        float dnorm_mean = 0.0f;
        float dnorm_norm_mean = 0.0f;
        for (int i = warp.thread_rank(); i < C; i += warp.size()) {
            float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
            float dnorm_i = weight[i] * dout_bt[i];
            dnorm_mean += dnorm_i;
            dnorm_norm_mean += dnorm_i * norm_bti;
        }
        dnorm_mean = cg::reduce(warp, dnorm_mean, cg::plus<float>{}) / C;
        dnorm_norm_mean = cg::reduce(warp, dnorm_norm_mean, cg::plus<float>{}) / C;

        for (int i = warp.thread_rank(); i < C; i += warp.size()) {
            float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
            float dnorm_i = weight[i] * dout_bt[i];
            float dval = dnorm_i - dnorm_mean - norm_bti * dnorm_norm_mean;
            dinp_bt[i] += dval * rstd_bt;
        }
        // warps take turns adding into smem -> fixed order, deterministic
        for (int w = 0; w < num_warps; w++) {
            if (w == warp_id) {
                for (int i = warp.thread_rank(); i < C; i += warp.size()) {
                    float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                    dbias_shared[i] += dout_bt[i];
                    dweight_shared[i] += norm_bti * dout_bt[i];
                }
            }
            block.sync(); // launcher makes N % warps_per_grid == 0, so every warp reaches this
        }
    }
    __syncthreads();
    float* scratch_block = scratch + blockIdx.x * 2 * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        scratch_block[i] = dbias_shared[i];
        scratch_block[C + i] = dweight_shared[i];
    }
}

// kernel 4 (part 2): thread per channel sums the per-block partials in fixed order
__global__ void reduce_partials_kernel(float* dweight, float* dbias, const float* scratch, int num_blocks, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; // channel
    if (i >= C) return;
    float db = 0.0f;
    float dw = 0.0f;
    for (int b = 0; b < num_blocks; b++) {
        db += scratch[b * 2 * C + i];     // coalesced across threads
        dw += scratch[b * 2 * C + C + i];
    }
    dbias[i] += db;
    dweight[i] += dw;
}

// kernel 5: kernel 4 with f128 loads (4 floats per lane), C must be divisible by 4*32
__global__ void layernorm_backward_kernel5(float* dinp, float* scratch,
                                           const float* dout, const float* inp, const float* weight,
                                           const float* mean, const float* rstd, int N, int C) {
    extern __shared__ float shared[]; // [dbias C][dweight C]
    float* dbias_shared = shared;
    float* dweight_shared = shared + C;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int num_warps = warp.meta_group_size();
    int warp_id = warp.meta_group_rank();

    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        dbias_shared[i] = 0.0f;
        dweight_shared[i] = 0.0f;
    }
    __syncthreads();

    int warps_per_grid = gridDim.x * num_warps;
    // uniform trip count for every warp so block.sync() inside is safe
    int num_iters = ceil_div(N, warps_per_grid);
    for (int it = 0; it < num_iters; it++) {
        int idx = it * warps_per_grid + blockIdx.x * num_warps + warp_id;
        bool valid = idx < N;
        float mean_bt = valid ? mean[idx] : 0.0f;
        float rstd_bt = valid ? rstd[idx] : 0.0f;

        float dnorm_mean = 0.0f;
        float dnorm_norm_mean = 0.0f;
        if (valid) {
            const float* dout_bt = dout + idx * C;
            const float* inp_bt = inp + idx * C;
            for (int c = warp.thread_rank() * f128::size; c < C; c += warp.size() * f128::size) {
                f128 d = load128cs(dout_bt + c); // read-once streaming
                f128 x = load128cs(inp_bt + c);
                f128 w = load128(weight + c);    // reused by every row, keep cached
                for (int k = 0; k < f128::size; k++) {
                    float norm_bti = (x[k] - mean_bt) * rstd_bt;
                    float dnorm_i = w[k] * d[k];
                    dnorm_mean += dnorm_i;
                    dnorm_norm_mean += dnorm_i * norm_bti;
                }
            }
        }
        dnorm_mean = cg::reduce(warp, dnorm_mean, cg::plus<float>{}) / C;
        dnorm_norm_mean = cg::reduce(warp, dnorm_norm_mean, cg::plus<float>{}) / C;

        if (valid) {
            const float* dout_bt = dout + idx * C;
            const float* inp_bt = inp + idx * C;
            float* dinp_bt = dinp + idx * C;
            for (int c = warp.thread_rank() * f128::size; c < C; c += warp.size() * f128::size) {
                f128 d = load128(dout_bt + c); // second read, likely L2 hit
                f128 x = load128(inp_bt + c);
                f128 w = load128(weight + c);
                f128 di = load128(dinp_bt + c);
                for (int k = 0; k < f128::size; k++) {
                    float norm_bti = (x[k] - mean_bt) * rstd_bt;
                    float dval = w[k] * d[k] - dnorm_mean - norm_bti * dnorm_norm_mean;
                    di[k] += dval * rstd_bt;
                }
                store128(dinp_bt + c, di);
            }
        }
        // deterministic smem accumulation, warps take turns
        for (int w = 0; w < num_warps; w++) {
            if (w == warp_id && valid) {
                const float* dout_bt = dout + idx * C;
                const float* inp_bt = inp + idx * C;
                for (int i = warp.thread_rank(); i < C; i += warp.size()) {
                    float norm_bti = (inp_bt[i] - mean_bt) * rstd_bt;
                    dbias_shared[i] += dout_bt[i];
                    dweight_shared[i] += norm_bti * dout_bt[i];
                }
            }
            block.sync();
        }
    }
    float* scratch_block = scratch + blockIdx.x * 2 * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        scratch_block[i] = dbias_shared[i];
        scratch_block[C + i] = dweight_shared[i];
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void layernorm_backward1(float* dinp, float* dweight, float* dbias, float* scratch,
                         const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                         int B, int T, int C, const int block_size) {
    const int N = B * T;
    const int grid_size = ceil_div(N, block_size); // thread per row
    layernorm_backward_kernel1<<<grid_size, block_size>>>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C);
    cudaCheck(cudaGetLastError());
}

void layernorm_backward2(float* dinp, float* dweight, float* dbias, float* scratch,
                         const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                         int B, int T, int C, const int block_size) {
    assert(block_size % 32 == 0);
    const int N = B * T;
    const int grid_size = ceil_div(N * 32, block_size); // warp per row
    layernorm_backward_kernel2<<<grid_size, block_size>>>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C);
    cudaCheck(cudaGetLastError());
}

void layernorm_backward3(float* dinp, float* dweight, float* dbias, float* scratch,
                         const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                         int B, int T, int C, const int block_size) {
    assert(block_size % 32 == 0);
    const int N = B * T;
    const int grid_size = cuda_num_SMs * 2; // few persistent blocks -> few global atomics
    size_t smem = 2 * C * sizeof(float);
    layernorm_backward_kernel3<<<grid_size, block_size, smem>>>(dinp, dweight, dbias, dout, inp, weight, mean, rstd, N, C);
    cudaCheck(cudaGetLastError());
}

void layernorm_backward4(float* dinp, float* dweight, float* dbias, float* scratch,
                         const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                         int B, int T, int C, const int block_size) {
    assert(block_size % 32 == 0);
    const int N = B * T;
    // pick grid so every warp gets the same number of rows (block.sync() in the loop needs it)
    int warps_per_block = block_size / 32;
    int grid_size = cuda_num_SMs * 2;
    while (N % (grid_size * warps_per_block) != 0) { grid_size--; }
    size_t smem = 2 * C * sizeof(float);
    layernorm_backward_kernel4<<<grid_size, block_size, smem>>>(dinp, scratch, dout, inp, weight, mean, rstd, N, C);
    cudaCheck(cudaGetLastError());
    reduce_partials_kernel<<<ceil_div(C, 256), 256>>>(dweight, dbias, scratch, grid_size, C);
    cudaCheck(cudaGetLastError());
}

void layernorm_backward5(float* dinp, float* dweight, float* dbias, float* scratch,
                         const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                         int B, int T, int C, const int block_size) {
    assert(block_size % 32 == 0);
    assert(C % (32 * f128::size) == 0);
    const int N = B * T;
    const int grid_size = cuda_num_SMs * 2; // handles ragged last iteration itself
    size_t smem = 2 * C * sizeof(float);
    layernorm_backward_kernel5<<<grid_size, block_size, smem>>>(dinp, scratch, dout, inp, weight, mean, rstd, N, C);
    cudaCheck(cudaGetLastError());
    reduce_partials_kernel<<<ceil_div(C, 256), 256>>>(dweight, dbias, scratch, grid_size, C);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void layernorm_backward(int kernel_num,
                        float* dinp, float* dweight, float* dbias, float* scratch,
                        const float* dout, const float* inp, const float* weight, const float* mean, const float* rstd,
                        int B, int T, int C, const int block_size) {
    switch (kernel_num) {
        case 1:
            layernorm_backward1(dinp, dweight, dbias, scratch, dout, inp, weight, mean, rstd, B, T, C, block_size);
            break;
        case 2:
            layernorm_backward2(dinp, dweight, dbias, scratch, dout, inp, weight, mean, rstd, B, T, C, block_size);
            break;
        case 3:
            layernorm_backward3(dinp, dweight, dbias, scratch, dout, inp, weight, mean, rstd, B, T, C, block_size);
            break;
        case 4:
            layernorm_backward4(dinp, dweight, dbias, scratch, dout, inp, weight, mean, rstd, B, T, C, block_size);
            break;
        case 5:
            layernorm_backward5(dinp, dweight, dbias, scratch, dout, inp, weight, mean, rstd, B, T, C, block_size);
            break;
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

    // forward on CPU to get mean/rstd
    float* out = (float*)malloc(B * T * C * sizeof(float));
    float* mean = (float*)malloc(B * T * sizeof(float));
    float* rstd = (float*)malloc(B * T * sizeof(float));
    float* inp = make_random_float(B * T * C);
    float* weight = make_random_float(C);
    float* bias = make_random_float(C);
    layernorm_forward_cpu(out, mean, rstd, inp, weight, bias, B, T, C);

    // backward on CPU, grads start at zero
    float* dout = make_random_float(B * T * C);
    float* dinp = make_zeros_float(B * T * C);
    float* dweight = make_zeros_float(C);
    float* dbias = make_zeros_float(C);
    layernorm_backward_cpu(dinp, dweight, dbias, dout, inp, weight, mean, rstd, B, T, C);

    int kernel_num = 5;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    float *d_dinp, *d_dweight, *d_dbias, *d_scratch, *d_dout, *d_inp, *d_weight, *d_mean, *d_rstd;
    cudaCheck(cudaMalloc(&d_dinp, B * T * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dweight, C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dbias, C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_scratch, cuda_num_SMs * 2 * 2 * C * sizeof(float))); // [grid][2C] partials
    cudaCheck(cudaMalloc(&d_dout, B * T * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp, B * T * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight, C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_mean, B * T * sizeof(float)));
    cudaCheck(cudaMalloc(&d_rstd, B * T * sizeof(float)));
    cudaCheck(cudaMemcpy(d_dout, dout, B * T * C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_inp, inp, B * T * C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight, weight, C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_mean, mean, B * T * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_rstd, rstd, B * T * sizeof(float), cudaMemcpyHostToDevice));

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        // grads accumulate, so zero them before each check
        cudaCheck(cudaMemset(d_dinp, 0, B * T * C * sizeof(float)));
        cudaCheck(cudaMemset(d_dweight, 0, C * sizeof(float)));
        cudaCheck(cudaMemset(d_dbias, 0, C * sizeof(float)));
        layernorm_backward(kernel_num, d_dinp, d_dweight, d_dbias, d_scratch, d_dout, d_inp, d_weight, d_mean, d_rstd, B, T, C, block_size);
        validate_result(d_dinp, dinp, "dinp", B * T * C, 1e-3f);
        validate_result(d_dweight, dweight, "dweight", C, 5e-3f); // sums over B*T rows, order differs from CPU
        validate_result(d_dbias, dbias, "dbias", C, 5e-3f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;
        float elapsed_time = benchmark_kernel(repeat_times, layernorm_backward, kernel_num,
                                              d_dinp, d_dweight, d_dbias, d_scratch, d_dout, d_inp, d_weight, d_mean, d_rstd,
                                              B, T, C, block_size);
        // napkin math: read dout, inp, dinp + write dinp
        long memory_ops = (4L * B * T * C) * 4;
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(out); free(mean); free(rstd); free(inp); free(weight); free(bias);
    free(dout); free(dinp); free(dweight); free(dbias);
    cudaCheck(cudaFree(d_dinp)); cudaCheck(cudaFree(d_dweight)); cudaCheck(cudaFree(d_dbias));
    cudaCheck(cudaFree(d_scratch)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_weight)); cudaCheck(cudaFree(d_mean)); cudaCheck(cudaFree(d_rstd));
    return 0;
}
