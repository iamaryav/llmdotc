/*
Kernels for sampling the next token from the logits (gpt.py generate: softmax(logits / temp) -> multinomial).
logits (B,Vp), only the first V columns are real tokens (Vp is the padded vocab, like llm.c)
coins (B) uniform [0,1) from the host RNG, so a run is reproducible and matches the CPU reference
token (B): smallest i with coin < cdf(i), cdf = running sum of softmax(logits[:V] / temperature)
Same math as sample_softmax in llmc/gpt.cu, which does it on the CPU after copying the logits back.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt sampler.cu -o sampler

version 1 is thread per row: three serial passes over V (max, sum, cdf walk)
./sampler 1

version 2 is block per row: block reductions for max and sum, block-wide prefix scan to find the token
./sampler 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <float.h>
#include <limits.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

int sample_softmax_cpu(const float* logits, int V, float temperature, float coin) {
    float inv_t = 1.0f / temperature;
    float maxval = -FLT_MAX;
    for (int i = 0; i < V; i++) { maxval = fmaxf(maxval, logits[i] * inv_t); }
    double sum = 0.0;
    for (int i = 0; i < V; i++) { sum += expf(logits[i] * inv_t - maxval); }
    double cdf = 0.0;
    for (int i = 0; i < V; i++) {
        cdf += expf(logits[i] * inv_t - maxval) / sum;
        if (coin < cdf) { return i; }
    }
    return V - 1;
}

// summation order differs between CPU and GPU, so a coin sitting right on a cdf boundary can land on
// either neighbour: accept the GPU token if the coin falls inside its cdf interval (in double) within tol
int token_is_valid(const float* logits, int V, float temperature, float coin, int token, double tol) {
    if (token < 0 || token >= V) return 0;
    double maxval = -DBL_MAX;
    for (int i = 0; i < V; i++) { maxval = fmax(maxval, (double)logits[i] / temperature); }
    double sum = 0.0;
    double before = 0.0;
    for (int i = 0; i < V; i++) {
        double e = exp((double)logits[i] / temperature - maxval);
        if (i < token) { before += e; }
        sum += e;
    }
    double lo = before / sum;
    double hi = (before + exp((double)logits[token] / temperature - maxval)) / sum;
    return lo <= coin + tol && coin < hi + tol;
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per row, same three passes as the CPU
__global__ void sampler_kernel1(int* tokens, const float* logits, const float* coins, int B, int V, int Vp, float temperature) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* x = logits + (size_t)b * Vp;
    float inv_t = 1.0f / temperature;
    float maxval = -FLT_MAX;
    for (int i = 0; i < V; i++) { maxval = fmaxf(maxval, x[i] * inv_t); }
    float sum = 0.0f;
    for (int i = 0; i < V; i++) { sum += expf(x[i] * inv_t - maxval); }
    float target = coins[b] * sum; // coin < cdf / sum  <=>  coin * sum < cdf, no divide per element
    float cdf = 0.0f;
    int token = V - 1;
    for (int i = 0; i < V; i++) {
        cdf += expf(x[i] * inv_t - maxval);
        if (target < cdf) { token = i; break; }
    }
    tokens[b] = token;
}

// block-wide max or sum, result returned to every thread; red holds 32 floats
__device__ float block_reduce(float v, bool is_max, float* red) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        float o = __shfl_xor_sync(0xFFFFFFFF, v, offset);
        v = is_max ? fmaxf(v, o) : v + o;
    }
    if (lane == 0) { red[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        v = (lane < num_warps) ? red[lane] : (is_max ? -FLT_MAX : 0.0f);
        for (int offset = 16; offset > 0; offset /= 2) {
            float o = __shfl_xor_sync(0xFFFFFFFF, v, offset);
            v = is_max ? fmaxf(v, o) : v + o;
        }
        if (lane == 0) { red[0] = v; }
    }
    __syncthreads();
    v = red[0];
    __syncthreads(); // red is reused by the next call
    return v;
}

// inclusive prefix sum over the block; warp scans with shfl_up, then warp totals scanned by warp 0
__device__ float block_inclusive_scan(float v, float* warp_sums) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    for (int offset = 1; offset < 32; offset *= 2) {
        float o = __shfl_up_sync(0xFFFFFFFF, v, offset);
        if (lane >= offset) { v += o; }
    }
    if (lane == 31) { warp_sums[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        float w = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 1; offset < 32; offset *= 2) {
            float o = __shfl_up_sync(0xFFFFFFFF, w, offset);
            if (lane >= offset) { w += o; }
        }
        warp_sums[lane] = w; // inclusive scan of warp totals
    }
    __syncthreads();
    if (warp > 0) { v += warp_sums[warp - 1]; }
    __syncthreads(); // warp_sums reused by the next call
    return v;
}

// v2: block per row. max and sum: strided coalesced passes + block reductions.
// token: walk V in chunks of blockDim, scan each chunk; the thread whose [cdf_excl, cdf_incl) holds target wins
__global__ void sampler_kernel2(int* tokens, const float* logits, const float* coins, int B, int V, int Vp, float temperature) {
    __shared__ float red[32];
    __shared__ int found;
    int b = blockIdx.x;
    const float* x = logits + (size_t)b * Vp;
    float inv_t = 1.0f / temperature;

    float m = -FLT_MAX;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { m = fmaxf(m, x[i] * inv_t); }
    m = block_reduce(m, true, red);
    float s = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { s += expf(x[i] * inv_t - m); }
    s = block_reduce(s, false, red);
    float target = coins[b] * s;

    if (threadIdx.x == 0) { found = INT_MAX; }
    __syncthreads();
    float running = 0.0f; // cdf of all earlier chunks, same value in every thread
    for (int c0 = 0; c0 < V; c0 += blockDim.x) {
        int i = c0 + threadIdx.x;
        float e = (i < V) ? expf(x[i] * inv_t - m) : 0.0f;
        float incl = running + block_inclusive_scan(e, red);
        // smallest i with target < cdf(i); no excl test, so rounding can't leave a gap between threads
        if (i < V && target < incl) { atomicMin(&found, i); }
        // last thread's incl is the chunk total; broadcast it so every thread advances running identically
        if (threadIdx.x == blockDim.x - 1) { red[0] = incl; }
        __syncthreads();
        running = red[0];
        bool done = found != INT_MAX; // block-uniform
        __syncthreads();
        if (done) break;
    }
    if (threadIdx.x == 0) { tokens[b] = (found == INT_MAX) ? V - 1 : found; } // rounding left target >= total
}

// ----------------------------------------------------------------------------
// kernel launchers

void sampler(int kernel_num, int* tokens, const float* logits, const float* coins, int B, int V, int Vp, float temperature, int block_size) {
    switch (kernel_num) {
        case 1:
            sampler_kernel1<<<ceil_div(B, block_size), block_size>>>(tokens, logits, coins, B, V, Vp, temperature);
            break;
        case 2:
            assert(block_size % 32 == 0);
            sampler_kernel2<<<B, block_size>>>(tokens, logits, coins, B, V, Vp, temperature);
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

    int B = 64;
    int V = 50257;
    int Vp = 50304;
    float temperatures[] = {1.0f, 0.7f};

    float* logits = make_random_float((size_t)B * Vp);
    for (size_t i = 0; i < (size_t)B * Vp; i++) { logits[i] *= 8.0f; } // peaky distribution, like real logits
    float* coins = make_random_float01(B);
    for (int b = 0; b < B; b++) { coins[b] = fminf(coins[b], 0.999999f); } // [0,1)

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    float *d_logits, *d_coins;
    int* d_tokens;
    cudaCheck(cudaMalloc(&d_logits, (size_t)B * Vp * sizeof(float)));
    cudaCheck(cudaMalloc(&d_coins, B * sizeof(float)));
    cudaCheck(cudaMalloc(&d_tokens, B * sizeof(int)));
    cudaCheck(cudaMemcpy(d_logits, logits, (size_t)B * Vp * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_coins, coins, B * sizeof(float), cudaMemcpyHostToDevice));
    int* tokens = (int*)malloc(B * sizeof(int));

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int ti = 0; ti < sizeof(temperatures) / sizeof(float); ti++) {
        float temperature = temperatures[ti];
        for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
            int block_size = block_sizes[j];
            printf("Checking temperature %.1f, block size %d.\n", temperature, block_size);
            cudaCheck(cudaMemset(d_tokens, 0xFF, B * sizeof(int)));
            sampler(kernel_num, d_tokens, d_logits, d_coins, B, V, Vp, temperature, block_size);
            cudaCheck(cudaMemcpy(tokens, d_tokens, B * sizeof(int), cudaMemcpyDeviceToHost));
            int exact = 0;
            for (int b = 0; b < B; b++) {
                int ref = sample_softmax_cpu(logits + (size_t)b * Vp, V, temperature, coins[b]);
                exact += (ref == tokens[b]);
                if (!token_is_valid(logits + (size_t)b * Vp, V, temperature, coins[b], tokens[b], 1e-5)) {
                    printf("Mismatch of token at row %d: CPU %d vs GPU %d (coin %f)\n", b, ref, tokens[b], coins[b]);
                    exit(EXIT_FAILURE);
                }
            }
            printf("%d/%d tokens identical to CPU, all inside their cdf interval\n", exact, B);
        }
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;
        float elapsed_time = benchmark_kernel(repeat_times, sampler, kernel_num,
                                              d_tokens, d_logits, d_coins, B, V, Vp, 1.0f, block_size);
        // napkin math: max and sum read the row, the cdf walk reads it again (on average half of it)
        long memory_ops = 3L * B * V * 4;
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(logits); free(coins); free(tokens);
    cudaCheck(cudaFree(d_logits)); cudaCheck(cudaFree(d_coins)); cudaCheck(cudaFree(d_tokens));
    return 0;
}
