/*
Kernels for single-token decode attention against a sliding-window KV cache
(gpt.py CausalSelfAttention with kv_cache=True and seq_len == 1). GQA, one new query per sequence.
qkv (B,(NH + 2*NKV)*HS) packed [q | k | v] of the new token, RoPE + QK-norm already applied (only q is read)
k_cache, v_cache (B,NKV,W,HS) ring buffers, the new token already appended (kv_cache_append.cu runs first)
pos (B) absolute position of the new token; it sees cache positions p with pos - W < p <= pos (slot p % W)
out (B,NH*HS)
One query row per head means no reuse of K/V across queries: decode is bound by reading the cache.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt attention_decode.cu -o attention_decode

version 1 is thread per (b,h): only B*NH threads, each walks its keys serially
./attention_decode 1

version 2 is block per (b,h): warp per key for scores (coalesced over d), block softmax, threads over d for p @ v
./attention_decode 2

version 3 is split-K (flash-decoding): the keys of each (b,h) split over NUM_SPLITS blocks,
each writes an unnormalized (max, sum, acc) partial, a second kernel merges them
./attention_decode 3
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <float.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void attention_decode_cpu(float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                          int B, int NH, int NKV, int HS, int W) {
    int G = NH / NKV;
    float scale = 1.0f / sqrtf(HS);
    float* s = (float*)malloc(W * sizeof(float));
    for (int b = 0; b < B; b++) {
        int lo = pos[b] - W + 1 > 0 ? pos[b] - W + 1 : 0;
        int n = pos[b] - lo + 1;
        for (int h = 0; h < NH; h++) {
            int kvh = h / G;
            const float* q = qkv + (size_t)b * (NH + 2 * NKV) * HS + h * HS;
            const float* kc = k_cache + ((size_t)b * NKV + kvh) * W * HS;
            const float* vc = v_cache + ((size_t)b * NKV + kvh) * W * HS;
            float maxval = -FLT_MAX;
            for (int j = 0; j < n; j++) {
                const float* k = kc + ((lo + j) % W) * HS;
                float dot = 0.0f;
                for (int d = 0; d < HS; d++) { dot += q[d] * k[d]; }
                s[j] = dot * scale;
                maxval = fmaxf(maxval, s[j]);
            }
            float sum = 0.0f;
            for (int j = 0; j < n; j++) { s[j] = expf(s[j] - maxval); sum += s[j]; }
            float* o = out + (size_t)b * NH * HS + h * HS;
            for (int d = 0; d < HS; d++) {
                float acc = 0.0f;
                for (int j = 0; j < n; j++) { acc += s[j] * vc[((lo + j) % W) * HS + d]; }
                o[d] = acc / sum;
            }
        }
    }
    free(s);
}

// ----------------------------------------------------------------------------
// GPU kernels

#define HS_C 64        // head size, compile time: 2 floats per lane in the score dot
#define NUM_SPLITS 8   // key splits per (b,h) in version 3

// v1: thread per (b,h), q and o in registers, online softmax over the keys; launch bounds cap regs so 512-thread blocks fit
__global__ void __launch_bounds__(512) attention_decode_kernel1(float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                                         int B, int NH, int NKV, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (b,h)
    if (idx >= B * NH) return;
    int b = idx / NH;
    int h = idx % NH;
    int kvh = h / (NH / NKV);
    int lo = max(0, pos[b] - W + 1);
    const float* kc = k_cache + ((size_t)b * NKV + kvh) * W * HS_C;
    const float* vc = v_cache + ((size_t)b * NKV + kvh) * W * HS_C;
    float scale = rsqrtf((float)HS_C);
    float q[HS_C];
    float o[HS_C];
    const float* q_src = qkv + (size_t)b * (NH + 2 * NKV) * HS_C + h * HS_C;
    for (int d = 0; d < HS_C; d++) { q[d] = q_src[d] * scale; o[d] = 0.0f; }
    float m = -FLT_MAX;
    float l = 0.0f;
    for (int p = lo; p <= pos[b]; p++) {
        const float* k = kc + (p % W) * HS_C;
        const float* v = vc + (p % W) * HS_C;
        float s = 0.0f;
        for (int d = 0; d < HS_C; d++) { s += q[d] * k[d]; }
        float m_new = fmaxf(m, s);
        float corr = expf(m - m_new);
        float e = expf(s - m_new);
        l = l * corr + e;
        for (int d = 0; d < HS_C; d++) { o[d] = o[d] * corr + e * v[d]; }
        m = m_new;
    }
    float* o_dst = out + (size_t)b * NH * HS_C + h * HS_C;
    for (int d = 0; d < HS_C; d++) { o_dst[d] = o[d] / l; }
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

// one block attends a query to cache positions [p_lo, p_hi]; returns block max m and sum l to every thread,
// and the unnormalized sum_j exp(s_j - m) * v_j[d] to threads d < HS_C
// smem: scores (p_hi - p_lo + 1) | parts (blockDim/HS_C, HS_C) | red 32
__device__ float decode_chunk(const float* q_src, const float* kc, const float* vc, int p_lo, int p_hi, int W,
                              float* smem, int max_keys, float* m_out, float* l_out) {
    float* s = smem;
    float* parts = smem + max_keys;
    int num_parts = blockDim.x / HS_C;
    float* red = parts + num_parts * HS_C;
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    int n = p_hi - p_lo + 1; // can be <= 0 for an empty split
    float scale = rsqrtf((float)HS_C);

    // scores: warp per key, each lane 2 of the 64 dims, coalesced 128-byte reads of the key row
    float q0 = q_src[lane] * scale;
    float q1 = q_src[lane + 32] * scale;
    for (int j = warp; j < n; j += num_warps) {
        const float* k = kc + ((p_lo + j) % W) * HS_C;
        float dot = q0 * k[lane] + q1 * k[lane + 32];
        for (int offset = 16; offset > 0; offset /= 2) { dot += __shfl_xor_sync(0xFFFFFFFF, dot, offset); }
        if (lane == 0) { s[j] = dot; }
    }
    __syncthreads();

    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { m = fmaxf(m, s[j]); }
    m = block_reduce(m, true, red);
    float l = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float e = expf(s[j] - m);
        s[j] = e;
        l += e;
    }
    l = block_reduce(l, false, red); // also orders the s[j] writes before the reads below

    // p @ v: thread (part, d) sums keys part, part + num_parts, ...; adjacent threads read adjacent d
    int d = threadIdx.x % HS_C;
    int part = threadIdx.x / HS_C;
    float acc = 0.0f;
    for (int j = part; j < n; j += num_parts) { acc += s[j] * vc[((p_lo + j) % W) * HS_C + d]; }
    parts[part * HS_C + d] = acc;
    __syncthreads();
    acc = 0.0f;
    if (threadIdx.x < HS_C) {
        for (int i = 0; i < num_parts; i++) { acc += parts[i * HS_C + d]; }
    }
    *m_out = m;
    *l_out = l;
    return acc;
}

// v2: block per (b,h), whole window in one block
__global__ void attention_decode_kernel2(float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                                         int B, int NH, int NKV, int W) {
    extern __shared__ float smem[];
    int b = blockIdx.x / NH;
    int h = blockIdx.x % NH;
    int kvh = h / (NH / NKV);
    const float* q_src = qkv + (size_t)b * (NH + 2 * NKV) * HS_C + h * HS_C;
    const float* kc = k_cache + ((size_t)b * NKV + kvh) * W * HS_C;
    const float* vc = v_cache + ((size_t)b * NKV + kvh) * W * HS_C;
    float m, l;
    float acc = decode_chunk(q_src, kc, vc, max(0, pos[b] - W + 1), pos[b], W, smem, W, &m, &l);
    if (threadIdx.x < HS_C) { out[(size_t)b * NH * HS_C + h * HS_C + threadIdx.x] = acc / l; }
}

// v3 part 1: block per (split, b*h), contiguous slice of the window; partial (B*NH, NUM_SPLITS, HS_C + 2) = [acc | m | l]
__global__ void attention_decode_split_kernel(float* partial, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                                              int B, int NH, int NKV, int W) {
    extern __shared__ float smem[];
    int split = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / NH;
    int h = bh % NH;
    int kvh = h / (NH / NKV);
    int lo = max(0, pos[b] - W + 1);
    int n = pos[b] - lo + 1;
    int per_split = ceil_div(W, NUM_SPLITS); // fixed slice size, so smem does not depend on pos
    int p_lo = lo + split * per_split;
    int p_hi = min(lo + n - 1, p_lo + per_split - 1);
    const float* q_src = qkv + (size_t)b * (NH + 2 * NKV) * HS_C + h * HS_C;
    const float* kc = k_cache + ((size_t)b * NKV + kvh) * W * HS_C;
    const float* vc = v_cache + ((size_t)b * NKV + kvh) * W * HS_C;
    float m, l;
    float acc = decode_chunk(q_src, kc, vc, p_lo, p_hi, W, smem, per_split, &m, &l);
    float* dst = partial + ((size_t)bh * NUM_SPLITS + split) * (HS_C + 2);
    if (threadIdx.x < HS_C) { dst[threadIdx.x] = acc; }
    if (threadIdx.x == 0) { dst[HS_C] = m; dst[HS_C + 1] = l; } // empty split: m = -FLT_MAX, l = 0
}

// v3 part 2: block per (b,h), thread per d: rescale each split to the global max and normalize
__global__ void attention_decode_combine_kernel(float* out, const float* partial, int B, int NH) {
    int bh = blockIdx.x;
    int d = threadIdx.x;
    const float* src = partial + (size_t)bh * NUM_SPLITS * (HS_C + 2);
    float M = -FLT_MAX;
    for (int i = 0; i < NUM_SPLITS; i++) { M = fmaxf(M, src[i * (HS_C + 2) + HS_C]); }
    float L = 0.0f;
    float acc = 0.0f;
    for (int i = 0; i < NUM_SPLITS; i++) {
        const float* p = src + i * (HS_C + 2);
        float w = expf(p[HS_C] - M); // 0 for empty splits
        L += p[HS_C + 1] * w;
        acc += p[d] * w;
    }
    out[(size_t)bh * HS_C + d] = acc / L;
}

// ----------------------------------------------------------------------------
// kernel launchers

void attention_decode(int kernel_num, float* out, float* partial, const float* qkv, const float* k_cache, const float* v_cache,
                      const int* pos, int B, int NH, int NKV, int HS, int W, int block_size) {
    assert(HS == HS_C);
    switch (kernel_num) {
        case 1:
            attention_decode_kernel1<<<ceil_div(B * NH, block_size), block_size>>>(out, qkv, k_cache, v_cache, pos, B, NH, NKV, W);
            break;
        case 2: {
            assert(block_size % HS_C == 0);
            size_t smem = (W + block_size + 32) * sizeof(float); // scores | parts (block_size floats) | red
            attention_decode_kernel2<<<B * NH, block_size, smem>>>(out, qkv, k_cache, v_cache, pos, B, NH, NKV, W);
            break;
        }
        case 3: {
            assert(block_size % HS_C == 0);
            size_t smem = (ceil_div(W, NUM_SPLITS) + block_size + 32) * sizeof(float);
            attention_decode_split_kernel<<<dim3(NUM_SPLITS, B * NH), block_size, smem>>>(partial, qkv, k_cache, v_cache, pos, B, NH, NKV, W);
            cudaCheck(cudaGetLastError());
            attention_decode_combine_kernel<<<B * NH, HS_C>>>(out, partial, B, NH);
            break;
        }
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    int B = 4;
    int NH = 12;
    int NKV = 2;
    int HS = 64;
    int W = 512;
    int row = (NH + 2 * NKV) * HS;
    int pos[] = {5, 300, 511, 1000}; // short sequence, partly full, exactly full, wrapped
    size_t qkv_n = (size_t)B * row;
    size_t cache_n = (size_t)B * NKV * W * HS;
    size_t out_n = (size_t)B * NH * HS;

    float* qkv = make_random_float(qkv_n);
    float* k_cache = make_random_float(cache_n);
    float* v_cache = make_random_float(cache_n);
    float* out = (float*)malloc(out_n * sizeof(float));
    attention_decode_cpu(out, qkv, k_cache, v_cache, pos, B, NH, NKV, HS, W);

    int kernel_num = 3;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    float *d_qkv, *d_k_cache, *d_v_cache, *d_out, *d_partial;
    int* d_pos;
    cudaCheck(cudaMalloc(&d_qkv, qkv_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_k_cache, cache_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_v_cache, cache_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, out_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_partial, (size_t)B * NH * NUM_SPLITS * (HS + 2) * sizeof(float)));
    cudaCheck(cudaMalloc(&d_pos, B * sizeof(int)));
    cudaCheck(cudaMemcpy(d_qkv, qkv, qkv_n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_k_cache, k_cache, cache_n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_v_cache, v_cache, cache_n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_pos, pos, B * sizeof(int), cudaMemcpyHostToDevice));

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemset(d_out, 0, out_n * sizeof(float)));
        attention_decode(kernel_num, d_out, d_partial, d_qkv, d_k_cache, d_v_cache, d_pos, B, NH, NKV, HS, W, block_size);
        validate_result(d_out, out, "out", out_n, 1e-4f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    // bytes: every query head reads its visible K and V rows
    long keys = 0;
    for (int b = 0; b < B; b++) { keys += (pos[b] + 1 < W ? pos[b] + 1 : W); }
    long memory_ops = keys * NH * HS * 2 * 4;
    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;
        float elapsed_time = benchmark_kernel(repeat_times, attention_decode, kernel_num,
                                              d_out, d_partial, d_qkv, d_k_cache, d_v_cache, d_pos, B, NH, NKV, HS, W, block_size);
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(qkv); free(k_cache); free(v_cache); free(out);
    cudaCheck(cudaFree(d_qkv)); cudaCheck(cudaFree(d_k_cache)); cudaCheck(cudaFree(d_v_cache));
    cudaCheck(cudaFree(d_out)); cudaCheck(cudaFree(d_partial)); cudaCheck(cudaFree(d_pos));
    return 0;
}
