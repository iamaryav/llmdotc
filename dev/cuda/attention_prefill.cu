/*
Kernels for chunked prefill attention: Tn new queries attend to the KV cache + the chunk itself
(gpt.py CausalSelfAttention with kv_cache=True and seq_len > 1). GQA + causal sliding window.
qkv (B,Tn,(NH + 2*NKV)*HS) packed [q | k | v] for the new tokens, RoPE + QK-norm already applied
k_cache, v_cache (B,NKV,W,HS) ring buffers (see kv_cache_append.cu): position p in slot p % W
pos (B) absolute position of each sequence's first new token
query at position tq sees keys p with tq - W < p <= tq: p >= pos[b] comes from the chunk, p < pos[b] from the cache
out (B,Tn,NH*HS)
Run this before kv_cache_append for the same chunk: appending first would overwrite cache slots the
chunk's early queries still need. With pos = 0 this is plain causal prefill (gqa_attention_forward.cu).

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt attention_prefill.cu -o attention_prefill

version 1 is thread per (b,h,query), online softmax, keys read straight from global memory
OMP_NUM_THREADS=8 ./attention_prefill 1

version 2 is flash attention: 64 queries of one (b,h) per block, K/V tiles of 64 keys in smem
OMP_NUM_THREADS=8 ./attention_prefill 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <float.h>
#include <omp.h>
#include "common.h"

// key/value row for absolute position p: from the new chunk if p >= p0, else from the ring buffer
__host__ __device__ inline const float* kv_row(const float* qkv, const float* cache, int b, int p, int p0, int kvh, int off,
                                               int Tn, int NH, int NKV, int HS, int W) {
    if (p >= p0) { return qkv + ((size_t)b * Tn + (p - p0)) * (NH + 2 * NKV) * HS + off + kvh * HS; }
    return cache + (((size_t)b * NKV + kvh) * W + p % W) * HS;
}

// ----------------------------------------------------------------------------
// CPU code reference

void attention_prefill_cpu(float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                           int B, int Tn, int NH, int NKV, int HS, int W) {
    int G = NH / NKV;
    int row = (NH + 2 * NKV) * HS;
    float scale = 1.0f / sqrtf(HS);
    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < Tn; t++) {
            for (int h = 0; h < NH; h++) {
                int kvh = h / G;
                int p0 = pos[b];
                int tq = p0 + t; // absolute query position
                int lo = tq - W + 1 > 0 ? tq - W + 1 : 0;
                const float* q = qkv + ((size_t)b * Tn + t) * row + h * HS;
                // pass 1: max score
                float maxval = -FLT_MAX;
                for (int p = lo; p <= tq; p++) {
                    const float* k = kv_row(qkv, k_cache, b, p, p0, kvh, NH * HS, Tn, NH, NKV, HS, W);
                    float s = 0.0f;
                    for (int d = 0; d < HS; d++) { s += q[d] * k[d]; }
                    maxval = fmaxf(maxval, s * scale);
                }
                // pass 2: exp, sum, weighted values
                float* o = out + ((size_t)b * Tn + t) * NH * HS + h * HS;
                for (int d = 0; d < HS; d++) { o[d] = 0.0f; }
                float sum = 0.0f;
                for (int p = lo; p <= tq; p++) {
                    const float* k = kv_row(qkv, k_cache, b, p, p0, kvh, NH * HS, Tn, NH, NKV, HS, W);
                    const float* v = kv_row(qkv, v_cache, b, p, p0, kvh, (NH + NKV) * HS, Tn, NH, NKV, HS, W);
                    float s = 0.0f;
                    for (int d = 0; d < HS; d++) { s += q[d] * k[d]; }
                    float e = expf(s * scale - maxval);
                    sum += e;
                    for (int d = 0; d < HS; d++) { o[d] += e * v[d]; }
                }
                for (int d = 0; d < HS; d++) { o[d] /= sum; }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

#define HS_C 64   // head size, compile time so q/o arrays stay in registers
#define FA_BR 64  // queries per block (version 2)
#define FA_BC 64  // keys per smem tile (version 2)

// v1: thread per (b,h,query), q and o in registers, online softmax over the visible keys
__global__ void attention_prefill_kernel1(float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                                          int B, int Tn, int NH, int NKV, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (b,t,h), h fastest
    if (idx >= B * Tn * NH) return;
    int h = idx % NH;
    int t = (idx / NH) % Tn;
    int b = idx / (NH * Tn);
    int kvh = h / (NH / NKV);
    int p0 = pos[b];
    int tq = p0 + t;
    int lo = max(0, tq - W + 1);
    float scale = rsqrtf((float)HS_C);

    float q[HS_C];
    float o[HS_C];
    const float* q_src = qkv + ((size_t)b * Tn + t) * (NH + 2 * NKV) * HS_C + h * HS_C;
    for (int d = 0; d < HS_C; d++) {
        q[d] = q_src[d] * scale;
        o[d] = 0.0f;
    }
    float m = -FLT_MAX;
    float l = 0.0f;
    for (int p = lo; p <= tq; p++) {
        const float* k = kv_row(qkv, k_cache, b, p, p0, kvh, NH * HS_C, Tn, NH, NKV, HS_C, W);
        const float* v = kv_row(qkv, v_cache, b, p, p0, kvh, (NH + NKV) * HS_C, Tn, NH, NKV, HS_C, W);
        float s = 0.0f;
        for (int d = 0; d < HS_C; d++) { s += q[d] * k[d]; } // every thread its own key row: uncoalesced
        float m_new = fmaxf(m, s);
        float corr = expf(m - m_new);
        float e = expf(s - m_new);
        l = l * corr + e;
        for (int d = 0; d < HS_C; d++) { o[d] = o[d] * corr + e * v[d]; }
        m = m_new;
    }
    float* o_dst = out + ((size_t)b * Tn + t) * NH * HS_C + h * HS_C;
    for (int d = 0; d < HS_C; d++) { o_dst[d] = o[d] / l; }
}

// v2: block = FA_BR queries of one (b,h), thread per query. K/V tiles staged in smem once, read by all 64 queries.
// key tiles cover [first query - W + 1, last query], mixing cache rows and chunk rows.
__global__ void attention_prefill_kernel2(float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                                          int B, int Tn, int NH, int NKV, int W) {
    __shared__ float k_s[FA_BC][HS_C];
    __shared__ float v_s[FA_BC][HS_C];
    int b = blockIdx.y / NH;
    int h = blockIdx.y % NH;
    int kvh = h / (NH / NKV);
    int p0 = pos[b];
    int t = blockIdx.x * FA_BR + threadIdx.x; // this thread's query, chunk index
    int tq = p0 + t;                          // its absolute position
    float scale = rsqrtf((float)HS_C);

    float q[HS_C];
    float o[HS_C];
    const float* q_src = qkv + ((size_t)b * Tn + t) * (NH + 2 * NKV) * HS_C + h * HS_C;
    for (int d = 0; d < HS_C; d++) {
        q[d] = (t < Tn) ? q_src[d] * scale : 0.0f;
        o[d] = 0.0f;
    }
    float m = -FLT_MAX;
    float l = 0.0f;

    int q_first = p0 + blockIdx.x * FA_BR;
    int q_last = p0 + min(Tn, (blockIdx.x + 1) * FA_BR) - 1;
    int k_lo = max(0, q_first - W + 1);
    for (int k0 = k_lo; k0 <= q_last; k0 += FA_BC) {
        // cooperative load: one key row per iteration, threads over d (coalesced)
        for (int r = 0; r < FA_BC; r++) {
            int p = k0 + r;
            bool ok = p <= q_last;
            k_s[r][threadIdx.x] = ok ? kv_row(qkv, k_cache, b, p, p0, kvh, NH * HS_C, Tn, NH, NKV, HS_C, W)[threadIdx.x] : 0.0f;
            v_s[r][threadIdx.x] = ok ? kv_row(qkv, v_cache, b, p, p0, kvh, (NH + NKV) * HS_C, Tn, NH, NKV, HS_C, W)[threadIdx.x] : 0.0f;
        }
        __syncthreads();
        if (t < Tn) {
            for (int r = 0; r < FA_BC; r++) {
                int p = k0 + r;
                if (p > tq) break;          // causal: rest of the tile is in the future
                if (tq - p >= W) continue;  // left of this query's window
                float s = 0.0f;
                for (int d = 0; d < HS_C; d++) { s += q[d] * k_s[r][d]; } // smem broadcast
                float m_new = fmaxf(m, s);
                float corr = expf(m - m_new);
                float e = expf(s - m_new);
                l = l * corr + e;
                for (int d = 0; d < HS_C; d++) { o[d] = o[d] * corr + e * v_s[r][d]; }
                m = m_new;
            }
        }
        __syncthreads();
    }
    if (t < Tn) {
        float* o_dst = out + ((size_t)b * Tn + t) * NH * HS_C + h * HS_C;
        for (int d = 0; d < HS_C; d++) { o_dst[d] = o[d] / l; }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void attention_prefill(int kernel_num, float* out, const float* qkv, const float* k_cache, const float* v_cache, const int* pos,
                       int B, int Tn, int NH, int NKV, int HS, int W, int block_size) {
    assert(HS == HS_C);
    switch (kernel_num) {
        case 1:
            attention_prefill_kernel1<<<ceil_div(B * Tn * NH, block_size), block_size>>>(out, qkv, k_cache, v_cache, pos, B, Tn, NH, NKV, W);
            break;
        case 2:
            // block size fixed by the tile (thread per query, FA_BR == HS_C for the cooperative load)
            attention_prefill_kernel2<<<dim3(ceil_div(Tn, FA_BR), B * NH), FA_BR>>>(out, qkv, k_cache, v_cache, pos, B, Tn, NH, NKV, W);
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

    int B = 4;
    int Tn = 256;
    int NH = 12;
    int NKV = 2;
    int HS = 64;
    int W = 512;
    int row = (NH + 2 * NKV) * HS;
    int pos[] = {0, 300, 700, 1000}; // no cache, cache partly full, cache wrapped, cache wrapped
    size_t qkv_n = (size_t)B * Tn * row;
    size_t cache_n = (size_t)B * NKV * W * HS;
    size_t out_n = (size_t)B * Tn * NH * HS;

    float* qkv = make_random_float(qkv_n);
    float* k_cache = make_random_float(cache_n); // stands in for earlier tokens' keys
    float* v_cache = make_random_float(cache_n);
    float* out = (float*)malloc(out_n * sizeof(float));
    attention_prefill_cpu(out, qkv, k_cache, v_cache, pos, B, Tn, NH, NKV, HS, W);

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    float *d_qkv, *d_k_cache, *d_v_cache, *d_out;
    int* d_pos;
    cudaCheck(cudaMalloc(&d_qkv, qkv_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_k_cache, cache_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_v_cache, cache_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, out_n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_pos, B * sizeof(int)));
    cudaCheck(cudaMemcpy(d_qkv, qkv, qkv_n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_k_cache, k_cache, cache_n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_v_cache, v_cache, cache_n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_pos, pos, B * sizeof(int), cudaMemcpyHostToDevice));

    int block_sizes[] = {32, 64, 128, 256}; // version 2 ignores it

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemset(d_out, 0, out_n * sizeof(float)));
        attention_prefill(kernel_num, d_out, d_qkv, d_k_cache, d_v_cache, d_pos, B, Tn, NH, NKV, HS, W, block_size);
        validate_result(d_out, out, "out", out_n, 1e-4f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 20;
        float elapsed_time = benchmark_kernel(repeat_times, attention_prefill, kernel_num,
                                              d_out, d_qkv, d_k_cache, d_v_cache, d_pos, B, Tn, NH, NKV, HS, W, block_size);
        printf("block_size %4d | time %.4f ms\n", block_size, elapsed_time);
    }

    free(qkv); free(k_cache); free(v_cache); free(out);
    cudaCheck(cudaFree(d_qkv)); cudaCheck(cudaFree(d_k_cache)); cudaCheck(cudaFree(d_v_cache));
    cudaCheck(cudaFree(d_out)); cudaCheck(cudaFree(d_pos));
    return 0;
}
