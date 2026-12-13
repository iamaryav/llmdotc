/*
Kernels for causal multi-head attention forward pass.
inp qkv (B,T,3C) packed [q | k | v], NH heads, HS = C/NH
preatt, att (B,NH,T,T): scores before / after softmax (kept for backward)
out (B,T,C): heads concatenated

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt attention_forward.cu -o attention_forward

version 1 is naive: three kernels (scores, softmax, weighted sum of values), thread per output
OMP_NUM_THREADS=8 ./attention_forward 1

version 2 is a simple flash attention: one kernel, online softmax, (T,T) matrix never stored
OMP_NUM_THREADS=8 ./attention_forward 2

version 3 permutes to (B,NH,T,HS), cuBLAS for q@k^T and att@v, warp-per-row causal softmax
OMP_NUM_THREADS=8 ./attention_forward 3

version 4 is version 3 with a triangular q@k^T kernel (skips masked tiles) and scale folded into exp2 in softmax
OMP_NUM_THREADS=8 ./attention_forward 4

version 5 is FlashAttention-1 (Dao et al. 2022, Algorithm 1): block per (b,h), outer loop over K/V tiles,
inner loop over Q tiles; O, m, l live in global memory and are re-read, rescaled and re-written for every tile pair.
Compare with version 2 (FlashAttention-2 loop order): Q tile outer, O in registers, normalized once at the end,
and parallel over query tiles as well as (b,h).
OMP_NUM_THREADS=8 ./attention_forward 5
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

void attention_forward_cpu(float* out, float* preatt, float* att, const float* inp, int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0f / sqrtf(hs);
    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const float* q = inp + b * T * C3 + t * C3 + h * hs;
                float* preatt_bth = preatt + b * NH * T * T + h * T * T + t * T;
                float* att_bth = att + b * NH * T * T + h * T * T + t * T;

                // scores against keys 0..t, track max
                float maxval = -FLT_MAX;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* k = inp + b * T * C3 + t2 * C3 + h * hs + C;
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) { val += q[i] * k[i]; }
                    val *= scale;
                    maxval = fmaxf(maxval, val);
                    preatt_bth[t2] = val;
                }
                for (int t2 = t + 1; t2 < T; t2++) { preatt_bth[t2] = -INFINITY; }

                // softmax over 0..t, zeros after
                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float e = expf(preatt_bth[t2] - maxval);
                    expsum += e;
                    att_bth[t2] = e;
                }
                float inv = expsum == 0.0f ? 0.0f : 1.0f / expsum;
                for (int t2 = 0; t2 < T; t2++) {
                    att_bth[t2] = (t2 <= t) ? att_bth[t2] * inv : 0.0f;
                }

                // weighted sum of values
                float* out_bth = out + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++) { out_bth[i] = 0.0f; }
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* v = inp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
                    float a = att_bth[t2];
                    for (int i = 0; i < hs; i++) { out_bth[i] += a * v[i]; }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// v1 step 1: thread per score, flat index over (b,h,t,t2)
__global__ void attention_query_key_kernel1(float* preatt, const float* inp, int B, int T, int C, int NH) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * NH * T * T;
    if (idx >= total) return;
    int t2 = idx % T;
    int t = (idx / T) % T;
    int h = (idx / ((size_t)T * T)) % NH;
    int b = idx / ((size_t)NH * T * T);
    if (t2 > t) {
        preatt[idx] = -INFINITY; // causal mask
        return;
    }
    int C3 = C * 3;
    int hs = C / NH;
    const float* q = inp + b * T * C3 + t * C3 + h * hs;
    const float* k = inp + b * T * C3 + t2 * C3 + h * hs + C;
    float val = 0.0f;
    for (int i = 0; i < hs; i++) { val += q[i] * k[i]; }
    preatt[idx] = val * rsqrtf((float)hs);
}

// v1 step 2: thread per row (b,h,t), plain 3-pass softmax over 0..t
__global__ void attention_softmax_kernel1(float* att, const float* preatt, int B, int T, int NH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // row in (B,NH,T)
    if (idx >= B * NH * T) return;
    int t = idx % T;
    const float* p = preatt + (size_t)idx * T;
    float* a = att + (size_t)idx * T;
    float maxval = -FLT_MAX;
    for (int t2 = 0; t2 <= t; t2++) { maxval = fmaxf(maxval, p[t2]); }
    float expsum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        float e = expf(p[t2] - maxval);
        expsum += e;
        a[t2] = e;
    }
    float inv = 1.0f / expsum;
    for (int t2 = 0; t2 < T; t2++) {
        a[t2] = (t2 <= t) ? a[t2] * inv : 0.0f;
    }
}

// v1 step 3: thread per (b,t,h), out = att row @ v
__global__ void attention_value_kernel1(float* out, const float* att, const float* inp, int B, int T, int C, int NH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (B,T,NH)
    if (idx >= B * T * NH) return;
    int h = idx % NH;
    int t = (idx / NH) % T;
    int b = idx / (NH * T);
    int C3 = C * 3;
    int hs = C / NH;
    float* out_bth = out + b * T * C + t * C + h * hs;
    const float* att_bth = att + (size_t)b * NH * T * T + (size_t)h * T * T + (size_t)t * T;
    for (int i = 0; i < hs; i++) { out_bth[i] = 0.0f; }
    for (int t2 = 0; t2 <= t; t2++) {
        const float* v = inp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
        float a = att_bth[t2];
        for (int i = 0; i < hs; i++) { out_bth[i] += a * v[i]; }
    }
}

// v2: simple flash attention. block = 64 queries of one (b,h), thread per query.
// K/V tiles of 64 keys go through smem; q and the output accumulator live in registers.
#define FA_BR 64  // queries per block
#define FA_BC 64  // keys per smem tile
#define FA_HS 64  // head size, compile-time so q/o arrays stay in registers
__global__ void attention_forward_kernel2(float* out, const float* inp, int B, int T, int C, int NH) {
    __shared__ float k_s[FA_BC][FA_HS];
    __shared__ float v_s[FA_BC][FA_HS];
    int bh = blockIdx.y;
    int b = bh / NH;
    int h = bh % NH;
    int q_start = blockIdx.x * FA_BR;
    int t = q_start + threadIdx.x; // this thread's query
    int C3 = C * 3;
    const float* base = inp + b * T * C3 + h * FA_HS;
    float scale = rsqrtf((float)FA_HS);

    float q[FA_HS];
    float o[FA_HS];
    for (int d = 0; d < FA_HS; d++) {
        q[d] = (t < T) ? base[t * C3 + d] * scale : 0.0f; // pre-scale q once
        o[d] = 0.0f;
    }
    float m = -FLT_MAX; // running max
    float l = 0.0f;     // running sum of exp(score - m)

    // only key tiles up to the block's last query are needed (causal)
    int kv_end = min(T, q_start + FA_BR);
    for (int k_start = 0; k_start < kv_end; k_start += FA_BC) {
        // cooperative load: 64 threads x 64 iterations, each iteration one key row, coalesced over d
        for (int r = 0; r < FA_BC; r++) {
            int t2 = k_start + r;
            k_s[r][threadIdx.x] = (t2 < T) ? base[t2 * C3 + C + threadIdx.x] : 0.0f;
            v_s[r][threadIdx.x] = (t2 < T) ? base[t2 * C3 + 2 * C + threadIdx.x] : 0.0f;
        }
        __syncthreads();
        if (t < T) {
            int j_end = min(FA_BC, t - k_start + 1); // keys <= t in this tile
            for (int j = 0; j < j_end; j++) {
                float s = 0.0f;
                for (int d = 0; d < FA_HS; d++) { s += q[d] * k_s[j][d]; } // smem broadcast
                // online softmax: rescale old state if the max grows
                float m_new = fmaxf(m, s);
                float corr = expf(m - m_new);
                float p = expf(s - m_new);
                l = l * corr + p;
                for (int d = 0; d < FA_HS; d++) { o[d] = o[d] * corr + p * v_s[j][d]; }
                m = m_new;
            }
        }
        __syncthreads();
    }
    if (t < T) {
        float* out_bt = out + b * T * C + t * C + h * FA_HS;
        float inv_l = 1.0f / l;
        for (int d = 0; d < FA_HS; d++) { out_bt[d] = o[d] * inv_l; }
    }
}

// (B,T,3,NH,HS) -> q,k,v each (B,NH,T,HS)
__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int T, int NH, int hs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * hs) return;
    int b = idx / (NH * T * hs);
    int rest = idx % (NH * T * hs);
    int h = rest / (T * hs);
    rest = rest % (T * hs);
    int t = rest / hs;
    int d = rest % hs;
    int src = b * T * 3 * NH * hs + t * 3 * NH * hs + h * hs + d;
    q[idx] = inp[src];
    k[idx] = inp[src + NH * hs];
    v[idx] = inp[src + 2 * NH * hs];
}

// (B,NH,T,HS) -> (B,T,NH,HS) = out (B,T,C)
__global__ void unpermute_kernel(float* out, const float* inp, int B, int T, int NH, int hs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * hs) return;
    int b = idx / (NH * T * hs);
    int rest = idx % (NH * T * hs);
    int h = rest / (T * hs);
    rest = rest % (T * hs);
    int t = rest / hs;
    int d = rest % hs;
    out[b * T * NH * hs + t * NH * hs + h * hs + d] = inp[idx];
}

// v3 softmax: warp per row, online max/sum over keys 0..t; preatt already scaled
__global__ void softmax_forward_kernel_causal(float* att, const float* preatt, int N, int T, float inv_temperature) {
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * (blockDim.x / 32) + warp_id; // row in (B,NH,T)
    if (row >= N) return;
    int t = row % T;
    const float* x = preatt + (size_t)row * T;
    float* y = att + (size_t)row * T;

    float maxval = -FLT_MAX;
    float sumval = 0.0f;
    for (int i = lane; i <= t; i += 32) {
        float v = x[i] * inv_temperature;
        float m_new = fmaxf(maxval, v);
        sumval = sumval * expf(maxval - m_new) + expf(v - m_new);
        maxval = m_new;
    }
    // merge (max, sum) across lanes
    for (int offset = 16; offset > 0; offset /= 2) {
        float m_o = __shfl_xor_sync(0xFFFFFFFF, maxval, offset);
        float s_o = __shfl_xor_sync(0xFFFFFFFF, sumval, offset);
        float m_new = fmaxf(maxval, m_o);
        sumval = sumval * expf(maxval - m_new) + s_o * expf(m_o - m_new);
        maxval = m_new;
    }
    float inv_sum = 1.0f / sumval;
    for (int i = lane; i < T; i += 32) {
        y[i] = (i <= t) ? expf(x[i] * inv_temperature - maxval) * inv_sum : 0.0f;
    }
}

// v4 softmax: same as above but scores are unscaled; scale*log2(e) folded so one exp2f per element
__global__ void softmax_forward_kernel_causal_exp2(float* att, const float* preatt, int N, int T, float scale) {
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * (blockDim.x / 32) + warp_id;
    if (row >= N) return;
    int t = row % T;
    const float* x = preatt + (size_t)row * T;
    float* y = att + (size_t)row * T;
    const float k = scale * 1.4426950408889634f; // exp(s*x) = exp2(s*log2e*x)

    float maxval = -FLT_MAX;
    float sumval = 0.0f;
    for (int i = lane; i <= t; i += 32) {
        float v = x[i] * k;
        float m_new = fmaxf(maxval, v);
        sumval = sumval * exp2f(maxval - m_new) + exp2f(v - m_new);
        maxval = m_new;
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        float m_o = __shfl_xor_sync(0xFFFFFFFF, maxval, offset);
        float s_o = __shfl_xor_sync(0xFFFFFFFF, sumval, offset);
        float m_new = fmaxf(maxval, m_o);
        sumval = sumval * exp2f(maxval - m_new) + s_o * exp2f(m_o - m_new);
        maxval = m_new;
    }
    float inv_sum = 1.0f / sumval;
    for (int i = lane; i < T; i += 32) {
        y[i] = (i <= t) ? exp2f(x[i] * k - maxval) * inv_sum : 0.0f;
    }
}

// v4 scores: register-blocked q@k^T on permuted q,k (B,NH,T,HS), 64x64 tiles, upper tiles skipped, unscaled
#define TB 64
#define TD 16
#define TT 4
__global__ void trimat_kernel(float* preatt, const float* q, const float* k, int T, int hs) {
    __shared__ float q_s[TD][TB];
    __shared__ float k_s[TD][TB];
    int bh = blockIdx.z;
    int t1_0 = blockIdx.y * TB;
    int t2_0 = blockIdx.x * TB;
    if (t2_0 > t1_0 + TB - 1) return; // fully masked tile
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const float* qb = q + (size_t)bh * T * hs;
    const float* kb = k + (size_t)bh * T * hs;
    float acc[TT][TT] = {0.0f};
    float rq[TT];
    float rk[TT];
    for (int d0 = 0; d0 < hs; d0 += TD) {
        for (int i = 0; i < (TB * TD) / 256; i++) {
            int idx = tid + i * 256;
            int r = idx / TD;
            int c = idx % TD;
            q_s[c][r] = qb[(t1_0 + r) * hs + d0 + c];
            k_s[c][r] = kb[(t2_0 + r) * hs + d0 + c];
        }
        __syncthreads();
        for (int d = 0; d < TD; d++) {
            for (int i = 0; i < TT; i++) { rq[i] = q_s[d][threadIdx.y * TT + i]; }
            for (int j = 0; j < TT; j++) { rk[j] = k_s[d][threadIdx.x * TT + j]; }
            for (int i = 0; i < TT; i++) {
                for (int j = 0; j < TT; j++) { acc[i][j] += rq[i] * rk[j]; }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < TT; i++) {
        int t1 = t1_0 + threadIdx.y * TT + i;
        for (int j = 0; j < TT; j++) {
            int t2 = t2_0 + threadIdx.x * TT + j;
            // upper entries are never read by the causal softmax, so leave them
            if (t2 <= t1) { preatt[(size_t)bh * T * T + t1 * T + t2] = acc[i][j]; }
        }
    }
}

// v5: FlashAttention-1 (Algorithm 1 of the paper). block per (b,h), thread per query row of the current Q tile.
// outer loop: K/V tile j staged in smem once; inner loop: every Q tile i that can see it (causal).
// per (i, j): load q, O, m, l from global, tile max m~, P = exp(S - m~), l~ = rowsum(P),
// m_new = max(m, m~), l_new = e^(m - m_new) l + e^(m~ - m_new) l~,
// O = (e^(m - m_new) l O + e^(m~ - m_new) P V) / l_new, write O, m_new, l_new back.
#define FA1_BR 64  // queries per Q tile (one thread each)
#define FA1_BC 32  // keys per K/V tile
__global__ void attention_forward_kernel5(float* out, float* m_buf, float* l_buf, const float* inp, int B, int T, int C, int NH) {
    __shared__ float k_s[FA1_BC][FA_HS];
    __shared__ float v_s[FA1_BC][FA_HS];
    __shared__ float p_s[FA1_BR][FA1_BC + 1]; // P of this tile pair, row per thread, +1 pad avoids bank conflicts
    int bh = blockIdx.x;
    int b = bh / NH;
    int h = bh % NH;
    int C3 = C * 3;
    const float* base = inp + (size_t)b * T * C3 + h * FA_HS;
    float* m_bh = m_buf + (size_t)bh * T;
    float* l_bh = l_buf + (size_t)bh * T;
    float scale = rsqrtf((float)FA_HS);

    // O = 0, m = -inf, l = 0 in global memory (Algorithm 1, line 2)
    for (int t = threadIdx.x; t < T; t += blockDim.x) {
        float* o = out + ((size_t)b * T + t) * C + h * FA_HS;
        for (int d = 0; d < FA_HS; d++) { o[d] = 0.0f; }
        m_bh[t] = -FLT_MAX;
        l_bh[t] = 0.0f;
    }
    __syncthreads();

    for (int k0 = 0; k0 < T; k0 += FA1_BC) {
        // load K_j, V_j once per outer step: one key row per iteration, threads over d (coalesced)
        for (int r = 0; r < FA1_BC; r++) {
            int t2 = k0 + r;
            k_s[r][threadIdx.x] = (t2 < T) ? base[(size_t)t2 * C3 + C + threadIdx.x] : 0.0f;
            v_s[r][threadIdx.x] = (t2 < T) ? base[(size_t)t2 * C3 + 2 * C + threadIdx.x] : 0.0f;
        }
        __syncthreads();
        // causal: Q tiles that end before k0 see none of these keys
        for (int q0 = (k0 / FA1_BR) * FA1_BR; q0 < T; q0 += FA1_BR) {
            int t = q0 + threadIdx.x;
            int j_end = min(FA1_BC, t - k0 + 1); // keys <= t in this tile
            if (t >= T || j_end <= 0) continue;
            // Q_i re-read from global for every K/V tile (FA1 traffic: O, m, l too)
            float q[FA_HS];
            for (int d = 0; d < FA_HS; d++) { q[d] = base[(size_t)t * C3 + d] * scale; }
            float m_tile = -FLT_MAX;
            for (int j = 0; j < j_end; j++) {
                float s = 0.0f;
                for (int d = 0; d < FA_HS; d++) { s += q[d] * k_s[j][d]; }
                p_s[threadIdx.x][j] = s;
                m_tile = fmaxf(m_tile, s);
            }
            float l_tile = 0.0f;
            for (int j = 0; j < j_end; j++) {
                float e = expf(p_s[threadIdx.x][j] - m_tile);
                p_s[threadIdx.x][j] = e;
                l_tile += e;
            }
            float m_old = m_bh[t];
            float m_new = fmaxf(m_old, m_tile);
            float w_old = expf(m_old - m_new) * l_bh[t]; // weight of the old (normalized) O
            float w_tile = expf(m_tile - m_new);
            float l_new = w_old + w_tile * l_tile;
            float* o = out + ((size_t)b * T + t) * C + h * FA_HS;
            for (int d = 0; d < FA_HS; d++) {
                float pv = 0.0f;
                for (int j = 0; j < j_end; j++) { pv += p_s[threadIdx.x][j] * v_s[j][d]; }
                o[d] = (w_old * o[d] + w_tile * pv) / l_new; // O normalized and written back every step
            }
            m_bh[t] = m_new;
            l_bh[t] = l_new;
        }
        __syncthreads(); // K/V tile fully consumed before the next load
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void attention_forward1(float* out, float* preatt, float* att, float* qkvr, float* vaccum, const float* inp,
                        int B, int T, int C, int NH, int block_size) {
    size_t total = (size_t)B * NH * T * T;
    attention_query_key_kernel1<<<ceil_div(total, (size_t)block_size), block_size>>>(preatt, inp, B, T, C, NH);
    cudaCheck(cudaGetLastError());
    attention_softmax_kernel1<<<ceil_div(B * NH * T, block_size), block_size>>>(att, preatt, B, T, NH);
    cudaCheck(cudaGetLastError());
    attention_value_kernel1<<<ceil_div(B * T * NH, block_size), block_size>>>(out, att, inp, B, T, C, NH);
    cudaCheck(cudaGetLastError());
}

void attention_forward2(float* out, float* preatt, float* att, float* qkvr, float* vaccum, const float* inp,
                        int B, int T, int C, int NH, int block_size) {
    // block_size unused: block is FA_BR threads; does not produce preatt/att
    assert(C / NH == FA_HS);
    dim3 grid(ceil_div(T, FA_BR), B * NH);
    attention_forward_kernel2<<<grid, FA_BR>>>(out, inp, B, T, C, NH);
    cudaCheck(cudaGetLastError());
}

void attention_forward3(float* out, float* preatt, float* att, float* qkvr, float* vaccum, const float* inp,
                        int B, int T, int C, int NH, int block_size) {
    int hs = C / NH;
    size_t n = (size_t)B * NH * T * hs;
    float* q = qkvr;
    float* k = qkvr + n;
    float* v = qkvr + 2 * n;
    permute_kernel<<<ceil_div((int)n, block_size), block_size>>>(q, k, v, inp, B, T, NH, hs);
    cudaCheck(cudaGetLastError());

    // preatt = q @ k^T * scale per (b,h); col-major trick: P^T = K Q^T
    const float alpha = 1.0f / sqrtf(hs);
    const float zero = 0.0f;
    const float one = 1.0f;
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hs,
                                          &alpha, k, hs, T * hs, q, hs, T * hs,
                                          &zero, preatt, T, T * T, B * NH));

    softmax_forward_kernel_causal<<<ceil_div(B * NH * T * 32, block_size), block_size>>>(att, preatt, B * NH * T, T, 1.0f);
    cudaCheck(cudaGetLastError());

    // vaccum (T,hs) = att (T,T) @ v (T,hs); col-major: vaccum^T = v^T att^T, both OP_N
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, hs, T, T,
                                          &one, v, hs, T * hs, att, T, T * T,
                                          &zero, vaccum, hs, T * hs, B * NH));

    unpermute_kernel<<<ceil_div((int)n, block_size), block_size>>>(out, vaccum, B, T, NH, hs);
    cudaCheck(cudaGetLastError());
}

void attention_forward4(float* out, float* preatt, float* att, float* qkvr, float* vaccum, const float* inp,
                        int B, int T, int C, int NH, int block_size) {
    int hs = C / NH;
    assert(T % TB == 0 && hs % TD == 0);
    size_t n = (size_t)B * NH * T * hs;
    float* q = qkvr;
    float* k = qkvr + n;
    float* v = qkvr + 2 * n;
    permute_kernel<<<ceil_div((int)n, block_size), block_size>>>(q, k, v, inp, B, T, NH, hs);
    cudaCheck(cudaGetLastError());

    // unscaled scores, lower triangle only
    trimat_kernel<<<dim3(T / TB, T / TB, B * NH), dim3(TB / TT, TB / TT)>>>(preatt, q, k, T, hs);
    cudaCheck(cudaGetLastError());

    // scale applied inside softmax
    softmax_forward_kernel_causal_exp2<<<ceil_div(B * NH * T * 32, block_size), block_size>>>(att, preatt, B * NH * T, T, 1.0f / sqrtf(hs));
    cudaCheck(cudaGetLastError());

    const float one = 1.0f;
    const float zero = 0.0f;
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, hs, T, T,
                                          &one, v, hs, T * hs, att, T, T * T,
                                          &zero, vaccum, hs, T * hs, B * NH));

    unpermute_kernel<<<ceil_div((int)n, block_size), block_size>>>(out, vaccum, B, T, NH, hs);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void attention_forward5(float* out, float* preatt, float* att, float* qkvr, float* vaccum, const float* inp,
                        int B, int T, int C, int NH, int block_size) {
    // block_size unused: block is FA1_BR threads; preatt reused as m, l scratch (B,NH,T) each, att not produced
    assert(C / NH == FA_HS && FA1_BR == FA_HS); // the K/V load maps threads to d
    float* m_buf = preatt;
    float* l_buf = preatt + (size_t)B * NH * T;
    attention_forward_kernel5<<<B * NH, FA1_BR>>>(out, m_buf, l_buf, inp, B, T, C, NH);
    cudaCheck(cudaGetLastError());
}

void attention_forward(int kernel_num, float* out, float* preatt, float* att, float* qkvr, float* vaccum,
                       const float* inp, int B, int T, int C, int NH, int block_size) {
    switch (kernel_num) {
        case 1: attention_forward1(out, preatt, att, qkvr, vaccum, inp, B, T, C, NH, block_size); break;
        case 2: attention_forward2(out, preatt, att, qkvr, vaccum, inp, B, T, C, NH, block_size); break;
        case 3: attention_forward3(out, preatt, att, qkvr, vaccum, inp, B, T, C, NH, block_size); break;
        case 4: attention_forward4(out, preatt, att, qkvr, vaccum, inp, B, T, C, NH, block_size); break;
        case 5: attention_forward5(out, preatt, att, qkvr, vaccum, inp, B, T, C, NH, block_size); break;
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

    float* out = (float*)malloc(B * T * C * sizeof(float));
    float* preatt = (float*)malloc(att_size * sizeof(float));
    float* att = (float*)malloc(att_size * sizeof(float));
    float* inp = make_random_float(B * T * 3 * C);

    float *d_out, *d_preatt, *d_att, *d_inp, *d_qkvr, *d_vaccum;
    cudaCheck(cudaMalloc(&d_out, B * T * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_preatt, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_att, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp, B * T * 3 * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_qkvr, B * T * 3 * C * sizeof(float))); // permuted q,k,v
    cudaCheck(cudaMalloc(&d_vaccum, B * T * C * sizeof(float)));   // att@v before unpermute
    cudaCheck(cudaMemcpy(d_inp, inp, B * T * 3 * C * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 1;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    attention_forward_cpu(out, preatt, att, inp, B, T, C, NH);

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        attention_forward(kernel_num, d_out, d_preatt, d_att, d_qkvr, d_vaccum, d_inp, B, T, C, NH, block_size);
        if (kernel_num != 2 && kernel_num != 5) {
            // flash versions never materialize att
            validate_result(d_att, att, "att", att_size, 1e-4f);
        }
        validate_result(d_out, out, "out", B * T * C, 1e-4f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 10;
        float elapsed_time = benchmark_kernel(repeat_times, attention_forward, kernel_num,
                                              d_out, d_preatt, d_att, d_qkvr, d_vaccum, d_inp, B, T, C, NH, block_size);
        printf("block_size %4d | time %.4f ms\n", block_size, elapsed_time);
    }

    free(out); free(preatt); free(att); free(inp);
    cudaCheck(cudaFree(d_out)); cudaCheck(cudaFree(d_preatt)); cudaCheck(cudaFree(d_att));
    cudaCheck(cudaFree(d_inp)); cudaCheck(cudaFree(d_qkvr)); cudaCheck(cudaFree(d_vaccum));
    return 0;
}
