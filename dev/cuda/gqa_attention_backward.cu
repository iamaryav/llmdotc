/*
Kernels for grouped-query sliding-window causal attention backward.
Forward (see gqa_attention_forward.cu): s = q.k * scale over visible keys, p = softmax(s), out = p @ v
Backward per query head h (kv head h/G):
dp      = dout @ v^T
ds      = p * (dp - D),  D = rowsum(p * dp) = rowsum(dout * out)
dq      = ds @ k * scale
dk, dv  = sums over the G query heads that share the kv head: ds^T @ q * scale, p^T @ dout
dqkv (B,T,(NH + 2*NKV)*HS) is overwritten (packed like qkv)

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt gqa_attention_backward.cu -o gqa_attention_backward

version 1 uses the stored att matrix and cuBLAS; G heads sharing a kv head form one (G*T, HS) matrix
OMP_NUM_THREADS=8 ./gqa_attention_backward 1

version 2 is flash backward: recomputes p from q, k and the saved lse, never builds a (T,T) matrix, no atomics
key-major kernel for dk/dv (thread per key), query-major kernel for dq (thread per query)
OMP_NUM_THREADS=8 ./gqa_attention_backward 2

version 3 is version 2 with the G query heads split across blocks (G x more blocks):
per-head dk/dv partials go to scratch, a second kernel sums them in fixed order.
On a GTX 1650 this barely helps: the dk/dv kernel's ~41KB smem allows one 64-thread block per SM,
so occupancy, not block count, is the limit (next step: warp per key, dk/dv in registers)
OMP_NUM_THREADS=8 ./gqa_attention_backward 3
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

void gqa_attention_forward_cpu(float* out, float* att, float* lse, const float* qkv,
                               int B, int T, int NH, int NKV, int HS, int W) {
    int G = NH / NKV;
    int row = (NH + 2 * NKV) * HS;
    float scale = 1.0f / sqrtf(HS);
    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            for (int t = 0; t < T; t++) {
                int kvh = h / G;
                const float* q = qkv + ((size_t)b * T + t) * row + h * HS;
                float* att_row = att + (((size_t)b * NH + h) * T + t) * T;
                int t_lo = (t - W + 1 > 0) ? t - W + 1 : 0;
                float maxval = -FLT_MAX;
                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 < t_lo || t2 > t) { att_row[t2] = 0.0f; continue; }
                    const float* k = qkv + ((size_t)b * T + t2) * row + (NH + kvh) * HS;
                    float s = 0.0f;
                    for (int d = 0; d < HS; d++) { s += q[d] * k[d]; }
                    s *= scale;
                    att_row[t2] = s;
                    maxval = fmaxf(maxval, s);
                }
                float sum = 0.0f;
                for (int t2 = t_lo; t2 <= t; t2++) {
                    float e = expf(att_row[t2] - maxval);
                    att_row[t2] = e;
                    sum += e;
                }
                for (int t2 = t_lo; t2 <= t; t2++) { att_row[t2] /= sum; }
                lse[((size_t)b * NH + h) * T + t] = maxval + logf(sum);
                float* o = out + ((size_t)b * T + t) * NH * HS + h * HS;
                for (int d = 0; d < HS; d++) { o[d] = 0.0f; }
                for (int t2 = t_lo; t2 <= t; t2++) {
                    const float* v = qkv + ((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS;
                    for (int d = 0; d < HS; d++) { o[d] += att_row[t2] * v[d]; }
                }
            }
        }
    }
}

// parallel over (b, kv head): the G query heads of a group write the same dk/dv, so they stay in one thread
void gqa_attention_backward_cpu(float* dqkv, const float* dout, const float* qkv, const float* att,
                                int B, int T, int NH, int NKV, int HS, int W) {
    int G = NH / NKV;
    int row = (NH + 2 * NKV) * HS;
    float scale = 1.0f / sqrtf(HS);
    for (size_t i = 0; i < (size_t)B * T * row; i++) { dqkv[i] = 0.0f; }
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int kvh = 0; kvh < NKV; kvh++) {
            float* datt = (float*)malloc(T * sizeof(float));
            for (int g = 0; g < G; g++) {
                int h = kvh * G + g;
                for (int t = 0; t < T; t++) {
                    int t_lo = (t - W + 1 > 0) ? t - W + 1 : 0;
                    const float* p = att + (((size_t)b * NH + h) * T + t) * T;
                    const float* dO = dout + ((size_t)b * T + t) * NH * HS + h * HS;
                    const float* q = qkv + ((size_t)b * T + t) * row + h * HS;
                    float* dq = dqkv + ((size_t)b * T + t) * row + h * HS;
                    float dot = 0.0f;
                    for (int t2 = t_lo; t2 <= t; t2++) {
                        const float* v = qkv + ((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS;
                        float* dv = dqkv + ((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS;
                        float s = 0.0f;
                        for (int d = 0; d < HS; d++) {
                            s += dO[d] * v[d];
                            dv[d] += p[t2] * dO[d];
                        }
                        datt[t2] = s;
                        dot += p[t2] * s;
                    }
                    for (int t2 = t_lo; t2 <= t; t2++) {
                        float ds = p[t2] * (datt[t2] - dot) * scale;
                        const float* k = qkv + ((size_t)b * T + t2) * row + (NH + kvh) * HS;
                        float* dk = dqkv + ((size_t)b * T + t2) * row + (NH + kvh) * HS;
                        for (int d = 0; d < HS; d++) {
                            dq[d] += ds * k[d];
                            dk[d] += ds * q[d];
                        }
                    }
                }
            }
            free(datt);
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels: version 1 (cuBLAS)

// packed qkv -> q (B,NH,T,HS), k,v (B,NKV,T,HS)
__global__ void gqa_permute_kernel(float* q, float* k, float* v, const float* qkv, int B, int T, int NH, int NKV, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = (NH + 2 * NKV) * HS;
    if (idx >= B * T * row) return;
    int d = idx % HS;
    int head = (idx / HS) % (NH + 2 * NKV);
    int bt = idx / row;
    int b = bt / T;
    int t = bt % T;
    float val = qkv[idx];
    if (head < NH) {
        q[(((size_t)b * NH + head) * T + t) * HS + d] = val;
    } else if (head < NH + NKV) {
        k[(((size_t)b * NKV + head - NH) * T + t) * HS + d] = val;
    } else {
        v[(((size_t)b * NKV + head - NH - NKV) * T + t) * HS + d] = val;
    }
}

// dq (B,NH,T,HS), dk,dv (B,NKV,T,HS) -> packed dqkv, inverse of gqa_permute_kernel
__global__ void gqa_unpermute_kernel(float* dqkv, const float* dq, const float* dk, const float* dv, int B, int T, int NH, int NKV, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int row = (NH + 2 * NKV) * HS;
    if (idx >= B * T * row) return;
    int d = idx % HS;
    int head = (idx / HS) % (NH + 2 * NKV);
    int bt = idx / row;
    int b = bt / T;
    int t = bt % T;
    float val;
    if (head < NH) {
        val = dq[(((size_t)b * NH + head) * T + t) * HS + d];
    } else if (head < NH + NKV) {
        val = dk[(((size_t)b * NKV + head - NH) * T + t) * HS + d];
    } else {
        val = dv[(((size_t)b * NKV + head - NH - NKV) * T + t) * HS + d];
    }
    dqkv[idx] = val;
}

// (B,T,NH*HS) -> (B,NH,T,HS)
__global__ void permute_dout_kernel(float* out, const float* inp, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * HS) return;
    int d = idx % HS;
    int t = (idx / HS) % T;
    int h = (idx / (HS * T)) % NH;
    int b = idx / (HS * T * NH);
    out[idx] = inp[((size_t)b * T + t) * NH * HS + h * HS + d];
}

// warp per row: ds = p * (dp - rowsum(p * dp)); p is 0 outside the window so ds is too
__global__ void softmax_backward_kernel(float* ds, const float* dp, const float* att, int N, int T) {
    int lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= N) return;
    const float* a = att + (size_t)r * T;
    const float* d = dp + (size_t)r * T;
    float* o = ds + (size_t)r * T;
    float dot = 0.0f;
    for (int i = lane; i < T; i += 32) { dot += a[i] * d[i]; }
    for (int offset = 16; offset > 0; offset /= 2) { dot += __shfl_xor_sync(0xFFFFFFFF, dot, offset); }
    for (int i = lane; i < T; i += 32) { o[i] = a[i] * (d[i] - dot); }
}

// ----------------------------------------------------------------------------
// GPU kernels: version 2 (flash)

#define HS_C 64      // head size, compile time
#define KV_TILE 64   // keys per block in the dk/dv kernel (thread per key)
#define Q_ROWS 16    // query rows staged in smem per step of the dk/dv kernel
#define Q_TILE 64    // queries per block in the dq kernel (thread per query)
#define K_ROWS 32    // key rows staged in smem per step of the dq kernel

// D[b,h,t] = dout . out, warp per row
__global__ void flash_D_kernel(float* D, const float* dout, const float* out, int B, int T, int NH) {
    int lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; // over (b,h,t)
    if (r >= B * NH * T) return;
    int t = r % T;
    int h = (r / T) % NH;
    int b = r / (T * NH);
    size_t off = ((size_t)b * T + t) * NH * HS_C + h * HS_C;
    float s = 0.0f;
    for (int d = lane; d < HS_C; d += 32) { s += dout[off + d] * out[off + d]; }
    for (int offset = 16; offset > 0; offset /= 2) { s += __shfl_xor_sync(0xFFFFFFFF, s, offset); }
    if (lane == 0) { D[r] = s; }
}

// dk, dv: block = KV_TILE keys of one (b, kv head), thread per key.
// k, v rows in registers; dk, dv accumulators in smem (padded rows, each thread owns one row).
// queries of all G heads that can see these keys are streamed through smem Q_ROWS at a time.
// split_heads = 0: loop all G heads, write dk/dv into dqkv
// split_heads = 1: blockIdx.z = head in group, write this head's partial into partial (B,NH,T,2*HS) as [dk | dv]
__global__ void flash_dkdv_kernel(float* dqkv, float* partial, const float* dout, const float* qkv, const float* lse, const float* D,
                                  int B, int T, int NH, int NKV, int W, int split_heads) {
    __shared__ float dk_s[KV_TILE][HS_C + 1]; // +1: thread i walks row i, avoids 32-way bank conflicts
    __shared__ float dv_s[KV_TILE][HS_C + 1];
    __shared__ float q_s[Q_ROWS][HS_C];       // broadcast reads, no pad needed
    __shared__ float do_s[Q_ROWS][HS_C];
    __shared__ float lse_s[Q_ROWS];
    __shared__ float D_s[Q_ROWS];
    int G = NH / NKV;
    int row = (NH + 2 * NKV) * HS_C;
    int b = blockIdx.y / NKV;
    int kvh = blockIdx.y % NKV;
    int k_start = blockIdx.x * KV_TILE;
    int t2 = k_start + threadIdx.x; // this thread's key
    float scale = rsqrtf((float)HS_C);

    float k[HS_C];
    float v[HS_C];
    for (int d = 0; d < HS_C; d++) {
        bool ok = t2 < T;
        k[d] = ok ? qkv[((size_t)b * T + t2) * row + (NH + kvh) * HS_C + d] * scale : 0.0f; // pre-scaled
        v[d] = ok ? qkv[((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS_C + d] : 0.0f;
        dk_s[threadIdx.x][d] = 0.0f;
        dv_s[threadIdx.x][d] = 0.0f;
    }

    // queries that can see any key in [k_start, k_start + KV_TILE): t in [k_start, k_start + KV_TILE - 1 + W - 1]
    int q_begin = k_start;
    int q_end = min(T, k_start + KV_TILE - 1 + W);
    int g_lo = split_heads ? blockIdx.z : 0;
    int g_hi = split_heads ? blockIdx.z + 1 : G;
    for (int g = g_lo; g < g_hi; g++) {
        int h = kvh * G + g;
        for (int q0 = q_begin; q0 < q_end; q0 += Q_ROWS) {
            __syncthreads(); // previous tile fully consumed
            // stage Q_ROWS query rows and dout rows: 64 threads, 16 rows x 64 floats each
            for (int i = threadIdx.x; i < Q_ROWS * HS_C; i += blockDim.x) {
                int r = i / HS_C;
                int d = i % HS_C;
                int t = q0 + r;
                bool ok = t < T;
                q_s[r][d] = ok ? qkv[((size_t)b * T + t) * row + h * HS_C + d] : 0.0f;
                do_s[r][d] = ok ? dout[((size_t)b * T + t) * NH * HS_C + h * HS_C + d] : 0.0f;
            }
            if (threadIdx.x < Q_ROWS) {
                int t = q0 + threadIdx.x;
                lse_s[threadIdx.x] = (t < T) ? lse[((size_t)b * NH + h) * T + t] : 0.0f;
                D_s[threadIdx.x] = (t < T) ? D[((size_t)b * NH + h) * T + t] : 0.0f;
            }
            __syncthreads();
            if (t2 < T) {
                for (int r = 0; r < Q_ROWS; r++) {
                    int t = q0 + r;
                    if (t >= T || t2 > t || t - t2 >= W) continue; // key not visible to this query
                    float s = 0.0f;
                    float dp = 0.0f;
                    for (int d = 0; d < HS_C; d++) {
                        s += q_s[r][d] * k[d];
                        dp += do_s[r][d] * v[d];
                    }
                    float p = expf(s - lse_s[r]);
                    float ds = p * (dp - D_s[r]);
                    for (int d = 0; d < HS_C; d++) {
                        dv_s[threadIdx.x][d] += p * do_s[r][d];
                        dk_s[threadIdx.x][d] += ds * q_s[r][d];
                    }
                }
            }
        }
    }
    if (t2 < T) {
        float* dk_out;
        float* dv_out;
        if (split_heads) {
            int h = kvh * G + blockIdx.z;
            dk_out = partial + (((size_t)b * NH + h) * T + t2) * 2 * HS_C;
            dv_out = dk_out + HS_C;
        } else {
            dk_out = dqkv + ((size_t)b * T + t2) * row + (NH + kvh) * HS_C;
            dv_out = dqkv + ((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS_C;
        }
        for (int d = 0; d < HS_C; d++) {
            dk_out[d] = dk_s[threadIdx.x][d] * scale;
            dv_out[d] = dv_s[threadIdx.x][d];
        }
    }
}

// version 3: dk/dv[b,t,kvh] = sum over g of partial[b, kvh*G + g, t], thread per (b,t,kvh,d) of [dk|dv]
__global__ void reduce_dkdv_kernel(float* dqkv, const float* partial, int B, int T, int NH, int NKV) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (b, t, kvh, 2*HS)
    if (idx >= B * T * NKV * 2 * HS_C) return;
    int c = idx % (2 * HS_C);           // 0..63 dk, 64..127 dv
    int kvh = (idx / (2 * HS_C)) % NKV;
    int bt = idx / (2 * HS_C * NKV);
    int b = bt / T;
    int t = bt % T;
    int G = NH / NKV;
    float sum = 0.0f;
    for (int g = 0; g < G; g++) {
        sum += partial[(((size_t)b * NH + kvh * G + g) * T + t) * 2 * HS_C + c];
    }
    int row = (NH + 2 * NKV) * HS_C;
    int head = (c < HS_C) ? NH + kvh : NH + NKV + kvh;
    dqkv[(size_t)bt * row + head * HS_C + (c % HS_C)] = sum;
}

// dq: block = Q_TILE queries of one (b, h), thread per query.
// q, dq in registers; this thread's dout row in smem (padded); K/V rows streamed K_ROWS at a time.
__global__ void flash_dq_kernel(float* dqkv, const float* dout, const float* qkv, const float* lse, const float* D,
                                int B, int T, int NH, int NKV, int W) {
    __shared__ float do_s[Q_TILE][HS_C + 1];
    __shared__ float k_s[K_ROWS][HS_C];
    __shared__ float v_s[K_ROWS][HS_C];
    int row = (NH + 2 * NKV) * HS_C;
    int b = blockIdx.y / NH;
    int h = blockIdx.y % NH;
    int kvh = h / (NH / NKV);
    int q_start = blockIdx.x * Q_TILE;
    int t = q_start + threadIdx.x;
    float scale = rsqrtf((float)HS_C);

    float q[HS_C];
    float dq[HS_C];
    for (int d = 0; d < HS_C; d++) {
        bool ok = t < T;
        q[d] = ok ? qkv[((size_t)b * T + t) * row + h * HS_C + d] * scale : 0.0f;
        do_s[threadIdx.x][d] = ok ? dout[((size_t)b * T + t) * NH * HS_C + h * HS_C + d] : 0.0f;
        dq[d] = 0.0f;
    }
    float my_lse = (t < T) ? lse[((size_t)b * NH + h) * T + t] : 0.0f;
    float my_D = (t < T) ? D[((size_t)b * NH + h) * T + t] : 0.0f;

    int k_begin = max(0, q_start - W + 1);
    int k_end = min(T, q_start + Q_TILE);
    for (int k0 = k_begin; k0 < k_end; k0 += K_ROWS) {
        __syncthreads();
        for (int i = threadIdx.x; i < K_ROWS * HS_C; i += blockDim.x) {
            int r = i / HS_C;
            int d = i % HS_C;
            int t2 = k0 + r;
            bool ok = t2 < T;
            k_s[r][d] = ok ? qkv[((size_t)b * T + t2) * row + (NH + kvh) * HS_C + d] : 0.0f;
            v_s[r][d] = ok ? qkv[((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS_C + d] : 0.0f;
        }
        __syncthreads();
        if (t < T) {
            for (int r = 0; r < K_ROWS; r++) {
                int t2 = k0 + r;
                if (t2 > t || t - t2 >= W || t2 >= T) continue;
                float s = 0.0f;
                float dp = 0.0f;
                for (int d = 0; d < HS_C; d++) {
                    s += q[d] * k_s[r][d];
                    dp += do_s[threadIdx.x][d] * v_s[r][d];
                }
                float ds = expf(s - my_lse) * (dp - my_D);
                for (int d = 0; d < HS_C; d++) { dq[d] += ds * k_s[r][d]; }
            }
        }
    }
    if (t < T) {
        float* dq_out = dqkv + ((size_t)b * T + t) * row + h * HS_C;
        for (int d = 0; d < HS_C; d++) { dq_out[d] = dq[d] * scale; }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

struct Buffers {
    float* att;     // (B,NH,T,T) from forward, version 1
    float* dp;      // (B,NH,T,T) scratch, version 1
    float* ds;      // (B,NH,T,T) scratch, version 1
    float* q; float* k; float* v;      // permuted inputs, version 1
    float* dq; float* dk; float* dv;   // permuted grads, version 1
    float* dout_p;  // (B,NH,T,HS), version 1
    float* out;     // (B,T,NH*HS) forward output, version 2
    float* lse;     // (B,NH,T), version 2
    float* D;       // (B,NH,T) scratch, version 2
    float* partial; // (B,NH,T,2*HS) per-head dk/dv, version 3
};

void gqa_attention_backward(int kernel_num, float* dqkv, Buffers s, const float* dout, const float* qkv,
                            int B, int T, int NH, int NKV, int HS, int W, int block_size) {
    int G = NH / NKV;
    int GT = G * T;
    int packed = B * T * (NH + 2 * NKV) * HS;
    switch (kernel_num) {
        case 1: {
            gqa_permute_kernel<<<ceil_div(packed, block_size), block_size>>>(s.q, s.k, s.v, qkv, B, T, NH, NKV, HS);
            permute_dout_kernel<<<ceil_div(B * NH * T * HS, block_size), block_size>>>(s.dout_p, dout, B, T, NH, HS);
            cudaCheck(cudaGetLastError());
            const float one = 1.0f;
            const float zero = 0.0f;
            const float scale = 1.0f / sqrtf(HS);
            // per (b, kv head), row-major math, col-major calls compute transposes
            // dp (GT,T) = dO (GT,HS) @ V^T
            cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, T, GT, HS,
                                                  &one, s.v, HS, (long long)T * HS, s.dout_p, HS, (long long)GT * HS,
                                                  &zero, s.dp, T, (long long)GT * T, B * NKV));
            // dV (T,HS) = att^T (T,GT) @ dO (GT,HS): inner dim GT sums the G heads
            cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, HS, T, GT,
                                                  &one, s.dout_p, HS, (long long)GT * HS, s.att, T, (long long)GT * T,
                                                  &zero, s.dv, HS, (long long)T * HS, B * NKV));
            softmax_backward_kernel<<<ceil_div(B * NH * T * 32, block_size), block_size>>>(s.ds, s.dp, s.att, B * NH * T, T);
            cudaCheck(cudaGetLastError());
            // dQ (GT,HS) = ds (GT,T) @ K (T,HS) * scale
            cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, HS, GT, T,
                                                  &scale, s.k, HS, (long long)T * HS, s.ds, T, (long long)GT * T,
                                                  &zero, s.dq, HS, (long long)GT * HS, B * NKV));
            // dK (T,HS) = ds^T (T,GT) @ Q (GT,HS) * scale
            cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, HS, T, GT,
                                                  &scale, s.q, HS, (long long)GT * HS, s.ds, T, (long long)GT * T,
                                                  &zero, s.dk, HS, (long long)T * HS, B * NKV));
            gqa_unpermute_kernel<<<ceil_div(packed, block_size), block_size>>>(dqkv, s.dq, s.dk, s.dv, B, T, NH, NKV, HS);
            cudaCheck(cudaGetLastError());
            break;
        }
        case 2: {
            // block_size only used for the D kernel
            assert(HS == HS_C && block_size % 32 == 0);
            flash_D_kernel<<<ceil_div(B * NH * T * 32, block_size), block_size>>>(s.D, dout, s.out, B, T, NH);
            cudaCheck(cudaGetLastError());
            flash_dkdv_kernel<<<dim3(ceil_div(T, KV_TILE), B * NKV), KV_TILE>>>(dqkv, NULL, dout, qkv, s.lse, s.D, B, T, NH, NKV, W, 0);
            cudaCheck(cudaGetLastError());
            flash_dq_kernel<<<dim3(ceil_div(T, Q_TILE), B * NH), Q_TILE>>>(dqkv, dout, qkv, s.lse, s.D, B, T, NH, NKV, W);
            cudaCheck(cudaGetLastError());
            break;
        }
        case 3: {
            assert(HS == HS_C && block_size % 32 == 0);
            flash_D_kernel<<<ceil_div(B * NH * T * 32, block_size), block_size>>>(s.D, dout, s.out, B, T, NH);
            cudaCheck(cudaGetLastError());
            flash_dkdv_kernel<<<dim3(ceil_div(T, KV_TILE), B * NKV, G), KV_TILE>>>(dqkv, s.partial, dout, qkv, s.lse, s.D, B, T, NH, NKV, W, 1);
            cudaCheck(cudaGetLastError());
            reduce_dkdv_kernel<<<ceil_div(B * T * NKV * 2 * HS, block_size), block_size>>>(dqkv, s.partial, B, T, NH, NKV);
            cudaCheck(cudaGetLastError());
            flash_dq_kernel<<<dim3(ceil_div(T, Q_TILE), B * NH), Q_TILE>>>(dqkv, dout, qkv, s.lse, s.D, B, T, NH, NKV, W);
            cudaCheck(cudaGetLastError());
            break;
        }
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    int B = 4;
    int T = 1024;
    int NH = 12;
    int NKV = 2;
    int HS = 64;
    int W = 512;
    size_t packed = (size_t)B * T * (NH + 2 * NKV) * HS;
    size_t n_out = (size_t)B * T * NH * HS;
    size_t att_size = (size_t)B * NH * T * T;
    size_t n_kv = (size_t)B * NKV * T * HS;
    size_t n_rows = (size_t)B * NH * T;

    float* qkv = make_random_float(packed);
    float* dout = make_random_float(n_out);
    float* out = (float*)malloc(n_out * sizeof(float));
    float* att = (float*)malloc(att_size * sizeof(float));
    float* lse = (float*)malloc(n_rows * sizeof(float));
    float* dqkv = (float*)malloc(packed * sizeof(float));
    gqa_attention_forward_cpu(out, att, lse, qkv, B, T, NH, NKV, HS, W);
    gqa_attention_backward_cpu(dqkv, dout, qkv, att, B, T, NH, NKV, HS, W);

    float *d_qkv, *d_dout, *d_dqkv;
    Buffers s;
    cudaCheck(cudaMalloc(&d_qkv, packed * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dout, n_out * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dqkv, packed * sizeof(float)));
    cudaCheck(cudaMalloc(&s.att, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dp, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&s.ds, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&s.q, n_out * sizeof(float)));
    cudaCheck(cudaMalloc(&s.k, n_kv * sizeof(float)));
    cudaCheck(cudaMalloc(&s.v, n_kv * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dq, n_out * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dk, n_kv * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dv, n_kv * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dout_p, n_out * sizeof(float)));
    cudaCheck(cudaMalloc(&s.out, n_out * sizeof(float)));
    cudaCheck(cudaMalloc(&s.lse, n_rows * sizeof(float)));
    cudaCheck(cudaMalloc(&s.D, n_rows * sizeof(float)));
    cudaCheck(cudaMalloc(&s.partial, n_out * 2 * sizeof(float)));
    cudaCheck(cudaMemcpy(d_qkv, qkv, packed * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_dout, dout, n_out * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(s.att, att, att_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(s.out, out, n_out * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(s.lse, lse, n_rows * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemset(d_dqkv, 0, packed * sizeof(float)));
        gqa_attention_backward(kernel_num, d_dqkv, s, d_dout, d_qkv, B, T, NH, NKV, HS, W, block_size);
        validate_result(d_dqkv, dqkv, "dqkv", packed, 1e-3f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(10, gqa_attention_backward, kernel_num, d_dqkv, s, d_dout, d_qkv,
                                              B, T, NH, NKV, HS, W, block_size);
        printf("block_size %4d | time %.4f ms\n", block_size, elapsed_time);
    }

    free(qkv); free(dout); free(out); free(att); free(lse); free(dqkv);
    cudaCheck(cudaFree(d_qkv)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_dqkv));
    cudaCheck(cudaFree(s.att)); cudaCheck(cudaFree(s.dp)); cudaCheck(cudaFree(s.ds));
    cudaCheck(cudaFree(s.q)); cudaCheck(cudaFree(s.k)); cudaCheck(cudaFree(s.v));
    cudaCheck(cudaFree(s.dq)); cudaCheck(cudaFree(s.dk)); cudaCheck(cudaFree(s.dv));
    cudaCheck(cudaFree(s.dout_p)); cudaCheck(cudaFree(s.out)); cudaCheck(cudaFree(s.lse)); cudaCheck(cudaFree(s.D));
    cudaCheck(cudaFree(s.partial));
    return 0;
}
