/*
Kernels for causal multi-head attention backward pass.
Forward: preatt = q@k^T*scale (causal), att = softmax(preatt), out = att@v
Backward, per (b,h):
datt    = dout @ v^T
dv      = att^T @ dout
dpreatt = att * (datt - rowsum(att * datt))      softmax backward, 0 above the diagonal
dq      = dpreatt @ k * scale
dk      = dpreatt^T @ q * scale
dinp (B,T,3C) gets [dq | dk | dv] (overwritten: qkv only receives grads from attention)

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt attention_backward.cu -o attention_backward

version 1 is naive: thread per output element for all four products, thread per row softmax backward
OMP_NUM_THREADS=8 ./attention_backward 1

version 2 uses cuBLAS strided batched gemms for the four products, thread per row softmax backward
OMP_NUM_THREADS=8 ./attention_backward 2

version 3 is version 2 with a warp per row softmax backward (coalesced reads, warp reduce)
OMP_NUM_THREADS=8 ./attention_backward 3

version 4 is flash backward: recomputes att from q, k and the forward's lse (B,NH,T), no (T,T) matrix, no atomics
D = rowsum(dout * out), dpreatt = att * (datt - D); key-major kernel for dk/dv, query-major kernel for dq
OMP_NUM_THREADS=8 ./attention_backward 4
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

void attention_forward_cpu(float* out, float* att, float* lse, const float* inp, int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0f / sqrtf(hs);
    #pragma omp parallel for collapse(3)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                const float* q = inp + b * T * C3 + t * C3 + h * hs;
                float* att_bth = att + b * NH * T * T + h * T * T + t * T;
                float maxval = -FLT_MAX;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* k = inp + b * T * C3 + t2 * C3 + h * hs + C;
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) { val += q[i] * k[i]; }
                    val *= scale;
                    maxval = fmaxf(maxval, val);
                    att_bth[t2] = val;
                }
                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float e = expf(att_bth[t2] - maxval);
                    expsum += e;
                    att_bth[t2] = e;
                }
                lse[b * NH * T + h * T + t] = maxval + logf(expsum); // flash backward recomputes att from this
                for (int t2 = 0; t2 < T; t2++) {
                    att_bth[t2] = (t2 <= t) ? att_bth[t2] / expsum : 0.0f;
                }
                float* out_bth = out + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++) { out_bth[i] = 0.0f; }
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* v = inp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
                    for (int i = 0; i < hs; i++) { out_bth[i] += att_bth[t2] * v[i]; }
                }
            }
        }
    }
}

// parallel over (b,h): each head's grads are independent, so no races on dk/dv
void attention_backward_cpu(float* dinp, const float* dout, const float* inp, const float* att,
                            int B, int T, int C, int NH) {
    int C3 = C * 3;
    int hs = C / NH;
    float scale = 1.0f / sqrtf(hs);
    for (size_t i = 0; i < (size_t)B * T * C3; i++) { dinp[i] = 0.0f; }
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int h = 0; h < NH; h++) {
            float* datt = (float*)malloc(T * sizeof(float));
            for (int t = 0; t < T; t++) {
                const float* att_bth = att + b * NH * T * T + h * T * T + t * T;
                const float* dout_bth = dout + b * T * C + t * C + h * hs;
                const float* q = inp + b * T * C3 + t * C3 + h * hs;
                float* dq = dinp + b * T * C3 + t * C3 + h * hs;
                // datt and dv
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* v = inp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
                    float* dv = dinp + b * T * C3 + t2 * C3 + h * hs + 2 * C;
                    float d = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        d += v[i] * dout_bth[i];
                        dv[i] += att_bth[t2] * dout_bth[i];
                    }
                    datt[t2] = d;
                }
                // softmax backward: dpreatt = att * (datt - sum(att*datt))
                float dot = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) { dot += att_bth[t2] * datt[t2]; }
                // dq, dk
                for (int t2 = 0; t2 <= t; t2++) {
                    float dpre = att_bth[t2] * (datt[t2] - dot) * scale;
                    const float* k = inp + b * T * C3 + t2 * C3 + h * hs + C;
                    float* dk = dinp + b * T * C3 + t2 * C3 + h * hs + C;
                    for (int i = 0; i < hs; i++) {
                        dq[i] += k[i] * dpre;
                        dk[i] += q[i] * dpre;
                    }
                }
            }
            free(datt);
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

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

// (B,T,NH,HS) -> (B,NH,T,HS), for dout
__global__ void permute_single_kernel(float* out, const float* inp, int B, int T, int NH, int hs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * hs) return;
    int b = idx / (NH * T * hs);
    int rest = idx % (NH * T * hs);
    int h = rest / (T * hs);
    rest = rest % (T * hs);
    int t = rest / hs;
    int d = rest % hs;
    out[idx] = inp[b * T * NH * hs + t * NH * hs + h * hs + d];
}

// dq,dk,dv each (B,NH,T,HS) -> dinp (B,T,3,NH,HS), inverse of permute_kernel
__global__ void unpermute_kernel(float* dinp, const float* dq, const float* dk, const float* dv, int B, int T, int NH, int hs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * hs) return;
    int b = idx / (NH * T * hs);
    int rest = idx % (NH * T * hs);
    int h = rest / (T * hs);
    rest = rest % (T * hs);
    int t = rest / hs;
    int d = rest % hs;
    int dst = b * T * 3 * NH * hs + t * 3 * NH * hs + h * hs + d;
    dinp[dst] = dq[idx];
    dinp[dst + NH * hs] = dk[idx];
    dinp[dst + 2 * NH * hs] = dv[idx];
}

// naive datt[bh][t][t2] = dout[t] . v[t2], thread per entry, 0 above diagonal
__global__ void datt_kernel1(float* datt, const float* dout_p, const float* v, int BH, int T, int hs) {
    int t2 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int bh = blockIdx.z;
    if (t2 >= T) return;
    size_t o = (size_t)bh * T * T + (size_t)t * T + t2;
    if (t2 > t) { datt[o] = 0.0f; return; }
    const float* a = dout_p + ((size_t)bh * T + t) * hs;
    const float* bv = v + ((size_t)bh * T + t2) * hs;
    float s = 0.0f;
    for (int i = 0; i < hs; i++) { s += a[i] * bv[i]; }
    datt[o] = s;
}

// naive dv[bh][t2][d] = sum_{t >= t2} att[t][t2] * dout[t][d], thread per entry
__global__ void dv_kernel1(float* dv, const float* att, const float* dout_p, int BH, int T, int hs) {
    int d = threadIdx.x;   // blockDim.x == hs
    int t2 = blockIdx.x;
    int bh = blockIdx.y;
    const float* att_b = att + (size_t)bh * T * T;
    const float* dout_b = dout_p + (size_t)bh * T * hs;
    float s = 0.0f;
    for (int t = t2; t < T; t++) { s += att_b[(size_t)t * T + t2] * dout_b[t * hs + d]; }
    dv[((size_t)bh * T + t2) * hs + d] = s;
}

// naive dq[bh][t][d] = scale * sum_{t2 <= t} dpreatt[t][t2] * k[t2][d]
__global__ void dq_kernel1(float* dq, const float* dpreatt, const float* k, int BH, int T, int hs, float scale) {
    int d = threadIdx.x;
    int t = blockIdx.x;
    int bh = blockIdx.y;
    const float* row = dpreatt + (size_t)bh * T * T + (size_t)t * T;
    const float* kb = k + (size_t)bh * T * hs;
    float s = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) { s += row[t2] * kb[t2 * hs + d]; }
    dq[((size_t)bh * T + t) * hs + d] = s * scale;
}

// naive dk[bh][t2][d] = scale * sum_{t >= t2} dpreatt[t][t2] * q[t][d]
__global__ void dk_kernel1(float* dk, const float* dpreatt, const float* q, int BH, int T, int hs, float scale) {
    int d = threadIdx.x;
    int t2 = blockIdx.x;
    int bh = blockIdx.y;
    const float* dp = dpreatt + (size_t)bh * T * T;
    const float* qb = q + (size_t)bh * T * hs;
    float s = 0.0f;
    for (int t = t2; t < T; t++) { s += dp[(size_t)t * T + t2] * qb[t * hs + d]; }
    dk[((size_t)bh * T + t2) * hs + d] = s * scale;
}

// softmax backward, thread per row: two passes over the row (dot, then write)
__global__ void softmax_backward_kernel1(float* dpreatt, const float* datt, const float* att, int N, int T) {
    int row = blockIdx.x * blockDim.x + threadIdx.x; // (b,h,t)
    if (row >= N) return;
    int t = row % T;
    const float* a = att + (size_t)row * T;
    const float* da = datt + (size_t)row * T;
    float* dp = dpreatt + (size_t)row * T;
    float dot = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) { dot += a[t2] * da[t2]; }
    for (int t2 = 0; t2 < T; t2++) {
        dp[t2] = (t2 <= t) ? a[t2] * (da[t2] - dot) : 0.0f; // zeros matter: cuBLAS reads the full square
    }
}

// softmax backward, warp per row: lanes stride the row (coalesced), shuffle reduce for the dot
__global__ void softmax_backward_kernel2(float* dpreatt, const float* datt, const float* att, int N, int T) {
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= N) return;
    int t = row % T;
    const float* a = att + (size_t)row * T;
    const float* da = datt + (size_t)row * T;
    float* dp = dpreatt + (size_t)row * T;
    float dot = 0.0f;
    for (int t2 = lane; t2 <= t; t2 += 32) { dot += a[t2] * da[t2]; }
    for (int offset = 16; offset > 0; offset /= 2) { dot += __shfl_xor_sync(0xFFFFFFFF, dot, offset); }
    for (int t2 = lane; t2 < T; t2 += 32) {
        dp[t2] = (t2 <= t) ? a[t2] * (da[t2] - dot) : 0.0f;
    }
}

// ----------------------------------------------------------------------------
// GPU kernels: version 4 (flash)

#define HS_C 64      // head size, compile time
#define KV_TILE 64   // keys per block in the dk/dv kernel (thread per key)
#define Q_ROWS 16    // query rows staged in smem per step of the dk/dv kernel
#define Q_TILE 64    // queries per block in the dq kernel (thread per query)
#define K_ROWS 32    // key rows staged in smem per step of the dq kernel

// D[b,h,t] = dout . out = rowsum(att * datt), warp per row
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

// dk, dv: block = KV_TILE keys of one (b,h), thread per key; k, v in registers, dk, dv accumulate in smem.
// queries t >= k_start (causal) stream through smem Q_ROWS at a time.
__global__ void flash_dkdv_kernel(float* dinp, const float* dout, const float* inp, const float* lse, const float* D,
                                  int B, int T, int NH) {
    __shared__ float dk_s[KV_TILE][HS_C + 1]; // +1: thread i walks row i, avoids bank conflicts
    __shared__ float dv_s[KV_TILE][HS_C + 1];
    __shared__ float q_s[Q_ROWS][HS_C];       // broadcast reads, no pad needed
    __shared__ float do_s[Q_ROWS][HS_C];
    __shared__ float lse_s[Q_ROWS];
    __shared__ float D_s[Q_ROWS];
    int C = NH * HS_C;
    int C3 = 3 * C;
    int b = blockIdx.y / NH;
    int h = blockIdx.y % NH;
    int k_start = blockIdx.x * KV_TILE;
    int t2 = k_start + threadIdx.x; // this thread's key
    float scale = rsqrtf((float)HS_C);
    const float* base = inp + (size_t)b * T * C3 + h * HS_C;

    float k[HS_C];
    float v[HS_C];
    for (int d = 0; d < HS_C; d++) {
        bool ok = t2 < T;
        k[d] = ok ? base[(size_t)t2 * C3 + C + d] * scale : 0.0f; // pre-scaled
        v[d] = ok ? base[(size_t)t2 * C3 + 2 * C + d] : 0.0f;
        dk_s[threadIdx.x][d] = 0.0f;
        dv_s[threadIdx.x][d] = 0.0f;
    }

    for (int q0 = k_start; q0 < T; q0 += Q_ROWS) {
        __syncthreads(); // previous tile fully consumed
        for (int i = threadIdx.x; i < Q_ROWS * HS_C; i += blockDim.x) {
            int r = i / HS_C;
            int d = i % HS_C;
            int t = q0 + r;
            bool ok = t < T;
            q_s[r][d] = ok ? base[(size_t)t * C3 + d] : 0.0f;
            do_s[r][d] = ok ? dout[((size_t)b * T + t) * C + h * HS_C + d] : 0.0f;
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
                if (t >= T || t2 > t) continue; // causal: key after query
                float s = 0.0f;
                float dp = 0.0f;
                for (int d = 0; d < HS_C; d++) {
                    s += q_s[r][d] * k[d];
                    dp += do_s[r][d] * v[d];
                }
                float p = expf(s - lse_s[r]);    // recomputed att[t][t2]
                float ds = p * (dp - D_s[r]);    // dpreatt
                for (int d = 0; d < HS_C; d++) {
                    dv_s[threadIdx.x][d] += p * do_s[r][d];
                    dk_s[threadIdx.x][d] += ds * q_s[r][d];
                }
            }
        }
    }
    if (t2 < T) {
        float* dk_out = dinp + ((size_t)b * T + t2) * C3 + C + h * HS_C;
        float* dv_out = dinp + ((size_t)b * T + t2) * C3 + 2 * C + h * HS_C;
        for (int d = 0; d < HS_C; d++) {
            dk_out[d] = dk_s[threadIdx.x][d] * scale;
            dv_out[d] = dv_s[threadIdx.x][d];
        }
    }
}

// dq: block = Q_TILE queries of one (b,h), thread per query; q, dq in registers, dout row in smem.
// keys 0..last query of the block stream through smem K_ROWS at a time.
__global__ void flash_dq_kernel(float* dinp, const float* dout, const float* inp, const float* lse, const float* D,
                                int B, int T, int NH) {
    __shared__ float do_s[Q_TILE][HS_C + 1];
    __shared__ float k_s[K_ROWS][HS_C];
    __shared__ float v_s[K_ROWS][HS_C];
    int C = NH * HS_C;
    int C3 = 3 * C;
    int b = blockIdx.y / NH;
    int h = blockIdx.y % NH;
    int q_start = blockIdx.x * Q_TILE;
    int t = q_start + threadIdx.x;
    float scale = rsqrtf((float)HS_C);
    const float* base = inp + (size_t)b * T * C3 + h * HS_C;

    float q[HS_C];
    float dq[HS_C];
    for (int d = 0; d < HS_C; d++) {
        bool ok = t < T;
        q[d] = ok ? base[(size_t)t * C3 + d] * scale : 0.0f;
        do_s[threadIdx.x][d] = ok ? dout[((size_t)b * T + t) * C + h * HS_C + d] : 0.0f;
        dq[d] = 0.0f;
    }
    float my_lse = (t < T) ? lse[((size_t)b * NH + h) * T + t] : 0.0f;
    float my_D = (t < T) ? D[((size_t)b * NH + h) * T + t] : 0.0f;

    int k_end = min(T, q_start + Q_TILE); // causal: no key past the block's last query
    for (int k0 = 0; k0 < k_end; k0 += K_ROWS) {
        __syncthreads();
        for (int i = threadIdx.x; i < K_ROWS * HS_C; i += blockDim.x) {
            int r = i / HS_C;
            int d = i % HS_C;
            int t2 = k0 + r;
            bool ok = t2 < T;
            k_s[r][d] = ok ? base[(size_t)t2 * C3 + C + d] : 0.0f;
            v_s[r][d] = ok ? base[(size_t)t2 * C3 + 2 * C + d] : 0.0f;
        }
        __syncthreads();
        if (t < T) {
            for (int r = 0; r < K_ROWS; r++) {
                int t2 = k0 + r;
                if (t2 > t) break; // rest of the tile is masked too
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
        float* dq_out = dinp + ((size_t)b * T + t) * C3 + h * HS_C;
        for (int d = 0; d < HS_C; d++) { dq_out[d] = dq[d] * scale; }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

// scratch buffers: qkvr (3*B*T*C), dout_p (B*T*C), dqkvr (3*B*T*C), datt, dpreatt (B*NH*T*T)
// version 4 only reads out (B*T*C) and lse (B*NH*T) from forward, D (B*NH*T) is scratch
struct Scratch {
    float* qkvr;
    float* dout_p;
    float* dqkvr;
    float* datt;
    float* dpreatt;
    float* out;
    float* lse;
    float* D;
};

// cuBLAS products, per head; row-major (r,c) matrix == col-major (c,r), so each call computes the transpose
void attention_backward_datt_dv(Scratch s, const float* att, const float* v, float* dv, int BH, int T, int hs) {
    const float one = 1.0f;
    const float zero = 0.0f;
    // datt (T,T) = dout (T,hs) @ v^T  ->  datt^T = v @ dout^T
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, T, T, hs,
                                          &one, v, hs, T * hs, s.dout_p, hs, T * hs,
                                          &zero, s.datt, T, T * T, BH));
    // dv (T,hs) = att^T @ dout  ->  dv^T = dout^T @ att
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, hs, T, T,
                                          &one, s.dout_p, hs, T * hs, att, T, T * T,
                                          &zero, dv, hs, T * hs, BH));
}

void attention_backward_dq_dk(Scratch s, float* q, float* k, float* dq, float* dk, int BH, int T, int hs) {
    const float scale = 1.0f / sqrtf(hs);
    const float zero = 0.0f;
    // dq (T,hs) = dpreatt @ k  ->  dq^T = k^T @ dpreatt^T
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, hs, T, T,
                                          &scale, k, hs, T * hs, s.dpreatt, T, T * T,
                                          &zero, dq, hs, T * hs, BH));
    // dk (T,hs) = dpreatt^T @ q  ->  dk^T = q^T @ dpreatt
    cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, hs, T, T,
                                          &scale, q, hs, T * hs, s.dpreatt, T, T * T,
                                          &zero, dk, hs, T * hs, BH));
}

void attention_backward(int kernel_num, float* dinp, Scratch s, const float* dout, const float* inp, const float* att,
                        int B, int T, int C, int NH, int block_size) {
    int hs = C / NH;
    int BH = B * NH;
    size_t n = (size_t)B * T * C;
    float* q = s.qkvr;
    float* k = s.qkvr + n;
    float* v = s.qkvr + 2 * n;
    float* dq = s.dqkvr;
    float* dk = s.dqkvr + n;
    float* dv = s.dqkvr + 2 * n;

    // flash: reads packed inp directly, writes every element of dinp, no permutes
    if (kernel_num == 4) {
        assert(hs == HS_C && block_size % 32 == 0); // block_size only used for the D kernel
        flash_D_kernel<<<ceil_div(BH * T * 32, block_size), block_size>>>(s.D, dout, s.out, B, T, NH);
        cudaCheck(cudaGetLastError());
        flash_dkdv_kernel<<<dim3(ceil_div(T, KV_TILE), BH), KV_TILE>>>(dinp, dout, inp, s.lse, s.D, B, T, NH);
        cudaCheck(cudaGetLastError());
        flash_dq_kernel<<<dim3(ceil_div(T, Q_TILE), BH), Q_TILE>>>(dinp, dout, inp, s.lse, s.D, B, T, NH);
        cudaCheck(cudaGetLastError());
        return;
    }

    // layout changes shared by versions 1-3
    permute_kernel<<<ceil_div((int)n, block_size), block_size>>>(q, k, v, inp, B, T, NH, hs);
    permute_single_kernel<<<ceil_div((int)n, block_size), block_size>>>(s.dout_p, dout, B, T, NH, hs);
    cudaCheck(cudaGetLastError());

    switch (kernel_num) {
        case 1:
            datt_kernel1<<<dim3(ceil_div(T, block_size), T, BH), block_size>>>(s.datt, s.dout_p, v, BH, T, hs);
            dv_kernel1<<<dim3(T, BH), hs>>>(dv, att, s.dout_p, BH, T, hs);
            softmax_backward_kernel1<<<ceil_div(BH * T, block_size), block_size>>>(s.dpreatt, s.datt, att, BH * T, T);
            dq_kernel1<<<dim3(T, BH), hs>>>(dq, s.dpreatt, k, BH, T, hs, 1.0f / sqrtf(hs));
            dk_kernel1<<<dim3(T, BH), hs>>>(dk, s.dpreatt, q, BH, T, hs, 1.0f / sqrtf(hs));
            cudaCheck(cudaGetLastError());
            break;
        case 2:
            attention_backward_datt_dv(s, att, v, dv, BH, T, hs);
            softmax_backward_kernel1<<<ceil_div(BH * T, block_size), block_size>>>(s.dpreatt, s.datt, att, BH * T, T);
            cudaCheck(cudaGetLastError());
            attention_backward_dq_dk(s, q, k, dq, dk, BH, T, hs);
            break;
        case 3:
            assert(block_size % 32 == 0);
            attention_backward_datt_dv(s, att, v, dv, BH, T, hs);
            softmax_backward_kernel2<<<ceil_div(BH * T * 32, block_size), block_size>>>(s.dpreatt, s.datt, att, BH * T, T);
            cudaCheck(cudaGetLastError());
            attention_backward_dq_dk(s, q, k, dq, dk, BH, T, hs);
            break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }

    unpermute_kernel<<<ceil_div((int)n, block_size), block_size>>>(dinp, dq, dk, dv, B, T, NH, hs);
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    int B = 4;
    int T = 1024;
    int C = 768;
    int NH = 12;
    size_t att_size = (size_t)B * NH * T * T;
    size_t n = (size_t)B * T * C;

    float* inp = make_random_float(3 * n);
    float* dout = make_random_float(n);
    float* out = (float*)malloc(n * sizeof(float));
    float* att = (float*)malloc(att_size * sizeof(float));
    float* dinp = (float*)malloc(3 * n * sizeof(float));
    float* lse = (float*)malloc((size_t)B * NH * T * sizeof(float));

    attention_forward_cpu(out, att, lse, inp, B, T, C, NH);
    attention_backward_cpu(dinp, dout, inp, att, B, T, C, NH);

    float *d_inp, *d_dout, *d_att, *d_dinp;
    Scratch s;
    cudaCheck(cudaMalloc(&d_inp, 3 * n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dout, n * sizeof(float)));
    cudaCheck(cudaMalloc(&d_att, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dinp, 3 * n * sizeof(float)));
    cudaCheck(cudaMalloc(&s.qkvr, 3 * n * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dout_p, n * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dqkvr, 3 * n * sizeof(float)));
    cudaCheck(cudaMalloc(&s.datt, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&s.dpreatt, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&s.out, n * sizeof(float)));
    cudaCheck(cudaMalloc(&s.lse, (size_t)B * NH * T * sizeof(float)));
    cudaCheck(cudaMalloc(&s.D, (size_t)B * NH * T * sizeof(float)));
    cudaCheck(cudaMemcpy(d_inp, inp, 3 * n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_dout, dout, n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_att, att, att_size * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(s.out, out, n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(s.lse, lse, (size_t)B * NH * T * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 3;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        attention_backward(kernel_num, d_dinp, s, d_dout, d_inp, d_att, B, T, C, NH, block_size);
        validate_result(d_dinp, dinp, "dinp", 3 * n, 1e-3f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 10;
        float elapsed_time = benchmark_kernel(repeat_times, attention_backward, kernel_num,
                                              d_dinp, s, d_dout, d_inp, d_att, B, T, C, NH, block_size);
        printf("block_size %4d | time %.4f ms\n", block_size, elapsed_time);
    }

    free(inp); free(dout); free(out); free(att); free(dinp); free(lse);
    cudaCheck(cudaFree(d_inp)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_att)); cudaCheck(cudaFree(d_dinp));
    cudaCheck(cudaFree(s.qkvr)); cudaCheck(cudaFree(s.dout_p)); cudaCheck(cudaFree(s.dqkvr));
    cudaCheck(cudaFree(s.datt)); cudaCheck(cudaFree(s.dpreatt));
    cudaCheck(cudaFree(s.out)); cudaCheck(cudaFree(s.lse)); cudaCheck(cudaFree(s.D));
    return 0;
}
