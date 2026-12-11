/*
GPT training in CUDA (fp32), same structure as llm.c train_gpt2_fp32.cu, architecture from llmc/gpt.py:
- token embedding only (no position table), RoPE on q/k (half-split), QK-norm (param-free RMSNorm per head)
- grouped-query attention (NKV kv heads), causal + sliding window W
- pre-norm LayerNorm (with weight/bias) before attention and MLP, no biases in linear layers
- gated MLP: relu(x Wg) * (x Wu) then Wd
- final param-free RMSNorm, untied lm_head
- AdamW (decay only on 2D weights), global-norm grad clipping, linear warmup + cosine LR decay
No dropout (llm.c style); gpt.py's dropout must be 0 to compare numerically.

Build: make -C llmc gpt          (or see llmc/Makefile)
Train: ./llmc/gpt -i "dev/data/tinyshakespeare/tiny_shakespeare_train.bin" -j "dev/data/tinyshakespeare/tiny_shakespeare_val.bin" -e d6 -b 4 -t 512
*/

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <float.h>
#include <assert.h>
#include <time.h>
#include <glob.h>
#include <sys/stat.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// ----------------------------------------------------------------------------
// error checking and small utils

void cuda_check(cudaError_t error, const char* file, int line) {
    if (error != cudaSuccess) {
        printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}
#define cudaCheck(err) (cuda_check(err, __FILE__, __LINE__))

void cublas_check(cublasStatus_t status, const char* file, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("[cuBLAS ERROR]: %d %s %d\n", status, file, line);
        exit(EXIT_FAILURE);
    }
}
#define cublasCheck(status) (cublas_check(status, __FILE__, __LINE__))

FILE* fopen_check(const char* path, const char* mode) {
    FILE* fp = fopen(path, mode);
    if (fp == NULL) {
        printf("Error: failed to open file '%s' (mode %s)\n", path, mode);
        exit(EXIT_FAILURE);
    }
    return fp;
}

void fread_check(void* ptr, size_t size, size_t nmemb, FILE* fp) {
    size_t got = fread(ptr, size, nmemb, fp);
    if (got != nmemb) {
        printf("Error: short read (expected %zu items, got %zu)\n", nmemb, got);
        exit(EXIT_FAILURE);
    }
}

void* malloc_check(size_t size) {
    void* p = malloc(size);
    if (p == NULL) {
        printf("Error: malloc of %zu bytes failed\n", size);
        exit(EXIT_FAILURE);
    }
    return p;
}

template<class T>
__host__ __device__ T ceil_div(T a, T b) { return (a + b - 1) / b; }

static cublasHandle_t cublas_handle;
static int cuda_num_SMs = 0;

// ----------------------------------------------------------------------------
// kernels (best versions from dev/cuda, adapted)

#define HS_C 64 // head size: the attention kernels keep a whole head row in registers

__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) { val += __shfl_xor_sync(0xFFFFFFFF, val, offset); }
    return val;
}

// --- embedding (encoder_forward/backward.cu, token table only)

__global__ void encoder_forward_kernel(float* out, const int* inp, const float* wte, int BT, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over BT*C
    if (idx >= BT * C) return;
    int bt = idx / C;
    int c = idx % C;
    out[idx] = wte[(size_t)inp[bt] * C + c];
}

// repeated tokens hit the same row -> atomics (fp32 add order is nondeterministic)
__global__ void encoder_backward_kernel(float* dwte, const float* dout, const int* inp, int BT, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * C) return;
    int bt = idx / C;
    int c = idx % C;
    atomicAdd(&dwte[(size_t)inp[bt] * C + c], dout[idx]);
}

// --- layernorm (layernorm_forward.cu kernel 3, layernorm_backward.cu kernel 3)

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp,
                                         const float* weight, const float* bias, int N, int C) {
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank(); // warp per row
    if (idx >= N) return;
    const float* x = inp + (size_t)idx * C;
    float sum = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += 32) { sum += x[i]; }
    float m = cg::reduce(warp, sum, cg::plus<float>{}) / C;
    float v = 0.0f;
    for (int i = warp.thread_rank(); i < C; i += 32) { float d = x[i] - m; v += d * d; }
    float s = rsqrtf(cg::reduce(warp, v, cg::plus<float>{}) / C + 1e-5f);
    float* o = out + (size_t)idx * C;
    for (int i = warp.thread_rank(); i < C; i += 32) { o[i] = s * (x[i] - m) * weight[i] + bias[i]; }
    if (warp.thread_rank() == 0) { mean[idx] = m; rstd[idx] = s; }
}

// warp per row, grid-stride over rows; dweight/dbias accumulated in smem, one atomic per channel per block
__global__ void layernorm_backward_kernel(float* dinp, float* dweight, float* dbias,
                                          const float* dout, const float* inp, const float* weight,
                                          const float* mean, const float* rstd, int N, int C) {
    extern __shared__ float shared[]; // [dbias C][dweight C]
    float* dbias_s = shared;
    float* dweight_s = shared + C;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    for (int i = threadIdx.x; i < C; i += blockDim.x) { dbias_s[i] = 0.0f; dweight_s[i] = 0.0f; }
    __syncthreads();
    int warps_per_grid = gridDim.x * warp.meta_group_size();
    for (int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank(); idx < N; idx += warps_per_grid) {
        const float* dy = dout + (size_t)idx * C;
        const float* x = inp + (size_t)idx * C;
        float* dx = dinp + (size_t)idx * C;
        float m = mean[idx];
        float s = rstd[idx];
        float dnorm_mean = 0.0f;
        float dnorm_norm_mean = 0.0f;
        for (int i = warp.thread_rank(); i < C; i += 32) {
            float n = (x[i] - m) * s;
            float dn = weight[i] * dy[i];
            dnorm_mean += dn;
            dnorm_norm_mean += dn * n;
        }
        dnorm_mean = cg::reduce(warp, dnorm_mean, cg::plus<float>{}) / C;
        dnorm_norm_mean = cg::reduce(warp, dnorm_norm_mean, cg::plus<float>{}) / C;
        for (int i = warp.thread_rank(); i < C; i += 32) {
            float n = (x[i] - m) * s;
            float dn = weight[i] * dy[i];
            atomicAdd(&dbias_s[i], dy[i]);
            atomicAdd(&dweight_s[i], n * dy[i]);
            dx[i] += (dn - dnorm_mean - n * dnorm_norm_mean) * s; // += : residual stream grad
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        atomicAdd(&dbias[i], dbias_s[i]);
        atomicAdd(&dweight[i], dweight_s[i]);
    }
}

// --- param-free RMSNorm (rmsnorm_forward/backward.cu), eps = FLT_EPSILON like torch fp32

// warp per row of C: final norm
__global__ void rmsnorm_forward_kernel(float* out, float* rstd, const float* inp, int N, int C) {
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    float ss = 0.0f;
    for (int c = lane; c < C; c += 32) { ss += x[c] * x[c]; }
    float s = rsqrtf(warp_reduce_sum(ss) / C + FLT_EPSILON);
    float* o = out + (size_t)i * C;
    for (int c = lane; c < C; c += 32) { o[c] = x[c] * s; }
    if (lane == 0) { rstd[i] = s; }
}

// dinp += r * (dy - x * r^2 * mean(dy * x))
__global__ void rmsnorm_backward_kernel(float* dinp, const float* dout, const float* inp, const float* rstd, int N, int C) {
    int lane = threadIdx.x % 32;
    int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= N) return;
    const float* x = inp + (size_t)i * C;
    const float* dy = dout + (size_t)i * C;
    float* dx = dinp + (size_t)i * C;
    float r = rstd[i];
    float dot = 0.0f;
    for (int c = lane; c < C; c += 32) { dot += dy[c] * x[c]; }
    float k = r * r * warp_reduce_sum(dot) / C;
    for (int c = lane; c < C; c += 32) { dx[c] += r * (dy[c] - x[c] * k); }
}

// QK-norm: RMSNorm over each q and k head (HS floats) of packed qkv; v copied through.
// thread per (bt, head) of the NH+NKV normalized heads, plus v copy by the same rows' threads
__global__ void qknorm_forward_kernel(float* out, float* rstd, const float* inp, int BT, int NH, int NKV) {
    int lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; // warp per (bt, head) over all NH+2NKV heads
    int heads = NH + 2 * NKV;
    if (r >= BT * heads) return;
    int head = r % heads;
    const float* x = inp + (size_t)r * HS_C;
    float* o = out + (size_t)r * HS_C;
    if (head >= NH + NKV) { // v head: unchanged
        for (int d = lane; d < HS_C; d += 32) { o[d] = x[d]; }
        return;
    }
    float ss = 0.0f;
    for (int d = lane; d < HS_C; d += 32) { ss += x[d] * x[d]; }
    float s = rsqrtf(warp_reduce_sum(ss) / HS_C + FLT_EPSILON);
    for (int d = lane; d < HS_C; d += 32) { o[d] = x[d] * s; }
    if (lane == 0) { rstd[(r / heads) * (NH + NKV) + head] = s; }
}

// in place on dqkv q/k heads: dx = r * (dy - x * r^2 * mean(dy * x)); each lane reads its dy before writing it
__global__ void qknorm_backward_kernel(float* dqkv, const float* inp, const float* rstd, int BT, int NH, int NKV) {
    int lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; // over (bt, head < NH+NKV)
    if (r >= BT * (NH + NKV)) return;
    int bt = r / (NH + NKV);
    int head = r % (NH + NKV);
    size_t off = ((size_t)bt * (NH + 2 * NKV) + head) * HS_C;
    const float* x = inp + off;
    float* d = dqkv + off;
    float s = rstd[r];
    float dot = 0.0f;
    for (int i = lane; i < HS_C; i += 32) { dot += d[i] * x[i]; }
    float k = s * s * warp_reduce_sum(dot) / HS_C;
    for (int i = lane; i < HS_C; i += 32) { d[i] = s * (d[i] - x[i] * k); }
}

// --- RoPE (rope_forward/backward.cu), in place on the q and k heads of packed qkv

// table (T, HS/2); double-precision cos/sin of the fp32 angle, matches gpt.py
__global__ void precompute_freqs_kernel(float* cos_t, float* sin_t, int T, float base) {
    int half = HS_C / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * half) return;
    int t = idx / half;
    int i = idx % half;
    float exponent = (float)((double)(2 * i) / HS_C);
    float inv_freq = (float)(1.0 / (double)(float)pow((double)base, (double)exponent));
    float angle = (float)t * inv_freq;
    cos_t[idx] = (float)cos((double)angle);
    sin_t[idx] = (float)sin((double)angle);
}

// direction +1: forward rotation, -1: backward (transpose)
__global__ void rope_kernel(float* qkv, const float* cos_t, const float* sin_t, int BT, int T, int NH, int NKV, float direction) {
    int half = HS_C / 2;
    int heads = NH + NKV;
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (bt, head, i)
    if (idx >= BT * heads * half) return;
    int i = idx % half;
    int h = (idx / half) % heads;
    int bt = idx / (half * heads);
    int t = bt % T;
    float* x = qkv + ((size_t)bt * (NH + 2 * NKV) + h) * HS_C;
    float x1 = x[i];
    float x2 = x[i + half];
    float c = cos_t[t * half + i];
    float s = sin_t[t * half + i] * direction;
    x[i] = x1 * c + x2 * s;
    x[i + half] = -x1 * s + x2 * c;
}

// --- elementwise

__global__ void residual_forward_kernel(float* out, const float* inp1, const float* inp2, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) { out[idx] = inp1[idx] + inp2[idx]; }
}

// gu row = [gate I | up I]; h = relu(gate) * up
__global__ void relu_glu_forward_kernel(float* out, const float* gu, int N, int I) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * I) return;
    int n = idx / I;
    int i = idx % I;
    const float* g = gu + (size_t)n * 2 * I;
    out[idx] = fmaxf(g[i], 0.0f) * g[i + I];
}

__global__ void relu_glu_backward_kernel(float* dgu, const float* dout, const float* gu, int N, int I) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * I) return;
    int n = idx / I;
    int i = idx % I;
    size_t row = (size_t)n * 2 * I;
    float g = gu[row + i];
    float u = gu[row + I + i];
    float dh = dout[idx];
    dgu[row + i] = (g > 0.0f) ? dh * u : 0.0f;
    dgu[row + I + i] = dh * fmaxf(g, 0.0f);
}

// --- GQA sliding-window flash attention (gqa_attention_forward.cu v2, gqa_attention_backward.cu v2)

#define FA_BR 64
#define FA_BC 64
__global__ void attention_forward_kernel(float* out, float* lse, const float* qkv, int B, int T, int NH, int NKV, int W) {
    __shared__ float k_s[FA_BC][HS_C];
    __shared__ float v_s[FA_BC][HS_C];
    int bh = blockIdx.y;
    int b = bh / NH;
    int h = bh % NH;
    int kvh = h / (NH / NKV);
    int row = (NH + 2 * NKV) * HS_C;
    int q_start = blockIdx.x * FA_BR;
    int t = q_start + threadIdx.x;
    const float* base = qkv + (size_t)b * T * row;
    float scale = rsqrtf((float)HS_C);
    float q[HS_C];
    float o[HS_C];
    for (int d = 0; d < HS_C; d++) {
        q[d] = (t < T) ? base[(size_t)t * row + h * HS_C + d] * scale : 0.0f;
        o[d] = 0.0f;
    }
    float m = -FLT_MAX;
    float l = 0.0f;
    int k_begin = (max(0, q_start - W + 1) / FA_BC) * FA_BC;
    int k_end = min(T, q_start + FA_BR);
    for (int k_start = k_begin; k_start < k_end; k_start += FA_BC) {
        for (int r = 0; r < FA_BC; r++) {
            int t2 = k_start + r;
            bool ok = t2 < T;
            k_s[r][threadIdx.x] = ok ? base[(size_t)t2 * row + (NH + kvh) * HS_C + threadIdx.x] : 0.0f;
            v_s[r][threadIdx.x] = ok ? base[(size_t)t2 * row + (NH + NKV + kvh) * HS_C + threadIdx.x] : 0.0f;
        }
        __syncthreads();
        if (t < T) {
            int j_lo = max(0, t - W + 1 - k_start);
            int j_hi = min(FA_BC, t - k_start + 1);
            for (int j = j_lo; j < j_hi; j++) {
                float s = 0.0f;
                for (int d = 0; d < HS_C; d++) { s += q[d] * k_s[j][d]; }
                float m_new = fmaxf(m, s);
                float corr = expf(m - m_new);
                float p = expf(s - m_new);
                l = l * corr + p;
                for (int d = 0; d < HS_C; d++) { o[d] = o[d] * corr + p * v_s[j][d]; }
                m = m_new;
            }
        }
        __syncthreads();
    }
    if (t < T) {
        float* out_bt = out + ((size_t)b * T + t) * NH * HS_C + h * HS_C;
        float inv_l = 1.0f / l;
        for (int d = 0; d < HS_C; d++) { out_bt[d] = o[d] * inv_l; }
        lse[(size_t)bh * T + t] = m + logf(l);
    }
}

// D = rowsum(dout * out), warp per (b,h,t)
__global__ void attention_D_kernel(float* D, const float* dout, const float* out, int B, int T, int NH) {
    int lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= B * NH * T) return;
    int t = r % T;
    int h = (r / T) % NH;
    int b = r / (T * NH);
    size_t off = ((size_t)b * T + t) * NH * HS_C + h * HS_C;
    float s = 0.0f;
    for (int d = lane; d < HS_C; d += 32) { s += dout[off + d] * out[off + d]; }
    s = warp_reduce_sum(s);
    if (lane == 0) { D[r] = s; }
}

#define KV_TILE 64
#define Q_ROWS 16
__global__ void attention_dkdv_kernel(float* dqkv, const float* dout, const float* qkv, const float* lse, const float* D,
                                      int B, int T, int NH, int NKV, int W) {
    __shared__ float dk_s[KV_TILE][HS_C + 1];
    __shared__ float dv_s[KV_TILE][HS_C + 1];
    __shared__ float q_s[Q_ROWS][HS_C];
    __shared__ float do_s[Q_ROWS][HS_C];
    __shared__ float lse_s[Q_ROWS];
    __shared__ float D_s[Q_ROWS];
    int G = NH / NKV;
    int row = (NH + 2 * NKV) * HS_C;
    int b = blockIdx.y / NKV;
    int kvh = blockIdx.y % NKV;
    int k_start = blockIdx.x * KV_TILE;
    int t2 = k_start + threadIdx.x;
    float scale = rsqrtf((float)HS_C);
    float k[HS_C];
    float v[HS_C];
    for (int d = 0; d < HS_C; d++) {
        bool ok = t2 < T;
        k[d] = ok ? qkv[((size_t)b * T + t2) * row + (NH + kvh) * HS_C + d] * scale : 0.0f;
        v[d] = ok ? qkv[((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS_C + d] : 0.0f;
        dk_s[threadIdx.x][d] = 0.0f;
        dv_s[threadIdx.x][d] = 0.0f;
    }
    int q_end = min(T, k_start + KV_TILE - 1 + W);
    for (int g = 0; g < G; g++) {
        int h = kvh * G + g;
        for (int q0 = k_start; q0 < q_end; q0 += Q_ROWS) {
            __syncthreads();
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
                    if (t >= T || t2 > t || t - t2 >= W) continue;
                    float s = 0.0f;
                    float dp = 0.0f;
                    for (int d = 0; d < HS_C; d++) { s += q_s[r][d] * k[d]; dp += do_s[r][d] * v[d]; }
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
        float* dk_out = dqkv + ((size_t)b * T + t2) * row + (NH + kvh) * HS_C;
        float* dv_out = dqkv + ((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS_C;
        for (int d = 0; d < HS_C; d++) {
            dk_out[d] = dk_s[threadIdx.x][d] * scale;
            dv_out[d] = dv_s[threadIdx.x][d];
        }
    }
}

#define Q_TILE 64
#define K_ROWS 32
__global__ void attention_dq_kernel(float* dqkv, const float* dout, const float* qkv, const float* lse, const float* D,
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
                for (int d = 0; d < HS_C; d++) { s += q[d] * k_s[r][d]; dp += do_s[threadIdx.x][d] * v_s[r][d]; }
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

// --- fused classifier (classifier_fused.cu version 3 without f128): logits -> dlogits in place, losses

__device__ void online_merge(float& m, float& s, float m_o, float s_o) {
    float m_new = fmaxf(m, m_o);
    s = s * expf(m - m_new) + s_o * expf(m_o - m_new);
    m = m_new;
}

__global__ void fused_classifier_kernel(float* logits, float* losses, const int* targets, float dloss, int V, int Vp) {
    __shared__ float s_max[32];
    __shared__ float s_sum[32];
    int row = blockIdx.x;
    float* x = logits + (size_t)row * Vp;
    int target = targets[row];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    float m = -FLT_MAX;
    float s = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) { online_merge(m, s, x[j], 1.0f); }
    for (int offset = 16; offset > 0; offset /= 2) {
        online_merge(m, s, __shfl_xor_sync(0xFFFFFFFF, m, offset), __shfl_xor_sync(0xFFFFFFFF, s, offset));
    }
    if (lane == 0) { s_max[warp_id] = m; s_sum[warp_id] = s; }
    __syncthreads();
    m = (lane < num_warps) ? s_max[lane] : -FLT_MAX;
    s = (lane < num_warps) ? s_sum[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
        online_merge(m, s, __shfl_xor_sync(0xFFFFFFFF, m, offset), __shfl_xor_sync(0xFFFFFFFF, s, offset));
    }
    float x_target = x[target];
    __syncthreads(); // everyone has read x[target] before it is overwritten
    if (threadIdx.x == 0) { losses[row] = logf(s) + m - x_target; }
    float inv_s = 1.0f / s;
    for (int j = threadIdx.x; j < Vp; j += blockDim.x) {
        float p = expf(x[j] - m) * inv_s;
        x[j] = (j < V) ? (p - (j == target ? 1.0f : 0.0f)) * dloss : 0.0f;
    }
}

// --- optimizer (adamw.cu) and global norm (global_norm.cu version 3)

__global__ void adamw_kernel(float* params, const float* grads, float* m, float* v, size_t n,
                             float lr, float beta1, float beta2, float bc1, float bc2, float eps, float wd, float grad_scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grads[i] * grad_scale; // grad clipping folded in
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi;
    v[i] = vi;
    params[i] -= lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * params[i]);
}

__global__ void norm_partial_kernel(float* partials, const float* data, size_t count) {
    __shared__ float shared[32];
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x) {
        acc += data[i] * data[i];
    }
    acc = warp_reduce_sum(acc);
    if (threadIdx.x % 32 == 0) { shared[threadIdx.x / 32] = acc; }
    __syncthreads();
    if (threadIdx.x < 32) {
        acc = (threadIdx.x < blockDim.x / 32) ? shared[threadIdx.x] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (threadIdx.x == 0) { partials[blockIdx.x] = acc; }
    }
}

__global__ void sum_partials_kernel(float* out, const float* partials, int n) {
    __shared__ float shared[32];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { acc += partials[i]; }
    acc = warp_reduce_sum(acc);
    if (threadIdx.x % 32 == 0) { shared[threadIdx.x / 32] = acc; }
    __syncthreads();
    if (threadIdx.x < 32) {
        acc = (threadIdx.x < blockDim.x / 32) ? shared[threadIdx.x] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (threadIdx.x == 0) { *out = acc; }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void encoder_forward(float* out, const int* inp, const float* wte, int BT, int C) {
    encoder_forward_kernel<<<ceil_div(BT * C, 256), 256>>>(out, inp, wte, BT, C);
    cudaCheck(cudaGetLastError());
}

void encoder_backward(float* dwte, const float* dout, const int* inp, int BT, int C) {
    encoder_backward_kernel<<<ceil_div(BT * C, 256), 256>>>(dwte, dout, inp, BT, C);
    cudaCheck(cudaGetLastError());
}

void layernorm_forward(float* out, float* mean, float* rstd, const float* inp, const float* w, const float* b, int N, int C) {
    layernorm_forward_kernel<<<ceil_div(N * 32, 256), 256>>>(out, mean, rstd, inp, w, b, N, C);
    cudaCheck(cudaGetLastError());
}

void layernorm_backward(float* dinp, float* dw, float* db, const float* dout, const float* inp, const float* w,
                        const float* mean, const float* rstd, int N, int C) {
    layernorm_backward_kernel<<<cuda_num_SMs * 2, 512, 2 * C * sizeof(float)>>>(dinp, dw, db, dout, inp, w, mean, rstd, N, C);
    cudaCheck(cudaGetLastError());
}

void rmsnorm_forward(float* out, float* rstd, const float* inp, int N, int C) {
    rmsnorm_forward_kernel<<<ceil_div(N * 32, 256), 256>>>(out, rstd, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void rmsnorm_backward(float* dinp, const float* dout, const float* inp, const float* rstd, int N, int C) {
    rmsnorm_backward_kernel<<<ceil_div(N * 32, 256), 256>>>(dinp, dout, inp, rstd, N, C);
    cudaCheck(cudaGetLastError());
}

void qknorm_forward(float* out, float* rstd, const float* inp, int BT, int NH, int NKV) {
    qknorm_forward_kernel<<<ceil_div(BT * (NH + 2 * NKV) * 32, 256), 256>>>(out, rstd, inp, BT, NH, NKV);
    cudaCheck(cudaGetLastError());
}

void qknorm_backward(float* dqkv, const float* inp, const float* rstd, int BT, int NH, int NKV) {
    qknorm_backward_kernel<<<ceil_div(BT * (NH + NKV) * 32, 256), 256>>>(dqkv, inp, rstd, BT, NH, NKV);
    cudaCheck(cudaGetLastError());
}

void rope(float* qkv, const float* cos_t, const float* sin_t, int BT, int T, int NH, int NKV, float direction) {
    int n = BT * (NH + NKV) * (HS_C / 2);
    rope_kernel<<<ceil_div(n, 256), 256>>>(qkv, cos_t, sin_t, BT, T, NH, NKV, direction);
    cudaCheck(cudaGetLastError());
}

void residual_forward(float* out, const float* a, const float* b, int N) {
    residual_forward_kernel<<<ceil_div(N, 256), 256>>>(out, a, b, N);
    cudaCheck(cudaGetLastError());
}

void relu_glu_forward(float* out, const float* gu, int N, int I) {
    relu_glu_forward_kernel<<<ceil_div(N * I, 256), 256>>>(out, gu, N, I);
    cudaCheck(cudaGetLastError());
}

void relu_glu_backward(float* dgu, const float* dout, const float* gu, int N, int I) {
    relu_glu_backward_kernel<<<ceil_div(N * I, 256), 256>>>(dgu, dout, gu, N, I);
    cudaCheck(cudaGetLastError());
}

void attention_forward(float* out, float* lse, const float* qkv, int B, int T, int NH, int NKV, int W) {
    attention_forward_kernel<<<dim3(ceil_div(T, FA_BR), B * NH), FA_BR>>>(out, lse, qkv, B, T, NH, NKV, W);
    cudaCheck(cudaGetLastError());
}

void attention_backward(float* dqkv, float* D, const float* dout, const float* out, const float* qkv, const float* lse,
                        int B, int T, int NH, int NKV, int W) {
    attention_D_kernel<<<ceil_div(B * NH * T * 32, 256), 256>>>(D, dout, out, B, T, NH);
    cudaCheck(cudaGetLastError());
    attention_dkdv_kernel<<<dim3(ceil_div(T, KV_TILE), B * NKV), KV_TILE>>>(dqkv, dout, qkv, lse, D, B, T, NH, NKV, W);
    cudaCheck(cudaGetLastError());
    attention_dq_kernel<<<dim3(ceil_div(T, Q_TILE), B * NH), Q_TILE>>>(dqkv, dout, qkv, lse, D, B, T, NH, NKV, W);
    cudaCheck(cudaGetLastError());
}

// out (BT,OC) = inp (BT,C) @ weight^T; row-major view of cuBLAS's column-major (see matmul_forward.cu)
void matmul_forward(float* out, const float* inp, const float* weight, int BT, int C, int OC) {
    const float one = 1.0f, zero = 0.0f;
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, OC, BT, C, &one, weight, C, inp, C, &zero, out, OC));
}

// dinp = dout @ weight (overwrite), dweight += dout^T @ inp (accumulate over micro-steps)
void matmul_backward(float* dinp, float* dweight, const float* dout, const float* inp, const float* weight, int BT, int C, int OC) {
    const float one = 1.0f, zero = 0.0f;
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, C, BT, OC, &one, weight, C, dout, OC, &zero, dinp, C));
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, C, OC, BT, &one, inp, C, dout, OC, &one, dweight, C));
}

void fused_classifier(float* logits, float* losses, const int* targets, float dloss, int BT, int V, int Vp) {
    fused_classifier_kernel<<<BT, 1024>>>(logits, losses, targets, dloss, V, Vp);
    cudaCheck(cudaGetLastError());
}

// ----------------------------------------------------------------------------
// GPT model definition

typedef struct {
    int max_seq_len;      // max sequence length, e.g. 1024
    int vocab_size;       // real vocab, e.g. 50257
    int padded_vocab_size;// padded to a multiple of 128, e.g. 50304
    int num_layers;       // L
    int num_heads;        // NH query heads
    int num_kv_heads;     // NKV key/value heads (GQA)
    int channels;         // C
    int intermediate;     // I, MLP hidden size
    int sliding_window;   // W, attention window
} GPTConfig;

// parameters, grouped by type across layers like llm.c
#define NUM_PARAMETER_TENSORS 10
typedef struct {
    float* wte;      // (Vp, C) token embedding
    float* ln1w;     // (L, C)
    float* ln1b;     // (L, C)
    float* qkvw;     // (L, (NH + 2*NKV)*HS, C) = [q_proj; k_proj; v_proj]
    float* attprojw; // (L, C, NH*HS) out_proj
    float* ln2w;     // (L, C)
    float* ln2b;     // (L, C)
    float* fcw;      // (L, 2*I, C) = [gate_proj; up_proj]
    float* fcprojw;  // (L, C, I) down_proj
    float* lm_head;  // (Vp, C) untied output head
} ParameterTensors;

void fill_in_parameter_sizes(size_t* sizes, int* decay, GPTConfig config) {
    size_t Vp = config.padded_vocab_size;
    size_t C = config.channels;
    size_t L = config.num_layers;
    size_t HS = C / config.num_heads;
    size_t QKV = (config.num_heads + 2 * config.num_kv_heads) * HS;
    size_t I = config.intermediate;
    sizes[0] = Vp * C;                     decay[0] = 1; // gpt.py: weight decay on every >=2D param
    sizes[1] = L * C;                      decay[1] = 0;
    sizes[2] = L * C;                      decay[2] = 0;
    sizes[3] = L * QKV * C;                decay[3] = 1;
    sizes[4] = L * C * config.num_heads * HS; decay[4] = 1;
    sizes[5] = L * C;                      decay[5] = 0;
    sizes[6] = L * C;                      decay[6] = 0;
    sizes[7] = L * 2 * I * C;              decay[7] = 1;
    sizes[8] = L * C * I;                  decay[8] = 1;
    sizes[9] = Vp * C;                     decay[9] = 1;
}

// one device allocation, pointers carved out in order
float* malloc_and_point_parameters(ParameterTensors* params, size_t* sizes) {
    size_t total = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) { total += sizes[i]; }
    float* mem;
    cudaCheck(cudaMalloc(&mem, total * sizeof(float)));
    float** ptrs[] = {&params->wte, &params->ln1w, &params->ln1b, &params->qkvw, &params->attprojw,
                      &params->ln2w, &params->ln2b, &params->fcw, &params->fcprojw, &params->lm_head};
    float* it = mem;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) { *(ptrs[i]) = it; it += sizes[i]; }
    return mem;
}

#define NUM_ACTIVATION_TENSORS 21
typedef struct {
    float* encoded;   // (B,T,C)
    float* ln1;       // (L,B,T,C)
    float* ln1_mean;  // (L,B,T)
    float* ln1_rstd;  // (L,B,T)
    float* qkv_rope;  // (L,B,T,QKV) after RoPE, before QK-norm (QK-norm backward input)
    float* qkv;       // (L,B,T,QKV) attention input: normed q,k and raw v
    float* qk_rstd;   // (L,B,T,NH+NKV)
    float* atty;      // (L,B,T,NH*HS) attention output, before out_proj
    float* att_lse;   // (L,B,NH,T)
    float* residual2; // (L,B,T,C) after attention residual
    float* ln2;       // (L,B,T,C)
    float* ln2_mean;  // (L,B,T)
    float* ln2_rstd;  // (L,B,T)
    float* fch;       // (L,B,T,2I) [gate | up]
    float* fch_act;   // (L,B,T,I) relu(gate) * up
    float* residual3; // (L,B,T,C) after MLP residual = next layer input
    float* lnf;       // (B,T,C) final RMSNorm output
    float* lnf_rstd;  // (B,T)
    float* losses;    // (B,T)
    float* output;    // (B,T,Vp) logits, overwritten by dlogits in backward
    float* scratch;   // misc (B,NH,T) for attention backward D
} ActivationTensors;

void fill_in_activation_sizes(size_t* act_sizes, int B, int T, GPTConfig config) {
    size_t Vp = config.padded_vocab_size;
    size_t L = config.num_layers;
    size_t NH = config.num_heads;
    size_t NKV = config.num_kv_heads;
    size_t C = config.channels;
    size_t HS = C / NH;
    size_t QKV = (NH + 2 * NKV) * HS;
    size_t I = config.intermediate;
    size_t BT = (size_t)B * T;
    act_sizes[0] = BT * C;
    act_sizes[1] = L * BT * C;
    act_sizes[2] = L * BT;
    act_sizes[3] = L * BT;
    act_sizes[4] = L * BT * QKV;
    act_sizes[5] = L * BT * QKV;
    act_sizes[6] = L * BT * (NH + NKV);
    act_sizes[7] = L * BT * NH * HS;
    act_sizes[8] = L * B * NH * T;
    act_sizes[9] = L * BT * C;
    act_sizes[10] = L * BT * C;
    act_sizes[11] = L * BT;
    act_sizes[12] = L * BT;
    act_sizes[13] = L * BT * 2 * I;
    act_sizes[14] = L * BT * I;
    act_sizes[15] = L * BT * C;
    act_sizes[16] = BT * C;
    act_sizes[17] = BT;
    act_sizes[18] = BT;
    act_sizes[19] = BT * Vp;
    act_sizes[20] = (size_t)B * NH * T;
}

float* malloc_and_point_activations(ActivationTensors* acts, size_t* act_sizes) {
    size_t total = 0;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) { total += act_sizes[i]; }
    float* mem;
    cudaCheck(cudaMalloc(&mem, total * sizeof(float)));
    float** ptrs[] = {&acts->encoded, &acts->ln1, &acts->ln1_mean, &acts->ln1_rstd, &acts->qkv_rope, &acts->qkv,
                      &acts->qk_rstd, &acts->atty, &acts->att_lse, &acts->residual2, &acts->ln2, &acts->ln2_mean,
                      &acts->ln2_rstd, &acts->fch, &acts->fch_act, &acts->residual3, &acts->lnf, &acts->lnf_rstd,
                      &acts->losses, &acts->output, &acts->scratch};
    float* it = mem;
    for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) { *(ptrs[i]) = it; it += act_sizes[i]; }
    return mem;
}

// backward scratch, reused by every layer
typedef struct {
    float* dresidual; // (B,T,C) residual stream grad
    float* dbuf;      // (B,T,C) grad into ln outputs / attention output
    float* dqkv;      // (B,T,QKV)
    float* dfch;      // (B,T,2I)
    float* dfch_act;  // (B,T,I)
} GradScratch;

typedef struct {
    GPTConfig config;
    ParameterTensors params;
    size_t param_sizes[NUM_PARAMETER_TENSORS];
    int param_decay[NUM_PARAMETER_TENSORS];
    float* params_memory;
    size_t num_parameters;
    ParameterTensors grads;
    float* grads_memory;
    float* m_memory;
    float* v_memory;
    ActivationTensors acts;
    size_t act_sizes[NUM_ACTIVATION_TENSORS];
    float* acts_memory;
    size_t num_activations;
    GradScratch gs;
    float* gs_memory;
    float* rope_cos;   // (max_seq_len, HS/2)
    float* rope_sin;
    float* norm_partials;
    float* norm_out;
    int batch_size;
    int seq_len;
    int* inputs;       // device (B,T)
    int* targets;      // device (B,T)
    int* cpu_targets;  // host copy for mean loss
    float* cpu_losses; // host (B,T)
    float mean_loss;   // -1 until a forward with targets
} GPT;

#define MODEL_MAGIC 20261212
#define MODEL_VERSION 1

void gpt_setup(GPT* model, GPTConfig config) {
    model->config = config;
    assert(config.channels % config.num_heads == 0);
    assert(config.channels / config.num_heads == HS_C); // attention kernels are built for head size 64
    assert(config.num_heads % config.num_kv_heads == 0);
    fill_in_parameter_sizes(model->param_sizes, model->param_decay, config);
    model->num_parameters = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) { model->num_parameters += model->param_sizes[i]; }
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_sizes);
    model->grads_memory = NULL;
    model->m_memory = NULL;
    model->v_memory = NULL;
    model->acts_memory = NULL;
    model->gs_memory = NULL;
    model->inputs = NULL;
    model->targets = NULL;
    model->cpu_targets = NULL;
    model->cpu_losses = NULL;
    model->batch_size = 0;
    model->seq_len = 0;
    model->mean_loss = -1.0f;
    int half = HS_C / 2;
    cudaCheck(cudaMalloc(&model->rope_cos, config.max_seq_len * half * sizeof(float)));
    cudaCheck(cudaMalloc(&model->rope_sin, config.max_seq_len * half * sizeof(float)));
    precompute_freqs_kernel<<<ceil_div(config.max_seq_len * half, 256), 256>>>(model->rope_cos, model->rope_sin, config.max_seq_len, 10000.0f);
    cudaCheck(cudaGetLastError());
    cudaCheck(cudaMalloc(&model->norm_partials, cuda_num_SMs * 2 * sizeof(float)));
    cudaCheck(cudaMalloc(&model->norm_out, sizeof(float)));
}

// load a checkpoint written by llmc/export_gpt.py or gpt_save
void gpt_build_from_checkpoint(GPT* model, const char* path) {
    FILE* f = fopen_check(path, "rb");
    int header[256];
    fread_check(header, sizeof(int), 256, f);
    if (header[0] != MODEL_MAGIC) { printf("Bad magic in model file %s\n", path); exit(EXIT_FAILURE); }
    if (header[1] != MODEL_VERSION) { printf("Bad version in model file %s\n", path); exit(EXIT_FAILURE); }
    GPTConfig c;
    c.max_seq_len = header[2];
    c.vocab_size = header[3];
    c.num_layers = header[4];
    c.num_heads = header[5];
    c.num_kv_heads = header[6];
    c.channels = header[7];
    c.intermediate = header[8];
    c.sliding_window = header[9];
    c.padded_vocab_size = header[10];
    gpt_setup(model, c);
    float* cpu = (float*)malloc_check(model->num_parameters * sizeof(float));
    fread_check(cpu, sizeof(float), model->num_parameters, f);
    fclose(f);
    cudaCheck(cudaMemcpy(model->params_memory, cpu, model->num_parameters * sizeof(float), cudaMemcpyHostToDevice));
    free(cpu);
}

void gpt_save(GPT* model, const char* path) {
    GPTConfig c = model->config;
    int header[256] = {0};
    header[0] = MODEL_MAGIC;
    header[1] = MODEL_VERSION;
    header[2] = c.max_seq_len;
    header[3] = c.vocab_size;
    header[4] = c.num_layers;
    header[5] = c.num_heads;
    header[6] = c.num_kv_heads;
    header[7] = c.channels;
    header[8] = c.intermediate;
    header[9] = c.sliding_window;
    header[10] = c.padded_vocab_size;
    float* cpu = (float*)malloc_check(model->num_parameters * sizeof(float));
    cudaCheck(cudaMemcpy(cpu, model->params_memory, model->num_parameters * sizeof(float), cudaMemcpyDeviceToHost));
    FILE* f = fopen_check(path, "wb");
    fwrite(header, sizeof(int), 256, f);
    fwrite(cpu, sizeof(float), model->num_parameters, f);
    fclose(f);
    free(cpu);
}

// random init like gpt.py: N(0, 0.02) for embedding and linear weights, down_proj N(0, 0.02/sqrt(2L)), LayerNorm w=1 b=0
uint64_t rng_state = 1337;
float randn_cpu() {
    // xorshift64* -> two uniforms -> Box-Muller
    auto next = []() {
        rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
        return (rng_state * 0x2545F4914F6CDD1DULL) >> 40; // 24 random bits
    };
    float u1 = ((float)next() + 1.0f) / 16777217.0f;
    float u2 = (float)next() / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
}

void gpt_build_from_random(GPT* model, GPTConfig config) {
    gpt_setup(model, config);
    float* cpu = (float*)malloc_check(model->num_parameters * sizeof(float));
    size_t off = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        bool is_ln_weight = (i == 1 || i == 5);
        bool is_ln_bias = (i == 2 || i == 6);
        float std = (i == 8) ? 0.02f / sqrtf(2.0f * config.num_layers) : 0.02f; // fcprojw = down_proj
        for (size_t j = 0; j < model->param_sizes[i]; j++) {
            cpu[off + j] = is_ln_weight ? 1.0f : is_ln_bias ? 0.0f : std * randn_cpu();
        }
        off += model->param_sizes[i];
    }
    // padded vocab rows of wte and lm_head stay zero: they never receive gradient
    size_t C = config.channels;
    size_t pad = (size_t)(config.padded_vocab_size - config.vocab_size) * C;
    memset(cpu + (size_t)config.vocab_size * C, 0, pad * sizeof(float));
    size_t lm_off = model->num_parameters - model->param_sizes[9];
    memset(cpu + lm_off + (size_t)config.vocab_size * C, 0, pad * sizeof(float));
    cudaCheck(cudaMemcpy(model->params_memory, cpu, model->num_parameters * sizeof(float), cudaMemcpyHostToDevice));
    free(cpu);
}

void gpt_forward(GPT* model, const int* inputs, const int* targets, int B, int T) {
    GPTConfig c = model->config;
    int L = c.num_layers;
    int NH = c.num_heads;
    int NKV = c.num_kv_heads;
    int C = c.channels;
    int HS = C / NH;
    int QKV = (NH + 2 * NKV) * HS;
    int I = c.intermediate;
    int V = c.vocab_size;
    int Vp = c.padded_vocab_size;
    int BT = B * T;
    if (T > c.max_seq_len) { printf("T %d > max_seq_len %d\n", T, c.max_seq_len); exit(EXIT_FAILURE); }

    // lazily allocate activations for this (B,T); later calls must not exceed it
    if (model->acts_memory == NULL) {
        model->batch_size = B;
        model->seq_len = T;
        fill_in_activation_sizes(model->act_sizes, B, T, c);
        model->num_activations = 0;
        for (int i = 0; i < NUM_ACTIVATION_TENSORS; i++) { model->num_activations += model->act_sizes[i]; }
        printf("allocating %zu MiB for activations\n", model->num_activations * sizeof(float) >> 20);
        model->acts_memory = malloc_and_point_activations(&model->acts, model->act_sizes);
        cudaCheck(cudaMalloc(&model->inputs, BT * sizeof(int)));
        cudaCheck(cudaMalloc(&model->targets, BT * sizeof(int)));
        model->cpu_losses = (float*)malloc_check(BT * sizeof(float));
        model->cpu_targets = (int*)malloc_check(BT * sizeof(int));
    } else if (B != model->batch_size || T != model->seq_len) {
        printf("Model was set up for B=%d T=%d, got B=%d T=%d\n", model->batch_size, model->seq_len, B, T);
        exit(EXIT_FAILURE);
    }
    cudaCheck(cudaMemcpy(model->inputs, inputs, BT * sizeof(int), cudaMemcpyHostToDevice));
    if (targets != NULL) {
        cudaCheck(cudaMemcpy(model->targets, targets, BT * sizeof(int), cudaMemcpyHostToDevice));
    }

    ParameterTensors p = model->params;
    ActivationTensors a = model->acts;
    encoder_forward(a.encoded, model->inputs, p.wte, BT, C);

    for (int l = 0; l < L; l++) {
        float* residual = (l == 0) ? a.encoded : a.residual3 + (size_t)(l - 1) * BT * C;
        float* l_ln1 = a.ln1 + (size_t)l * BT * C;
        float* l_ln1_mean = a.ln1_mean + (size_t)l * BT;
        float* l_ln1_rstd = a.ln1_rstd + (size_t)l * BT;
        float* l_qkv_rope = a.qkv_rope + (size_t)l * BT * QKV;
        float* l_qkv = a.qkv + (size_t)l * BT * QKV;
        float* l_qk_rstd = a.qk_rstd + (size_t)l * BT * (NH + NKV);
        float* l_atty = a.atty + (size_t)l * BT * NH * HS;
        float* l_lse = a.att_lse + (size_t)l * B * NH * T;
        float* l_residual2 = a.residual2 + (size_t)l * BT * C;
        float* l_ln2 = a.ln2 + (size_t)l * BT * C;
        float* l_ln2_mean = a.ln2_mean + (size_t)l * BT;
        float* l_ln2_rstd = a.ln2_rstd + (size_t)l * BT;
        float* l_fch = a.fch + (size_t)l * BT * 2 * I;
        float* l_fch_act = a.fch_act + (size_t)l * BT * I;
        float* l_residual3 = a.residual3 + (size_t)l * BT * C;

        // attention block: x + out_proj(attn(qknorm(rope(ln1(x) Wqkv))))
        layernorm_forward(l_ln1, l_ln1_mean, l_ln1_rstd, residual, p.ln1w + l * C, p.ln1b + l * C, BT, C);
        matmul_forward(l_qkv_rope, l_ln1, p.qkvw + (size_t)l * QKV * C, BT, C, QKV);
        rope(l_qkv_rope, model->rope_cos, model->rope_sin, BT, T, NH, NKV, 1.0f);
        qknorm_forward(l_qkv, l_qk_rstd, l_qkv_rope, BT, NH, NKV);
        attention_forward(l_atty, l_lse, l_qkv, B, T, NH, NKV, c.sliding_window);
        matmul_forward(l_residual2, l_atty, p.attprojw + (size_t)l * C * NH * HS, BT, NH * HS, C); // temp: proj out
        residual_forward(l_residual2, residual, l_residual2, BT * C);

        // MLP block: x + down(relu(gate) * up)
        layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, p.ln2w + l * C, p.ln2b + l * C, BT, C);
        matmul_forward(l_fch, l_ln2, p.fcw + (size_t)l * 2 * I * C, BT, C, 2 * I);
        relu_glu_forward(l_fch_act, l_fch, BT, I);
        matmul_forward(l_residual3, l_fch_act, p.fcprojw + (size_t)l * C * I, BT, I, C);
        residual_forward(l_residual3, l_residual2, l_residual3, BT * C);
    }

    float* residual = a.residual3 + (size_t)(L - 1) * BT * C;
    rmsnorm_forward(a.lnf, a.lnf_rstd, residual, BT, C);
    matmul_forward(a.output, a.lnf, p.lm_head, BT, C, Vp);

    if (targets != NULL) {
        // fused softmax + loss; also writes dlogits (mean loss over B*T) in place for backward
        fused_classifier(a.output, a.losses, model->targets, 1.0f / BT, BT, V, Vp);
        cudaCheck(cudaMemcpy(model->cpu_losses, a.losses, BT * sizeof(float), cudaMemcpyDeviceToHost));
        double mean = 0.0;
        for (int i = 0; i < BT; i++) { mean += model->cpu_losses[i]; }
        model->mean_loss = mean / BT;
    } else {
        model->mean_loss = -1.0f;
    }
}

void gpt_zero_grad(GPT* model) {
    if (model->grads_memory != NULL) {
        cudaCheck(cudaMemset(model->grads_memory, 0, model->num_parameters * sizeof(float)));
    }
}

// grad_scale: 1/grad_accum_steps, applied to dlogits so grads come out averaged over micro-steps
void gpt_backward(GPT* model, float grad_scale) {
    if (model->mean_loss == -1.0f) { printf("Error: must forward with targets before backward\n"); exit(EXIT_FAILURE); }
    GPTConfig c = model->config;
    int B = model->batch_size;
    int T = model->seq_len;
    int L = c.num_layers;
    int NH = c.num_heads;
    int NKV = c.num_kv_heads;
    int C = c.channels;
    int HS = C / NH;
    int QKV = (NH + 2 * NKV) * HS;
    int I = c.intermediate;
    int Vp = c.padded_vocab_size;
    int BT = B * T;

    if (model->grads_memory == NULL) {
        model->grads_memory = malloc_and_point_parameters(&model->grads, model->param_sizes);
        cudaCheck(cudaMemset(model->grads_memory, 0, model->num_parameters * sizeof(float)));
        size_t gs_size = (size_t)BT * (2 * C + QKV + 2 * I + I);
        cudaCheck(cudaMalloc(&model->gs_memory, gs_size * sizeof(float)));
        float* it = model->gs_memory;
        model->gs.dresidual = it; it += (size_t)BT * C;
        model->gs.dbuf = it;      it += (size_t)BT * C;
        model->gs.dqkv = it;      it += (size_t)BT * QKV;
        model->gs.dfch = it;      it += (size_t)BT * 2 * I;
        model->gs.dfch_act = it;
    }
    ParameterTensors p = model->params;
    ParameterTensors g = model->grads;
    ActivationTensors a = model->acts;
    GradScratch gs = model->gs;

    if (grad_scale != 1.0f) {
        // dlogits were computed for a mean over this micro-batch; scale for gradient accumulation
        cublasCheck(cublasSscal(cublas_handle, BT * Vp, &grad_scale, a.output, 1));
    }

    // head: logits = lnf @ lm_head^T, lnf = rmsnorm(x)
    matmul_backward(gs.dbuf, g.lm_head, a.output, a.lnf, p.lm_head, BT, C, Vp);
    cudaCheck(cudaMemset(gs.dresidual, 0, (size_t)BT * C * sizeof(float)));
    rmsnorm_backward(gs.dresidual, gs.dbuf, a.residual3 + (size_t)(L - 1) * BT * C, a.lnf_rstd, BT, C);

    for (int l = L - 1; l >= 0; l--) {
        float* residual = (l == 0) ? a.encoded : a.residual3 + (size_t)(l - 1) * BT * C;
        float* l_ln1 = a.ln1 + (size_t)l * BT * C;
        float* l_ln1_mean = a.ln1_mean + (size_t)l * BT;
        float* l_ln1_rstd = a.ln1_rstd + (size_t)l * BT;
        float* l_qkv_rope = a.qkv_rope + (size_t)l * BT * QKV;
        float* l_qkv = a.qkv + (size_t)l * BT * QKV;
        float* l_qk_rstd = a.qk_rstd + (size_t)l * BT * (NH + NKV);
        float* l_atty = a.atty + (size_t)l * BT * NH * HS;
        float* l_lse = a.att_lse + (size_t)l * B * NH * T;
        float* l_residual2 = a.residual2 + (size_t)l * BT * C;
        float* l_ln2 = a.ln2 + (size_t)l * BT * C;
        float* l_ln2_mean = a.ln2_mean + (size_t)l * BT;
        float* l_ln2_rstd = a.ln2_rstd + (size_t)l * BT;
        float* l_fch = a.fch + (size_t)l * BT * 2 * I;
        float* l_fch_act = a.fch_act + (size_t)l * BT * I;

        // MLP block; dresidual flows straight through the residual add
        matmul_backward(gs.dfch_act, g.fcprojw + (size_t)l * C * I, gs.dresidual, l_fch_act, p.fcprojw + (size_t)l * C * I, BT, I, C);
        relu_glu_backward(gs.dfch, gs.dfch_act, l_fch, BT, I);
        matmul_backward(gs.dbuf, g.fcw + (size_t)l * 2 * I * C, gs.dfch, l_ln2, p.fcw + (size_t)l * 2 * I * C, BT, C, 2 * I);
        layernorm_backward(gs.dresidual, g.ln2w + l * C, g.ln2b + l * C, gs.dbuf, l_residual2, p.ln2w + l * C, l_ln2_mean, l_ln2_rstd, BT, C);

        // attention block
        matmul_backward(gs.dbuf, g.attprojw + (size_t)l * C * NH * HS, gs.dresidual, l_atty, p.attprojw + (size_t)l * C * NH * HS, BT, NH * HS, C);
        attention_backward(gs.dqkv, a.scratch, gs.dbuf, l_atty, l_qkv, l_lse, B, T, NH, NKV, c.sliding_window);
        qknorm_backward(gs.dqkv, l_qkv_rope, l_qk_rstd, BT, NH, NKV);
        rope(gs.dqkv, model->rope_cos, model->rope_sin, BT, T, NH, NKV, -1.0f);
        matmul_backward(gs.dbuf, g.qkvw + (size_t)l * QKV * C, gs.dqkv, l_ln1, p.qkvw + (size_t)l * QKV * C, BT, C, QKV);
        layernorm_backward(gs.dresidual, g.ln1w + l * C, g.ln1b + l * C, gs.dbuf, residual, p.ln1w + l * C, l_ln1_mean, l_ln1_rstd, BT, C);
    }
    encoder_backward(g.wte, gs.dresidual, model->inputs, BT, C);
}

// global grad norm (sum of squares over all params), deterministic two-stage reduction
float gpt_grad_norm(GPT* model) {
    int grid = cuda_num_SMs * 2;
    norm_partial_kernel<<<grid, 512>>>(model->norm_partials, model->grads_memory, model->num_parameters);
    cudaCheck(cudaGetLastError());
    sum_partials_kernel<<<1, 1024>>>(model->norm_out, model->norm_partials, grid);
    cudaCheck(cudaGetLastError());
    float norm2;
    cudaCheck(cudaMemcpy(&norm2, model->norm_out, sizeof(float), cudaMemcpyDeviceToHost));
    return sqrtf(norm2);
}

// AdamW step, t is 1-based. grad_scale implements clip_grad_norm_ (applied to grads on the fly)
void gpt_update(GPT* model, float lr, float beta1, float beta2, float eps, float weight_decay, float grad_scale, int t) {
    if (model->m_memory == NULL) {
        cudaCheck(cudaMalloc(&model->m_memory, model->num_parameters * sizeof(float)));
        cudaCheck(cudaMalloc(&model->v_memory, model->num_parameters * sizeof(float)));
        cudaCheck(cudaMemset(model->m_memory, 0, model->num_parameters * sizeof(float)));
        cudaCheck(cudaMemset(model->v_memory, 0, model->num_parameters * sizeof(float)));
    }
    float bc1 = 1.0f - powf(beta1, t);
    float bc2 = 1.0f - powf(beta2, t);
    size_t off = 0;
    for (int i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        size_t n = model->param_sizes[i];
        float wd = model->param_decay[i] ? weight_decay : 0.0f; // no decay on LayerNorm params
        adamw_kernel<<<ceil_div(n, (size_t)512), 512>>>(model->params_memory + off, model->grads_memory + off,
                                                        model->m_memory + off, model->v_memory + off, n,
                                                        lr, beta1, beta2, bc1, bc2, eps, wd, grad_scale);
        cudaCheck(cudaGetLastError());
        off += n;
    }
}

void gpt_free(GPT* model) {
    cudaCheck(cudaFree(model->params_memory));
    cudaCheck(cudaFree(model->grads_memory));
    cudaCheck(cudaFree(model->m_memory));
    cudaCheck(cudaFree(model->v_memory));
    cudaCheck(cudaFree(model->acts_memory));
    cudaCheck(cudaFree(model->gs_memory));
    cudaCheck(cudaFree(model->rope_cos));
    cudaCheck(cudaFree(model->rope_sin));
    cudaCheck(cudaFree(model->norm_partials));
    cudaCheck(cudaFree(model->norm_out));
    cudaCheck(cudaFree(model->inputs));
    cudaCheck(cudaFree(model->targets));
    free(model->cpu_losses);
    free(model->cpu_targets);
}

// optimizer state checkpoint: step, AdamW m and v (params are saved with gpt_save)
void gpt_save_state(GPT* model, const char* path, int step, size_t loader_pos, int loader_shard) {
    size_t n = model->num_parameters;
    float* cpu = (float*)malloc_check(n * sizeof(float));
    FILE* f = fopen_check(path, "wb");
    int header[256] = {0};
    header[0] = MODEL_MAGIC + 1;
    header[1] = step;
    header[2] = loader_shard;
    fwrite(header, sizeof(int), 256, f);
    fwrite(&loader_pos, sizeof(size_t), 1, f);
    cudaCheck(cudaMemcpy(cpu, model->m_memory, n * sizeof(float), cudaMemcpyDeviceToHost));
    fwrite(cpu, sizeof(float), n, f);
    cudaCheck(cudaMemcpy(cpu, model->v_memory, n * sizeof(float), cudaMemcpyDeviceToHost));
    fwrite(cpu, sizeof(float), n, f);
    fclose(f);
    free(cpu);
}

void gpt_load_state(GPT* model, const char* path, int* step, size_t* loader_pos, int* loader_shard) {
    size_t n = model->num_parameters;
    FILE* f = fopen_check(path, "rb");
    int header[256];
    fread_check(header, sizeof(int), 256, f);
    if (header[0] != MODEL_MAGIC + 1) { printf("Bad magic in state file %s\n", path); exit(EXIT_FAILURE); }
    *step = header[1];
    *loader_shard = header[2];
    fread_check(loader_pos, sizeof(size_t), 1, f);
    if (model->m_memory == NULL) {
        cudaCheck(cudaMalloc(&model->m_memory, n * sizeof(float)));
        cudaCheck(cudaMalloc(&model->v_memory, n * sizeof(float)));
    }
    float* cpu = (float*)malloc_check(n * sizeof(float));
    fread_check(cpu, sizeof(float), n, f);
    cudaCheck(cudaMemcpy(model->m_memory, cpu, n * sizeof(float), cudaMemcpyHostToDevice));
    fread_check(cpu, sizeof(float), n, f);
    cudaCheck(cudaMemcpy(model->v_memory, cpu, n * sizeof(float), cudaMemcpyHostToDevice));
    fclose(f);
    free(cpu);
}

// ----------------------------------------------------------------------------
// data loader: llm.c / gpt.py .bin shards (256 int32 header: 20240520, 1, num_tokens; then uint16 tokens)

typedef struct {
    int B;
    int T;
    glob_t glob_result;
    int current_shard;
    uint16_t* tokens;     // whole current shard in memory
    size_t shard_num_tokens;
    size_t current_position;
    int* inputs;          // (B,T)
    int* targets;         // (B,T)
} DataLoader;

void dataloader_load_shard(DataLoader* loader, int shard) {
    const char* path = loader->glob_result.gl_pathv[shard];
    FILE* f = fopen_check(path, "rb");
    int header[256];
    fread_check(header, sizeof(int), 256, f);
    if (header[0] != 20240520) { printf("Bad magic in data file %s\n", path); exit(EXIT_FAILURE); }
    if (header[1] != 1) { printf("Bad version in data file %s\n", path); exit(EXIT_FAILURE); }
    size_t ntok = (size_t)header[2];
    free(loader->tokens);
    loader->tokens = (uint16_t*)malloc_check(ntok * sizeof(uint16_t));
    fread_check(loader->tokens, sizeof(uint16_t), ntok, f);
    fclose(f);
    loader->shard_num_tokens = ntok;
    if (ntok < (size_t)loader->B * loader->T + 1) {
        printf("Shard %s has %zu tokens, need at least B*T+1 = %d\n", path, ntok, loader->B * loader->T + 1);
        exit(EXIT_FAILURE);
    }
    loader->current_shard = shard;
}

void dataloader_init(DataLoader* loader, const char* pattern, int B, int T) {
    loader->B = B;
    loader->T = T;
    loader->tokens = NULL;
    if (glob(pattern, 0, NULL, &loader->glob_result) != 0 || loader->glob_result.gl_pathc == 0) {
        printf("Error: no data files match pattern '%s'\n", pattern);
        exit(EXIT_FAILURE);
    }
    loader->inputs = (int*)malloc_check(B * T * sizeof(int));
    loader->targets = (int*)malloc_check(B * T * sizeof(int));
    dataloader_load_shard(loader, 0);
    loader->current_position = 0;
}

void dataloader_reset(DataLoader* loader) {
    if (loader->current_shard != 0) { dataloader_load_shard(loader, 0); }
    loader->current_position = 0;
}

void dataloader_next_batch(DataLoader* loader) {
    size_t BT = (size_t)loader->B * loader->T;
    if (loader->current_position + BT + 1 > loader->shard_num_tokens) {
        // next shard (wraps around), same as gpt.py DistributedDataLoader.advance
        int next = (loader->current_shard + 1) % (int)loader->glob_result.gl_pathc;
        if (next != loader->current_shard) { dataloader_load_shard(loader, next); }
        loader->current_position = 0;
    }
    uint16_t* buf = loader->tokens + loader->current_position;
    for (size_t i = 0; i < BT; i++) {
        loader->inputs[i] = buf[i];
        loader->targets[i] = buf[i + 1];
    }
    loader->current_position += BT;
}

void dataloader_free(DataLoader* loader) {
    free(loader->tokens);
    free(loader->inputs);
    free(loader->targets);
    globfree(&loader->glob_result);
}

// ----------------------------------------------------------------------------
// tokenizer (llm.c format: 256 int32 header 20240328, version, vocab_size, eot; then length-prefixed byte strings)

typedef struct {
    uint32_t vocab_size;
    char** token_table;
    int init_ok;
    int eot_token;
} Tokenizer;

void tokenizer_init(Tokenizer* tok, const char* path) {
    FILE* f = fopen(path, "rb");
    tok->init_ok = 0;
    tok->eot_token = 50256;
    if (f == NULL) {
        printf("(tokenizer %s not found: samples will print token ids)\n", path);
        return;
    }
    uint32_t header[256];
    fread_check(header, sizeof(uint32_t), 256, f);
    if (header[0] != 20240328) { printf("Bad magic in tokenizer file\n"); fclose(f); return; }
    tok->vocab_size = header[2];
    if (header[1] == 2) { tok->eot_token = header[3]; }
    tok->token_table = (char**)malloc_check(tok->vocab_size * sizeof(char*));
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        unsigned char len;
        fread_check(&len, sizeof(unsigned char), 1, f);
        tok->token_table[i] = (char*)malloc_check(len + 1);
        fread_check(tok->token_table[i], sizeof(char), len, f);
        tok->token_table[i][len] = '\0';
    }
    fclose(f);
    tok->init_ok = 1;
}

void tokenizer_print(Tokenizer* tok, int id) {
    if (!tok->init_ok) { printf("%d ", id); return; }
    if ((uint32_t)id >= tok->vocab_size) { return; }
    const char* s = tok->token_table[id];
    if (s[0] != '\0' && s[1] == '\0' && !(isprint((unsigned char)s[0]) || isspace((unsigned char)s[0]))) { return; }
    printf("%s", s);
}

void tokenizer_free(Tokenizer* tok) {
    if (tok->init_ok) {
        for (uint32_t i = 0; i < tok->vocab_size; i++) { free(tok->token_table[i]); }
        free(tok->token_table);
    }
}

// ----------------------------------------------------------------------------
// sampling

uint64_t sample_rng = 1337;
float random_f32(uint64_t* state) {
    *state ^= *state >> 12; *state ^= *state << 25; *state ^= *state >> 27;
    return ((*state * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

// sample from softmax(logits[:V] / temperature)
int sample_softmax(const float* logits, int V, float temperature, float coin) {
    float maxval = -FLT_MAX;
    for (int i = 0; i < V; i++) { maxval = fmaxf(maxval, logits[i] / temperature); }
    double sum = 0.0;
    for (int i = 0; i < V; i++) { sum += expf(logits[i] / temperature - maxval); }
    double cdf = 0.0;
    for (int i = 0; i < V; i++) {
        cdf += expf(logits[i] / temperature - maxval) / sum;
        if (coin < cdf) { return i; }
    }
    return V - 1;
}

// ----------------------------------------------------------------------------
// learning rate: linear warmup then cosine decay to min_lr (gpt.py get_lr)

float get_lr(int step, float max_lr, float min_lr, int warmup_iters, int lr_decay_iters) {
    if (step < warmup_iters) { return max_lr * (step + 1) / (warmup_iters + 1); }
    if (step > lr_decay_iters) { return min_lr; }
    float ratio = (float)(step - warmup_iters) / (lr_decay_iters - warmup_iters);
    float coeff = 0.5f * (1.0f + cosf(M_PI * ratio));
    return min_lr + coeff * (max_lr - min_lr);
}

// ----------------------------------------------------------------------------
// setup

void common_start() {
    int deviceIdx = 0;
    cudaCheck(cudaSetDevice(deviceIdx));
    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, deviceIdx));
    cuda_num_SMs = prop.multiProcessorCount;
    cublasCheck(cublasCreate(&cublas_handle));
    // TF32 on Ampere+ (same as torch.set_float32_matmul_precision('high')); plain fp32 otherwise
    int tf32 = prop.major >= 8;
    cublasCheck(cublasSetMathMode(cublas_handle, tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    printf("device: %s | SMs %d | TF32 %s\n", prop.name, cuda_num_SMs, tf32 ? "on" : "off");
}

void common_free() {
    cublasCheck(cublasDestroy(cublas_handle));
}

// model sizes: d12..d48 from gpt.py, d4/d6 small enough for a 4GB GPU
int config_from_descriptor(GPTConfig* c, const char* d) {
    c->max_seq_len = 1024;
    c->vocab_size = 50257;
    c->padded_vocab_size = 50304;
    c->num_kv_heads = 2;
    c->sliding_window = c->max_seq_len / 4; // gpt.py default: max_seq_len // 4
    if (strcmp(d, "d4") == 0)       { c->num_layers = 4;  c->num_heads = 6;  c->channels = 384; }
    else if (strcmp(d, "d6") == 0)  { c->num_layers = 6;  c->num_heads = 6;  c->channels = 384; }
    else if (strcmp(d, "d12") == 0) { c->num_layers = 12; c->num_heads = 12; c->channels = 768; }
    else if (strcmp(d, "d24") == 0) { c->num_layers = 24; c->num_heads = 16; c->channels = 1024; }
    else if (strcmp(d, "d36") == 0) { c->num_layers = 36; c->num_heads = 20; c->channels = 1280; }
    else if (strcmp(d, "d48") == 0) { c->num_layers = 48; c->num_heads = 25; c->channels = 1600; c->num_kv_heads = 5; }
    else { return 0; }
    c->intermediate = 4 * c->channels;
    return 1;
}

// ----------------------------------------------------------------------------
// main training loop
#ifndef TESTING

void error_usage() {
    fprintf(stderr, "Usage:   ./gpt [options]\n");
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  -i <string> train data filename pattern (default = dev/data/tinyshakespeare/tiny_shakespeare_train.bin)\n");
    fprintf(stderr, "  -j <string> val data filename pattern (default = dev/data/tinyshakespeare/tiny_shakespeare_val.bin)\n");
    fprintf(stderr, "  -e <string> model: checkpoint .bin to load, or d4|d6|d12|d24|d36|d48 for random init (default = d6)\n");
    fprintf(stderr, "  -o <string> output dir for logs and checkpoints (default = none)\n");
    fprintf(stderr, "  -b <int>    micro batch size B (default = 4)\n");
    fprintf(stderr, "  -t <int>    sequence length T (default = 512)\n");
    fprintf(stderr, "  -d <int>    total batch size in tokens, multiple of B*T (default = B*T, no accumulation)\n");
    fprintf(stderr, "  -l <float>  max learning rate (default = 6e-4)\n");
    fprintf(stderr, "  -q <float>  min learning rate (default = 6e-5)\n");
    fprintf(stderr, "  -u <int>    warmup steps (default = 0)\n");
    fprintf(stderr, "  -c <float>  weight decay (default = 0.1)\n");
    fprintf(stderr, "  -g <float>  grad clip norm (default = 1.0)\n");
    fprintf(stderr, "  -x <int>    max steps (default = 100)\n");
    fprintf(stderr, "  -v <int>    val loss every N steps (default = 20)\n");
    fprintf(stderr, "  -m <int>    val max steps (default = 20)\n");
    fprintf(stderr, "  -s <int>    sample every N steps (default = 50)\n");
    fprintf(stderr, "  -n <int>    generation length (default = 64)\n");
    fprintf(stderr, "  -k <int>    checkpoint every N steps, needs -o (default = 0, off)\n");
    fprintf(stderr, "  -y <int>    resume from the latest checkpoint in -o (default = 0)\n");
    fprintf(stderr, "  -f <int>    overfit a single batch (default = 0)\n");
    exit(EXIT_FAILURE);
}

int main(int argc, char* argv[]) {
    const char* train_pattern = "dev/data/tinyshakespeare/tiny_shakespeare_train.bin";
    const char* val_pattern = "dev/data/tinyshakespeare/tiny_shakespeare_val.bin";
    const char* model_arg = "d6";
    const char* output_dir = NULL;
    int B = 4;
    int T = 512;
    int total_batch_size = -1;
    float max_lr = 6e-4f;
    float min_lr = 6e-5f;
    int warmup = 0;
    float weight_decay = 0.1f;
    float grad_clip = 1.0f;
    int max_steps = 100;
    int val_every = 20;
    int val_max_steps = 20;
    int sample_every = 50;
    int gen_T = 64;
    int checkpoint_every = 0;
    int resume = 0;
    int overfit = 0;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc || argv[i][0] != '-' || strlen(argv[i]) != 2) { error_usage(); }
        char o = argv[i][1];
        const char* v = argv[i + 1];
        if (o == 'i') { train_pattern = v; }
        else if (o == 'j') { val_pattern = v; }
        else if (o == 'e') { model_arg = v; }
        else if (o == 'o') { output_dir = v; }
        else if (o == 'b') { B = atoi(v); }
        else if (o == 't') { T = atoi(v); }
        else if (o == 'd') { total_batch_size = atoi(v); }
        else if (o == 'l') { max_lr = atof(v); }
        else if (o == 'q') { min_lr = atof(v); }
        else if (o == 'u') { warmup = atoi(v); }
        else if (o == 'c') { weight_decay = atof(v); }
        else if (o == 'g') { grad_clip = atof(v); }
        else if (o == 'x') { max_steps = atoi(v); }
        else if (o == 'v') { val_every = atoi(v); }
        else if (o == 'm') { val_max_steps = atoi(v); }
        else if (o == 's') { sample_every = atoi(v); }
        else if (o == 'n') { gen_T = atoi(v); }
        else if (o == 'k') { checkpoint_every = atoi(v); }
        else if (o == 'y') { resume = atoi(v); }
        else if (o == 'f') { overfit = atoi(v); }
        else { error_usage(); }
    }
    if (total_batch_size == -1) { total_batch_size = B * T; }
    if (total_batch_size % (B * T) != 0) { printf("total batch size must be a multiple of B*T\n"); exit(EXIT_FAILURE); }
    int grad_accum_steps = total_batch_size / (B * T);

    common_start();

    GPT model;
    GPTConfig cfg;
    if (config_from_descriptor(&cfg, model_arg)) {
        gpt_build_from_random(&model, cfg);
    } else {
        gpt_build_from_checkpoint(&model, model_arg);
    }
    GPTConfig c = model.config;
    if (T > c.max_seq_len) { printf("T must be <= %d\n", c.max_seq_len); exit(EXIT_FAILURE); }
    printf("+-----------------------+----------------------------------------------------+\n");
    printf("| model                 | %-50s |\n", model_arg);
    printf("| max_seq_len           | %-50d |\n", c.max_seq_len);
    printf("| vocab_size (padded)   | %d (%d)%-*s |\n", c.vocab_size, c.padded_vocab_size, 37, "");
    printf("| num_layers            | %-50d |\n", c.num_layers);
    printf("| num_heads / kv heads  | %d / %-46d |\n", c.num_heads, c.num_kv_heads);
    printf("| channels / mlp hidden | %d / %-46d |\n", c.channels, c.intermediate);
    printf("| sliding_window        | %-50d |\n", c.sliding_window);
    printf("| num_parameters        | %-50zu |\n", model.num_parameters);
    printf("| B / T / grad accum    | %d / %d / %-41d |\n", B, T, grad_accum_steps);
    printf("+-----------------------+----------------------------------------------------+\n");

    DataLoader train_loader, val_loader;
    dataloader_init(&train_loader, train_pattern, B, T);
    int have_val = 0;
    glob_t val_glob;
    if (glob(val_pattern, 0, NULL, &val_glob) == 0 && val_glob.gl_pathc > 0) {
        dataloader_init(&val_loader, val_pattern, B, T);
        have_val = 1;
    }
    globfree(&val_glob);

    Tokenizer tokenizer;
    tokenizer_init(&tokenizer, "gpt2_tokenizer.bin");

    FILE* logfile = NULL;
    if (output_dir != NULL) {
        mkdir(output_dir, 0755);
        char path[1024];
        snprintf(path, sizeof(path), "%s/main.log", output_dir);
        logfile = fopen_check(path, resume ? "a" : "w");
    }

    int start_step = 0;
    if (resume) {
        if (output_dir == NULL) { printf("-y needs -o\n"); exit(EXIT_FAILURE); }
        char mpath[1024], spath[1024];
        snprintf(mpath, sizeof(mpath), "%s/model_latest.bin", output_dir);
        snprintf(spath, sizeof(spath), "%s/state_latest.bin", output_dir);
        gpt_free(&model);
        gpt_build_from_checkpoint(&model, mpath);
        size_t pos;
        int shard;
        gpt_load_state(&model, spath, &start_step, &pos, &shard);
        if (shard != train_loader.current_shard) { dataloader_load_shard(&train_loader, shard); }
        train_loader.current_position = pos;
        printf("resumed from step %d\n", start_step);
    }

    int* gen_tokens = (int*)malloc_check(B * T * sizeof(int));
    float* cpu_logits = (float*)malloc_check(c.padded_vocab_size * sizeof(float));
    double total_ms = 0.0;
    int timed_steps = 0;

    for (int step = start_step; step <= max_steps; step++) {
        int last_step = step == max_steps;

        if (have_val && val_every > 0 && (step % val_every == 0 || last_step)) {
            float val_loss = 0.0f;
            dataloader_reset(&val_loader);
            for (int i = 0; i < val_max_steps; i++) {
                dataloader_next_batch(&val_loader);
                gpt_forward(&model, val_loader.inputs, val_loader.targets, B, T);
                val_loss += model.mean_loss;
            }
            val_loss /= val_max_steps;
            printf("val loss %f\n", val_loss);
            if (logfile) { fprintf(logfile, "s:%d tel:%f\n", step, val_loss); fflush(logfile); }
        }

        if (sample_every > 0 && (step % sample_every == 0 || last_step) && step > 0) {
            // no KV cache: rerun the full prefix each token (llm.c style); only the first row is used
            for (int i = 0; i < B * T; i++) { gen_tokens[i] = tokenizer.eot_token; }
            int n = gen_T < T ? gen_T : T;
            printf("generating:\n---\n");
            for (int t = 1; t < n; t++) {
                gpt_forward(&model, gen_tokens, NULL, B, T);
                cudaCheck(cudaMemcpy(cpu_logits, model.acts.output + (size_t)(t - 1) * c.padded_vocab_size,
                                     c.padded_vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
                int next = sample_softmax(cpu_logits, c.vocab_size, 1.0f, random_f32(&sample_rng));
                gen_tokens[t] = next;
                tokenizer_print(&tokenizer, next);
                fflush(stdout);
            }
            printf("\n---\n");
        }

        if (checkpoint_every > 0 && output_dir != NULL && step > start_step && (step % checkpoint_every == 0 || last_step)) {
            char mpath[1024], spath[1024];
            snprintf(mpath, sizeof(mpath), "%s/model_latest.bin", output_dir);
            snprintf(spath, sizeof(spath), "%s/state_latest.bin", output_dir);
            gpt_save(&model, mpath);
            gpt_save_state(&model, spath, step, train_loader.current_position, train_loader.current_shard);
            printf("saved checkpoint at step %d\n", step);
        }

        if (last_step) { break; }

        // training step: grad accumulation over micro-batches
        cudaEvent_t start, stop;
        cudaCheck(cudaEventCreate(&start));
        cudaCheck(cudaEventCreate(&stop));
        cudaCheck(cudaEventRecord(start));
        if (overfit) { dataloader_reset(&train_loader); }
        gpt_zero_grad(&model);
        float lossf = 0.0f;
        for (int micro = 0; micro < grad_accum_steps; micro++) {
            dataloader_next_batch(&train_loader);
            gpt_forward(&model, train_loader.inputs, train_loader.targets, B, T);
            lossf += model.mean_loss / grad_accum_steps;
            gpt_backward(&model, 1.0f / grad_accum_steps);
        }
        float norm = gpt_grad_norm(&model);
        float clip_scale = (grad_clip > 0.0f && norm > grad_clip) ? grad_clip / (norm + 1e-6f) : 1.0f; // clip_grad_norm_
        float lr = get_lr(step, max_lr, min_lr, warmup, max_steps);
        gpt_update(&model, lr, 0.9f, 0.95f, 1e-8f, weight_decay, clip_scale, step + 1);
        cudaCheck(cudaEventRecord(stop));
        cudaCheck(cudaEventSynchronize(stop));
        float ms;
        cudaCheck(cudaEventElapsedTime(&ms, start, stop));
        cudaCheck(cudaEventDestroy(start));
        cudaCheck(cudaEventDestroy(stop));
        if (step > start_step) { total_ms += ms; timed_steps++; } // skip the first (allocation) step
        float tok_per_s = (float)total_batch_size / (ms / 1000.0f);
        printf("step %4d/%d | train loss %f | norm %.4f | lr %.2e | %.2f ms | %.0f tok/s\n",
               step + 1, max_steps, lossf, norm, lr, ms, tok_per_s);
        if (logfile) { fprintf(logfile, "s:%d trl:%f\n", step, lossf); fflush(logfile); }
    }
    if (timed_steps > 0) { printf("average step time: %.3f ms\n", total_ms / timed_steps); }

    dataloader_free(&train_loader);
    if (have_val) { dataloader_free(&val_loader); }
    tokenizer_free(&tokenizer);
    if (logfile) { fclose(logfile); }
    free(gen_tokens);
    free(cpu_logits);
    gpt_free(&model);
    common_free();
    return 0;
}
#endif
