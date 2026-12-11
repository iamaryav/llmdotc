/*
Kernels for grouped-query attention forward with a causal sliding window (gpt.py CausalSelfAttention).
qkv (B,T,(NH + 2*NKV)*HS) packed [q: NH heads | k: NKV heads | v: NKV heads], RoPE + QK-norm already applied
query head h reads kv head h / G, G = NH / NKV (same as k.repeat_interleave(G, dim=1))
key t2 is visible to query t iff t2 <= t and t - t2 < W (window)
out (B,T,NH*HS), lse (B,NH,T) = logsumexp of the scaled scores (all flash backward needs)

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt gqa_attention_forward.cu -o gqa_attention_forward

version 1 is naive: thread per (b,h,t) query row, writes the full att matrix
OMP_NUM_THREADS=8 ./gqa_attention_forward 1

version 2 is flash attention: 64 queries per block, K/V tiles in smem, only tiles inside the window, no (T,T) matrix
OMP_NUM_THREADS=8 ./gqa_attention_forward 2

version 3 is cuBLAS: the G query heads sharing a kv head are one (G*T, HS) matrix, so one batched gemm per kv head
OMP_NUM_THREADS=8 ./gqa_attention_forward 3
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
                int t_lo = (t - W + 1 > 0) ? t - W + 1 : 0; // first visible key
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

// ----------------------------------------------------------------------------
// GPU kernels

// v1: thread per query row, same loops as the CPU
__global__ void gqa_attention_forward_kernel1(float* out, float* att, float* lse, const float* qkv,
                                              int B, int T, int NH, int NKV, int HS, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (b,h,t)
    if (idx >= B * NH * T) return;
    int t = idx % T;
    int h = (idx / T) % NH;
    int b = idx / (T * NH);
    int kvh = h / (NH / NKV);
    int row = (NH + 2 * NKV) * HS;
    float scale = rsqrtf((float)HS);
    const float* q = qkv + ((size_t)b * T + t) * row + h * HS;
    float* att_row = att + (size_t)idx * T;
    int t_lo = max(0, t - W + 1);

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
    float inv = 1.0f / sum;
    for (int t2 = t_lo; t2 <= t; t2++) { att_row[t2] *= inv; }
    lse[idx] = maxval + logf(sum);
    float* o = out + ((size_t)b * T + t) * NH * HS + h * HS;
    for (int d = 0; d < HS; d++) {
        float acc = 0.0f;
        for (int t2 = t_lo; t2 <= t; t2++) {
            acc += att_row[t2] * qkv[((size_t)b * T + t2) * row + (NH + NKV + kvh) * HS + d];
        }
        o[d] = acc;
    }
}

// v2: flash attention. block = FA_BR queries of one (b,h), thread per query; q and output acc in registers
#define FA_BR 64
#define FA_BC 64
#define FA_HS 64
__global__ void gqa_attention_forward_kernel2(float* out, float* lse, const float* qkv,
                                              int B, int T, int NH, int NKV, int W) {
    __shared__ float k_s[FA_BC][FA_HS];
    __shared__ float v_s[FA_BC][FA_HS];
    int bh = blockIdx.y;
    int b = bh / NH;
    int h = bh % NH;
    int kvh = h / (NH / NKV);
    int row = (NH + 2 * NKV) * FA_HS;
    int q_start = blockIdx.x * FA_BR;
    int t = q_start + threadIdx.x;
    const float* base = qkv + (size_t)b * T * row;
    float scale = rsqrtf((float)FA_HS);

    float q[FA_HS];
    float o[FA_HS];
    for (int d = 0; d < FA_HS; d++) {
        q[d] = (t < T) ? base[(size_t)t * row + h * FA_HS + d] * scale : 0.0f;
        o[d] = 0.0f;
    }
    float m = -FLT_MAX;
    float l = 0.0f;

    // key range any query in this block can see: [q_start - W + 1, q_start + FA_BR - 1]
    int k_first = max(0, q_start - W + 1);
    int k_begin = (k_first / FA_BC) * FA_BC; // tile aligned
    int k_end = min(T, q_start + FA_BR);
    for (int k_start = k_begin; k_start < k_end; k_start += FA_BC) {
        for (int r = 0; r < FA_BC; r++) {
            int t2 = k_start + r;
            bool ok = t2 < T;
            k_s[r][threadIdx.x] = ok ? base[(size_t)t2 * row + (NH + kvh) * FA_HS + threadIdx.x] : 0.0f;
            v_s[r][threadIdx.x] = ok ? base[(size_t)t2 * row + (NH + NKV + kvh) * FA_HS + threadIdx.x] : 0.0f;
        }
        __syncthreads();
        if (t < T) {
            int j_lo = max(0, t - W + 1 - k_start);  // window start inside this tile
            int j_hi = min(FA_BC, t - k_start + 1);  // causal end inside this tile
            for (int j = j_lo; j < j_hi; j++) {
                float s = 0.0f;
                for (int d = 0; d < FA_HS; d++) { s += q[d] * k_s[j][d]; }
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
        float* out_bt = out + ((size_t)b * T + t) * NH * FA_HS + h * FA_HS;
        float inv_l = 1.0f / l;
        for (int d = 0; d < FA_HS; d++) { out_bt[d] = o[d] * inv_l; }
        lse[(size_t)bh * T + t] = m + logf(l);
    }
}

// v3 helpers: packed qkv -> q (B,NH,T,HS), k,v (B,NKV,T,HS)
__global__ void gqa_permute_kernel(float* q, float* k, float* v, const float* qkv, int B, int T, int NH, int NKV, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // over (b, t, head in NH+2NKV, d) = packed order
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

// (B,NH,T,HS) -> (B,T,NH*HS)
__global__ void gqa_unpermute_kernel(float* out, const float* inp, int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * HS) return;
    int d = idx % HS;
    int t = (idx / HS) % T;
    int h = (idx / (HS * T)) % NH;
    int b = idx / (HS * T * NH);
    out[((size_t)b * T + t) * NH * HS + h * HS + d] = inp[idx];
}

// v3 softmax: warp per row of (B,NH,T); only keys in [t-W+1, t]; writes att and lse
__global__ void window_softmax_kernel(float* att, float* lse, const float* preatt, int N, int T, int W) {
    int lane = threadIdx.x % 32;
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= N) return;
    int t = r % T;
    int t_lo = max(0, t - W + 1);
    const float* x = preatt + (size_t)r * T;
    float* y = att + (size_t)r * T;
    float maxval = -FLT_MAX;
    float sum = 0.0f;
    for (int i = t_lo + lane; i <= t; i += 32) {
        float m_new = fmaxf(maxval, x[i]);
        sum = sum * expf(maxval - m_new) + expf(x[i] - m_new);
        maxval = m_new;
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        float m_o = __shfl_xor_sync(0xFFFFFFFF, maxval, offset);
        float s_o = __shfl_xor_sync(0xFFFFFFFF, sum, offset);
        float m_new = fmaxf(maxval, m_o);
        sum = sum * expf(maxval - m_new) + s_o * expf(m_o - m_new);
        maxval = m_new;
    }
    float inv = 1.0f / sum;
    for (int i = lane; i < T; i += 32) {
        y[i] = (i >= t_lo && i <= t) ? expf(x[i] - maxval) * inv : 0.0f; // zeros: cuBLAS reads the full row
    }
    if (lane == 0) { lse[r] = maxval + logf(sum); }
}

// ----------------------------------------------------------------------------
// kernel launchers

struct Buffers {
    float* att;     // (B,NH,T,T), versions 1 and 3
    float* preatt;  // (B,NH,T,T), version 3
    float* q;       // (B,NH,T,HS)
    float* k;       // (B,NKV,T,HS)
    float* v;       // (B,NKV,T,HS)
    float* vaccum;  // (B,NH,T,HS)
};

void gqa_attention_forward(int kernel_num, float* out, float* lse, Buffers bufs, const float* qkv,
                           int B, int T, int NH, int NKV, int HS, int W, int block_size) {
    int G = NH / NKV;
    switch (kernel_num) {
        case 1:
            gqa_attention_forward_kernel1<<<ceil_div(B * NH * T, block_size), block_size>>>(out, bufs.att, lse, qkv, B, T, NH, NKV, HS, W);
            cudaCheck(cudaGetLastError());
            break;
        case 2: {
            // block_size unused: block is FA_BR threads
            assert(HS == FA_HS);
            dim3 grid(ceil_div(T, FA_BR), B * NH);
            gqa_attention_forward_kernel2<<<grid, FA_BR>>>(out, lse, qkv, B, T, NH, NKV, W);
            cudaCheck(cudaGetLastError());
            break;
        }
        case 3: {
            int total = B * T * (NH + 2 * NKV) * HS;
            gqa_permute_kernel<<<ceil_div(total, block_size), block_size>>>(bufs.q, bufs.k, bufs.v, qkv, B, T, NH, NKV, HS);
            cudaCheck(cudaGetLastError());
            const float scale = 1.0f / sqrtf(HS);
            const float one = 1.0f;
            const float zero = 0.0f;
            // per (b, kv head): scores (G*T, T) = Q_group (G*T, HS) @ K^T; col-major: scores^T = K Q^T
            cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, T, G * T, HS,
                                                  &scale, bufs.k, HS, (long long)T * HS,
                                                  bufs.q, HS, (long long)G * T * HS,
                                                  &zero, bufs.preatt, T, (long long)G * T * T, B * NKV));
            window_softmax_kernel<<<ceil_div(B * NH * T * 32, block_size), block_size>>>(bufs.att, lse, bufs.preatt, B * NH * T, T, W);
            cudaCheck(cudaGetLastError());
            // vaccum (G*T, HS) = att (G*T, T) @ V (T, HS); col-major: vaccum^T = V^T att^T
            cublasCheck(cublasSgemmStridedBatched(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, HS, G * T, T,
                                                  &one, bufs.v, HS, (long long)T * HS,
                                                  bufs.att, T, (long long)G * T * T,
                                                  &zero, bufs.vaccum, HS, (long long)G * T * HS, B * NKV));
            gqa_unpermute_kernel<<<ceil_div(B * NH * T * HS, block_size), block_size>>>(out, bufs.vaccum, B, T, NH, HS);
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
    int NKV = 2;   // GPTConfig.num_kv_heads -> G = 6 query heads per kv head
    int HS = 64;
    int W = 512;   // GPTConfig.sliding_window (= 2048 // 4)
    size_t qkv_size = (size_t)B * T * (NH + 2 * NKV) * HS;
    size_t out_size = (size_t)B * T * NH * HS;
    size_t att_size = (size_t)B * NH * T * T;

    float* qkv = make_random_float(qkv_size);
    float* out = (float*)malloc(out_size * sizeof(float));
    float* att = (float*)malloc(att_size * sizeof(float));
    float* lse = (float*)malloc((size_t)B * NH * T * sizeof(float));
    gqa_attention_forward_cpu(out, att, lse, qkv, B, T, NH, NKV, HS, W);

    float *d_qkv, *d_out, *d_lse;
    Buffers bufs;
    cudaCheck(cudaMalloc(&d_qkv, qkv_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_out, out_size * sizeof(float)));
    cudaCheck(cudaMalloc(&d_lse, (size_t)B * NH * T * sizeof(float)));
    cudaCheck(cudaMalloc(&bufs.att, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&bufs.preatt, att_size * sizeof(float)));
    cudaCheck(cudaMalloc(&bufs.q, out_size * sizeof(float)));
    cudaCheck(cudaMalloc(&bufs.k, (size_t)B * NKV * T * HS * sizeof(float)));
    cudaCheck(cudaMalloc(&bufs.v, (size_t)B * NKV * T * HS * sizeof(float)));
    cudaCheck(cudaMalloc(&bufs.vaccum, out_size * sizeof(float)));
    cudaCheck(cudaMemcpy(d_qkv, qkv, qkv_size * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        gqa_attention_forward(kernel_num, d_out, d_lse, bufs, d_qkv, B, T, NH, NKV, HS, W, block_size);
        if (kernel_num != 2) {
            validate_result(bufs.att, att, "att", att_size, 1e-5f);
        }
        validate_result(d_out, out, "out", out_size, 1e-4f);
        validate_result(d_lse, lse, "lse", (size_t)B * NH * T, 1e-4f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        float elapsed_time = benchmark_kernel(10, gqa_attention_forward, kernel_num, d_out, d_lse, bufs, d_qkv,
                                              B, T, NH, NKV, HS, W, block_size);
        printf("block_size %4d | time %.4f ms\n", block_size, elapsed_time);
    }

    free(qkv); free(out); free(att); free(lse);
    cudaCheck(cudaFree(d_qkv)); cudaCheck(cudaFree(d_out)); cudaCheck(cudaFree(d_lse));
    cudaCheck(cudaFree(bufs.att)); cudaCheck(cudaFree(bufs.preatt)); cudaCheck(cudaFree(bufs.q));
    cudaCheck(cudaFree(bufs.k)); cudaCheck(cudaFree(bufs.v)); cudaCheck(cudaFree(bufs.vaccum));
    return 0;
}
