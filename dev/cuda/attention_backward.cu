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

void attention_forward_cpu(float* out, float* att, const float* inp, int B, int T, int C, int NH) {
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
// kernel launchers

// scratch buffers: qkvr (3*B*T*C), dout_p (B*T*C), dqkvr (3*B*T*C), datt, dpreatt (B*NH*T*T)
struct Scratch {
    float* qkvr;
    float* dout_p;
    float* dqkvr;
    float* datt;
    float* dpreatt;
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

    // layout changes shared by all versions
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

    attention_forward_cpu(out, att, inp, B, T, C, NH);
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
    cudaCheck(cudaMemcpy(d_inp, inp, 3 * n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_dout, dout, n * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_att, att, att_size * sizeof(float), cudaMemcpyHostToDevice));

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

    free(inp); free(dout); free(out); free(att); free(dinp);
    cudaCheck(cudaFree(d_inp)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_att)); cudaCheck(cudaFree(d_dinp));
    cudaCheck(cudaFree(s.qkvr)); cudaCheck(cudaFree(s.dout_p)); cudaCheck(cudaFree(s.dqkvr));
    cudaCheck(cudaFree(s.datt)); cudaCheck(cudaFree(s.dpreatt));
    return 0;
}
