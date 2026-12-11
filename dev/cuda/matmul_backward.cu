/*
Kernels for matmul backward pass. Forward was out = inp @ weight^T + bias, so:
dinp    (B,T,C)  += dout @ weight         (BT,OC) x (OC,C)
dweight (OC,C)   += dout^T @ inp          (OC,BT) x (BT,C)
dbias   (OC)     += sum over BT of dout

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt matmul_backward.cu -o matmul_backward

version 1 is naive: thread per dinp element, thread per dweight element, thread per dbias channel
OMP_NUM_THREADS=8 ./matmul_backward 1

version 2 uses cuBLAS sgemm (beta=1 accumulates) for dinp/dweight, coalesced split-row kernel for dbias
OMP_NUM_THREADS=8 ./matmul_backward 2

version 3 uses cuBLASLt for dweight with the bias gradient fused into the epilogue (BGRADB)
OMP_NUM_THREADS=8 ./matmul_backward 3

version 4 uses a hand-written register-blocked gemm (64x64 tiles, 4x4 per thread) for both products
OMP_NUM_THREADS=8 ./matmul_backward 4
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <omp.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void matmul_backward_cpu(float* dinp, float* dweight, float* dbias,
                         const float* dout, const float* inp, const float* weight,
                         int B, int T, int C, int OC) {
    int BT = B * T;
    // dinp: rows independent -> parallel over bt
    #pragma omp parallel for
    for (int bt = 0; bt < BT; bt++) {
        const float* dout_bt = dout + bt * OC;
        float* dinp_bt = dinp + bt * C;
        for (int o = 0; o < OC; o++) {
            const float* wrow = weight + o * C;
            float d = dout_bt[o];
            for (int i = 0; i < C; i++) {
                dinp_bt[i] += wrow[i] * d;
            }
        }
    }
    // dweight/dbias: rows of dweight independent -> parallel over o
    #pragma omp parallel for
    for (int o = 0; o < OC; o++) {
        float* dwrow = dweight + o * C;
        double db = 0.0;
        for (int bt = 0; bt < BT; bt++) {
            const float* inp_bt = inp + bt * C;
            float d = dout[bt * OC + o];
            db += d;
            for (int i = 0; i < C; i++) {
                dwrow[i] += inp_bt[i] * d;
            }
        }
        if (dbias != NULL) { dbias[o] += db; }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// naive dinp: thread per dinp[bt][i], x -> i so weight reads and dinp writes are coalesced
__global__ void matmul_backward_dinp_kernel1(float* dinp, const float* dout, const float* weight, int BT, int C, int OC) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (i >= C) return;
    float sum = 0.0f;
    for (int o = 0; o < OC; o++) {
        sum += dout[bt * OC + o] * weight[o * C + i]; // dout value is a broadcast across the warp
    }
    dinp[bt * C + i] += sum;
}

// naive dweight: thread per dweight[o][i], x -> i so inp reads and dweight writes are coalesced
__global__ void matmul_backward_dweight_kernel1(float* dweight, const float* dout, const float* inp, int BT, int C, int OC) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int o = blockIdx.y;
    if (i >= C) return;
    float sum = 0.0f;
    for (int bt = 0; bt < BT; bt++) {
        sum += dout[bt * OC + o] * inp[bt * C + i];
    }
    dweight[o * C + i] += sum;
}

// naive dbias: thread per channel loops over rows (coalesced across threads)
__global__ void matmul_backward_dbias_kernel1(float* dbias, const float* dout, int BT, int OC) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= OC) return;
    float sum = 0.0f;
    for (int bt = 0; bt < BT; bt++) {
        sum += dout[bt * OC + o];
    }
    dbias[o] += sum;
}

// dbias part 1: grid (OC/32, slices), lane -> channel, warps split rows, partials to scratch[slice][OC]
__global__ void dbias_partial_kernel(float* scratch, const float* dout, int BT, int OC) {
    extern __shared__ float smem[]; // [num_warps][32]
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int num_warps = blockDim.x / 32;
    int o = blockIdx.x * 32 + lane_id;
    int rows = ceil_div(BT, (int)gridDim.y);
    int start = blockIdx.y * rows;
    int end = min(BT, start + rows);
    float sum = 0.0f;
    if (o < OC) {
        for (int bt = start + warp_id; bt < end; bt += num_warps) {
            sum += dout[bt * OC + o];
        }
    }
    smem[warp_id * 32 + lane_id] = sum;
    __syncthreads();
    if (warp_id == 0 && o < OC) {
        float total = 0.0f;
        for (int w = 0; w < num_warps; w++) { total += smem[w * 32 + lane_id]; }
        scratch[blockIdx.y * OC + o] = total;
    }
}

// dbias part 2 / generic: dst[o] += sum over slices of src[slice][o], fixed order
__global__ void add_reduce_kernel(float* dst, const float* src, int num_slices, int OC) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= OC) return;
    float sum = 0.0f;
    for (int s = 0; s < num_slices; s++) { sum += src[s * OC + o]; }
    dst[o] += sum;
}

// generic register-blocked gemm: Cm[m][n] += sum_k A[m][k] * Bm[k][n], arbitrary strides on A and B
// A[m][k] = A[m*sam + k*sak], Bm[k][n] = Bm[k*sbk + n*sbn], Cm row-major (M,N)
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
__global__ void gemm_accumulate_kernel(float* Cm, const float* A, const float* Bm,
                                       int M, int N, int K,
                                       int sam, int sak, int sbk, int sbn) {
    __shared__ float a_s[BK][BM];
    __shared__ float b_s[BK][BN];
    int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0..255
    int m0 = blockIdx.y * BM;
    int n0 = blockIdx.x * BN;
    float acc[TM][TN] = {0.0f};
    float reg_a[TM];
    float reg_b[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = 0; i < (BM * BK) / 256; i++) {
            int idx = tid + i * 256;
            // put the unit-stride dimension on the fast thread index -> coalesced global loads
            int m, k;
            if (sak == 1) { m = idx / BK; k = idx % BK; } else { k = idx / BM; m = idx % BM; }
            a_s[k][m] = A[(size_t)(m0 + m) * sam + (size_t)(k0 + k) * sak];
            int n, kb;
            if (sbn == 1) { kb = idx / BN; n = idx % BN; } else { n = idx / BK; kb = idx % BK; }
            b_s[kb][n] = Bm[(size_t)(k0 + kb) * sbk + (size_t)(n0 + n) * sbn];
        }
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            for (int i = 0; i < TM; i++) { reg_a[i] = a_s[k][threadIdx.y * TM + i]; }
            for (int j = 0; j < TN; j++) { reg_b[j] = b_s[k][threadIdx.x * TN + j]; }
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    acc[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; i++) {
        int m = m0 + threadIdx.y * TM + i;
        for (int j = 0; j < TN; j++) {
            int n = n0 + threadIdx.x * TN + j;
            Cm[(size_t)m * N + n] += acc[i][j]; // accumulate, grads are +=
        }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

#define DBIAS_SLICES 32 // scratch must hold DBIAS_SLICES * OC floats

void matmul_backward1(float* dinp, float* dweight, float* dbias, float* scratch,
                      const float* dout, const float* inp, const float* weight,
                      int B, int T, int C, int OC, int block_size) {
    int BT = B * T;
    matmul_backward_dinp_kernel1<<<dim3(ceil_div(C, block_size), BT), block_size>>>(dinp, dout, weight, BT, C, OC);
    cudaCheck(cudaGetLastError());
    matmul_backward_dweight_kernel1<<<dim3(ceil_div(C, block_size), OC), block_size>>>(dweight, dout, inp, BT, C, OC);
    cudaCheck(cudaGetLastError());
    if (dbias != NULL) {
        matmul_backward_dbias_kernel1<<<ceil_div(OC, block_size), block_size>>>(dbias, dout, BT, OC);
        cudaCheck(cudaGetLastError());
    }
}

void matmul_backward2(float* dinp, float* dweight, float* dbias, float* scratch,
                      const float* dout, const float* inp, const float* weight,
                      int B, int T, int C, int OC, int block_size) {
    int BT = B * T;
    const float one = 1.0f; // alpha = 1, beta = 1 -> accumulate into existing grads
    // dinp row-major (BT,C) = col-major (C,BT) = W^T-view: weight row-major (OC,C) is col-major (C,OC), OP_N
    //   times dout row-major (BT,OC) = col-major (OC,BT), OP_N  =>  (C,OC) x (OC,BT)
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, C, BT, OC,
                            &one, weight, C, dout, OC, &one, dinp, C));
    // dweight row-major (OC,C) = col-major (C,OC) = inp col-major (C,BT), OP_N  x  dout col-major (OC,BT), OP_T
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, C, OC, BT,
                            &one, inp, C, dout, OC, &one, dweight, C));
    if (dbias != NULL) {
        assert(block_size % 32 == 0);
        dim3 grid(ceil_div(OC, 32), DBIAS_SLICES);
        dbias_partial_kernel<<<grid, block_size, block_size * sizeof(float)>>>(scratch, dout, BT, OC);
        cudaCheck(cudaGetLastError());
        add_reduce_kernel<<<ceil_div(OC, 256), 256>>>(dbias, scratch, DBIAS_SLICES, OC);
        cudaCheck(cudaGetLastError());
    }
}

// cuBLASLt dweight gemm with BGRADB epilogue: bias grad = reduction of the B operand (dout) over K (=BT)
// returns 0 if no algorithm supports it (e.g. some fp32 configs), caller then falls back
int matmul_backward_dweight_lt(float* dweight, float* dbias_out, const float* dout, const float* inp, int BT, int C, int OC) {
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulPreference_t pref;
    cublasLtMatrixLayout_t a_layout, b_layout, d_layout;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BGRADB;

    cublasCheck(cublasLtMatmulDescCreate(&desc, cublas_compute_type, CUDA_R_32F));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_t, sizeof(op_t)));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dbias_out, sizeof(dbias_out)));
    // same col-major view as the cuBLAS dweight call
    cublasCheck(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_32F, C, BT, C));    // inp
    cublasCheck(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_32F, OC, BT, OC));  // dout, transposed by op
    cublasCheck(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_32F, C, OC, C));    // dweight
    cublasCheck(cublasLtMatmulPreferenceCreate(&pref));
    cublasCheck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &cublaslt_workspace_size, sizeof(cublaslt_workspace_size)));
    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(cublaslt_handle, desc, a_layout, b_layout, d_layout, d_layout,
                                   pref, 1, &heuristic, &returned);
    if (returned > 0) {
        const float one = 1.0f;
        cublasCheck(cublasLtMatmul(cublaslt_handle, desc, &one, inp, a_layout, dout, b_layout, &one,
                                   dweight, d_layout, dweight, d_layout, &heuristic.algo,
                                   cublaslt_workspace, cublaslt_workspace_size, 0));
    }
    cublasCheck(cublasLtMatmulPreferenceDestroy(pref));
    cublasCheck(cublasLtMatmulDescDestroy(desc));
    cublasCheck(cublasLtMatrixLayoutDestroy(a_layout));
    cublasCheck(cublasLtMatrixLayoutDestroy(b_layout));
    cublasCheck(cublasLtMatrixLayoutDestroy(d_layout));
    return returned;
}

void matmul_backward3(float* dinp, float* dweight, float* dbias, float* scratch,
                      const float* dout, const float* inp, const float* weight,
                      int B, int T, int C, int OC, int block_size) {
    int BT = B * T;
    const float one = 1.0f;
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N, C, BT, OC,
                            &one, weight, C, dout, OC, &one, dinp, C));
    // epilogue overwrites its bias output, so write to scratch and add (keeps += semantics)
    int ok = matmul_backward_dweight_lt(dweight, scratch, dout, inp, BT, C, OC);
    if (ok) {
        if (dbias != NULL) {
            add_reduce_kernel<<<ceil_div(OC, 256), 256>>>(dbias, scratch, 1, OC);
            cudaCheck(cudaGetLastError());
        }
    } else {
        static int warned = 0;
        if (!warned) { printf("BGRADB epilogue not supported here, falling back to version 2 path\n"); warned = 1; }
        cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_N, CUBLAS_OP_T, C, OC, BT,
                                &one, inp, C, dout, OC, &one, dweight, C));
        if (dbias != NULL) {
            dim3 grid(ceil_div(OC, 32), DBIAS_SLICES);
            dbias_partial_kernel<<<grid, 256, 256 * sizeof(float)>>>(scratch, dout, BT, OC);
            cudaCheck(cudaGetLastError());
            add_reduce_kernel<<<ceil_div(OC, 256), 256>>>(dbias, scratch, DBIAS_SLICES, OC);
            cudaCheck(cudaGetLastError());
        }
    }
}

void matmul_backward4(float* dinp, float* dweight, float* dbias, float* scratch,
                      const float* dout, const float* inp, const float* weight,
                      int B, int T, int C, int OC, int block_size) {
    int BT = B * T;
    assert(BT % BM == 0 && C % BN == 0 && OC % BM == 0 && OC % BK == 0 && BT % BK == 0);
    dim3 block(BN / TN, BM / TM); // 16x16
    // dinp (BT,C) += dout (BT,OC) @ weight (OC,C): A row-major, B row-major
    gemm_accumulate_kernel<<<dim3(C / BN, BT / BM), block>>>(dinp, dout, weight, BT, C, OC,
                                                             OC, 1, C, 1);
    cudaCheck(cudaGetLastError());
    // dweight (OC,C) += dout^T (OC,BT) @ inp (BT,C): A[m=o][k=bt] = dout[bt*OC + o]
    gemm_accumulate_kernel<<<dim3(C / BN, OC / BM), block>>>(dweight, dout, inp, OC, C, BT,
                                                             1, OC, C, 1);
    cudaCheck(cudaGetLastError());
    if (dbias != NULL) {
        assert(block_size % 32 == 0);
        dim3 grid(ceil_div(OC, 32), DBIAS_SLICES);
        dbias_partial_kernel<<<grid, block_size, block_size * sizeof(float)>>>(scratch, dout, BT, OC);
        cudaCheck(cudaGetLastError());
        add_reduce_kernel<<<ceil_div(OC, 256), 256>>>(dbias, scratch, DBIAS_SLICES, OC);
        cudaCheck(cudaGetLastError());
    }
}

// kernel version dispatch
void matmul_backward(int kernel_num,
                     float* dinp, float* dweight, float* dbias, float* scratch,
                     const float* dout, const float* inp, const float* weight,
                     int B, int T, int C, int OC, int block_size) {
    switch (kernel_num) {
        case 1: matmul_backward1(dinp, dweight, dbias, scratch, dout, inp, weight, B, T, C, OC, block_size); break;
        case 2: matmul_backward2(dinp, dweight, dbias, scratch, dout, inp, weight, B, T, C, OC, block_size); break;
        case 3: matmul_backward3(dinp, dweight, dbias, scratch, dout, inp, weight, B, T, C, OC, block_size); break;
        case 4: matmul_backward4(dinp, dweight, dbias, scratch, dout, inp, weight, B, T, C, OC, block_size); break;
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
    int OC = 768 * 4;
    int BT = B * T;

    float* dinp = make_zeros_float(BT * C);
    float* dweight = make_zeros_float(OC * C);
    float* dbias = make_zeros_float(OC);
    float* dout = make_random_float(BT * OC);
    float* inp = make_random_float(BT * C);
    float* weight = make_random_float(OC * C);

    float *d_dinp, *d_dweight, *d_dbias, *d_scratch, *d_dout, *d_inp, *d_weight;
    cudaCheck(cudaMalloc(&d_dinp, BT * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dweight, OC * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dbias, OC * sizeof(float)));
    cudaCheck(cudaMalloc(&d_scratch, DBIAS_SLICES * OC * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dout, BT * OC * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp, BT * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight, OC * C * sizeof(float)));
    cudaCheck(cudaMemcpy(d_dout, dout, BT * OC * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_inp, inp, BT * C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight, weight, OC * C * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    matmul_backward_cpu(dinp, dweight, dbias, dout, inp, weight, B, T, C, OC);

    int block_sizes[] = {64, 128, 256, 512};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        // grads accumulate, zero before each check
        cudaCheck(cudaMemset(d_dinp, 0, BT * C * sizeof(float)));
        cudaCheck(cudaMemset(d_dweight, 0, OC * C * sizeof(float)));
        cudaCheck(cudaMemset(d_dbias, 0, OC * sizeof(float)));
        matmul_backward(kernel_num, d_dinp, d_dweight, d_dbias, d_scratch, d_dout, d_inp, d_weight, B, T, C, OC, block_size);
        validate_result(d_dinp, dinp, "dinp", BT * C, 1e-3f);          // sum over OC=3072
        validate_result(d_dweight, dweight, "dweight", OC * C, 5e-3f); // sum over BT=8192
        validate_result(d_dbias, dbias, "dbias", OC, 5e-3f);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 10;
        float elapsed_time = benchmark_kernel(repeat_times, matmul_backward, kernel_num,
                                              d_dinp, d_dweight, d_dbias, d_scratch, d_dout, d_inp, d_weight,
                                              B, T, C, OC, block_size);
        // two gemms of BT*C*OC multiply-adds each
        float tflops = 2.0f * BT * C * OC * 2 / elapsed_time * 1e3f / 1e12f;
        printf("block_size %4d | time %.4f ms | tflops %.2f\n", block_size, elapsed_time, tflops);
    }

    free(dinp); free(dweight); free(dbias); free(dout); free(inp); free(weight);
    cudaCheck(cudaFree(d_dinp)); cudaCheck(cudaFree(d_dweight)); cudaCheck(cudaFree(d_dbias));
    cudaCheck(cudaFree(d_scratch)); cudaCheck(cudaFree(d_dout)); cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_weight));
    return 0;
}
