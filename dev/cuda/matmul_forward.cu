/*
Kernels for matmul forward pass: out = inp @ weight^T + bias
inp (B,T,C), weight (OC,C), bias (OC), out (B,T,OC)

Compile example:
nvcc -O3 --use_fast_math -Xcompiler -fopenmp -lcublas -lcublasLt matmul_forward.cu -o matmul_forward

version 1 is naive: thread per output element, 2D grid
OMP_NUM_THREADS=8 ./matmul_forward 1

version 2 calls cuBLAS sgemm, then a separate bias kernel
OMP_NUM_THREADS=8 ./matmul_forward 2

version 3 calls cuBLASLt with the bias add fused into the gemm epilogue
OMP_NUM_THREADS=8 ./matmul_forward 3

version 4 is shared memory tiling (16x16 tiles)
OMP_NUM_THREADS=8 ./matmul_forward 4

version 5 is 2D register blocking: 64x64 block tile, each thread computes 4x4 outputs
OMP_NUM_THREADS=8 ./matmul_forward 5
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <assert.h>
#include <omp.h>
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void matmul_forward_cpu(float* out, const float* inp, const float* weight, const float* bias,
                        int B, int T, int C, int OC) {
    #pragma omp parallel for collapse(2)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            float* out_bt = out + b * T * OC + t * OC;
            const float* inp_bt = inp + b * T * C + t * C;
            for (int o = 0; o < OC; o++) {
                float val = (bias != NULL) ? bias[o] : 0.0f;
                const float* wrow = weight + o * C;
                for (int i = 0; i < C; i++) {
                    val += inp_bt[i] * wrow[i];
                }
                out_bt[o] = val;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// kernel 1: thread per out[bt][o], x -> o so the out write is coalesced
__global__ void matmul_forward_kernel1(float* out, const float* inp, const float* weight, const float* bias,
                                       int BT, int C, int OC) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y * blockDim.y + threadIdx.y;
    if (bt < BT && o < OC) {
        float val = (bias != NULL) ? bias[o] : 0.0f;
        const float* wrow = weight + o * C;
        const float* inp_bt = inp + bt * C;
        for (int i = 0; i < C; i++) {
            val += inp_bt[i] * wrow[i];
        }
        out[bt * OC + o] = val;
    }
}

// thread per element bias add, used after cuBLAS
__global__ void add_bias(float* out, const float* bias, int BT, int OC) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < BT * OC) {
        out[idx] += bias[idx % OC];
    }
}

// kernel 4: classic smem tiling; each block computes a TILE x TILE patch of out
#define TILE 16
__global__ void matmul_forward_kernel4(float* out, const float* inp, const float* weight, const float* bias,
                                       int BT, int C, int OC) {
    __shared__ float inp_s[TILE][TILE];
    __shared__ float w_s[TILE][TILE + 1]; // +1 pad: w_s[tx][k] is read down a column, avoid bank conflicts
    int tx = threadIdx.x; // -> o
    int ty = threadIdx.y; // -> bt
    int bt = blockIdx.y * TILE + ty;
    int o = blockIdx.x * TILE + tx;
    int w_row = blockIdx.x * TILE + ty; // weight row this thread loads

    float val = 0.0f;
    for (int k0 = 0; k0 < C; k0 += TILE) {
        // coalesced loads along C (tx)
        inp_s[ty][tx] = (bt < BT && k0 + tx < C) ? inp[bt * C + k0 + tx] : 0.0f;
        w_s[ty][tx] = (w_row < OC && k0 + tx < C) ? weight[w_row * C + k0 + tx] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) {
            val += inp_s[ty][k] * w_s[tx][k]; // inp_s broadcast, w_s padded
        }
        __syncthreads();
    }
    if (bt < BT && o < OC) {
        out[bt * OC + o] = val + ((bias != NULL) ? bias[o] : 0.0f);
    }
}

// kernel 5: register blocking. block = 16x16 threads, block tile 64(bt) x 64(o), thread tile 4x4, K step 16
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
__global__ void matmul_forward_kernel5(float* out, const float* inp, const float* weight, const float* bias,
                                       int BT, int C, int OC) {
    __shared__ float inp_s[BK][BM]; // stored k-major so the inner loop reads contiguous m
    __shared__ float w_s[BK][BN];
    int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0..255
    int bt0 = blockIdx.y * BM;
    int o0 = blockIdx.x * BN;

    float acc[TM][TN] = {0.0f};
    float reg_m[TM];
    float reg_n[TN];

    for (int k0 = 0; k0 < C; k0 += BK) {
        // 64x16 tile = 1024 floats each for inp and weight, 4 per thread
        for (int i = 0; i < (BM * BK) / 256; i++) {
            int idx = tid + i * 256;
            int r = idx / BK;  // row inside tile
            int c = idx % BK;  // k inside tile (fast index -> coalesced global read)
            inp_s[c][r] = inp[(bt0 + r) * C + k0 + c];
            w_s[c][r] = weight[(o0 + r) * C + k0 + c];
        }
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            // load a column of inp and a row of w into registers, then 16 FMAs from 8 loads
            for (int i = 0; i < TM; i++) { reg_m[i] = inp_s[k][threadIdx.y * TM + i]; }
            for (int j = 0; j < TN; j++) { reg_n[j] = w_s[k][threadIdx.x * TN + j]; }
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    acc[i][j] += reg_m[i] * reg_n[j];
                }
            }
        }
        __syncthreads();
    }
    // epilogue: fused bias add
    for (int i = 0; i < TM; i++) {
        int bt = bt0 + threadIdx.y * TM + i;
        for (int j = 0; j < TN; j++) {
            int o = o0 + threadIdx.x * TN + j;
            out[bt * OC + o] = acc[i][j] + ((bias != NULL) ? bias[o] : 0.0f);
        }
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void matmul_forward1(float* out, const float* inp, const float* weight, const float* bias,
                     int B, int T, int C, int OC, int block_size) {
    int sqrt_block_size = (int)sqrtf(block_size);
    dim3 grid(ceil_div(OC, sqrt_block_size), ceil_div(B * T, sqrt_block_size));
    dim3 block(sqrt_block_size, sqrt_block_size);
    matmul_forward_kernel1<<<grid, block>>>(out, inp, weight, bias, B * T, C, OC);
    cudaCheck(cudaGetLastError());
}

void matmul_forward2(float* out, const float* inp, const float* weight, const float* bias,
                     int B, int T, int C, int OC, int block_size) {
    // row-major out(BT,OC) == col-major out^T(OC,BT) = weight(OC,C) @ inp^T(C,BT)
    // weight row-major is col-major (C,OC) so it needs OP_T; inp row-major is col-major (C,BT), OP_N
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasCheck(cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, OC, B * T, C,
                            &alpha, weight, C, inp, C, &beta, out, OC));
    if (bias != NULL) {
        add_bias<<<ceil_div(B * T * OC, block_size), block_size>>>(out, bias, B * T, OC);
        cudaCheck(cudaGetLastError());
    }
}

void matmul_forward3(float* out, const float* inp, const float* weight, const float* bias,
                     int B, int T, int C, int OC, int block_size) {
    // same col-major view as version 2, bias added in the epilogue (no extra pass over out)
    int has_bias = (bias != NULL);
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulPreference_t pref;
    cublasLtMatrixLayout_t w_layout, inp_layout, out_layout;
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasLtEpilogue_t epilogue = has_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;

    cublasCheck(cublasLtMatmulDescCreate(&desc, cublas_compute_type, CUDA_R_32F));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    if (has_bias) {
        cublasCheck(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    }
    // layouts are col-major: (rows, cols, leading dim)
    cublasCheck(cublasLtMatrixLayoutCreate(&w_layout, CUDA_R_32F, C, OC, C));
    cublasCheck(cublasLtMatrixLayoutCreate(&inp_layout, CUDA_R_32F, C, B * T, C));
    cublasCheck(cublasLtMatrixLayoutCreate(&out_layout, CUDA_R_32F, OC, B * T, OC));

    cublasCheck(cublasLtMatmulPreferenceCreate(&pref));
    cublasCheck(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &cublaslt_workspace_size, sizeof(cublaslt_workspace_size)));
    cublasLtMatmulHeuristicResult_t heuristic;
    int returned = 0;
    cublasCheck(cublasLtMatmulAlgoGetHeuristic(cublaslt_handle, desc, w_layout, inp_layout, out_layout, out_layout,
                                               pref, 1, &heuristic, &returned));
    if (returned == 0) {
        printf("No cuBLASLt algorithm: B: %d, T: %d, C: %d, OC: %d, bias: %d\n", B, T, C, OC, has_bias);
        exit(EXIT_FAILURE);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasCheck(cublasLtMatmul(cublaslt_handle, desc, &alpha, weight, w_layout, inp, inp_layout, &beta,
                               out, out_layout, out, out_layout, &heuristic.algo,
                               cublaslt_workspace, cublaslt_workspace_size, 0));

    cublasCheck(cublasLtMatmulPreferenceDestroy(pref));
    cublasCheck(cublasLtMatmulDescDestroy(desc));
    cublasCheck(cublasLtMatrixLayoutDestroy(w_layout));
    cublasCheck(cublasLtMatrixLayoutDestroy(inp_layout));
    cublasCheck(cublasLtMatrixLayoutDestroy(out_layout));
}

void matmul_forward4(float* out, const float* inp, const float* weight, const float* bias,
                     int B, int T, int C, int OC, int block_size) {
    // block_size unused, tile is fixed at 16x16
    dim3 grid(ceil_div(OC, TILE), ceil_div(B * T, TILE));
    dim3 block(TILE, TILE);
    matmul_forward_kernel4<<<grid, block>>>(out, inp, weight, bias, B * T, C, OC);
    cudaCheck(cudaGetLastError());
}

void matmul_forward5(float* out, const float* inp, const float* weight, const float* bias,
                     int B, int T, int C, int OC, int block_size) {
    // block_size unused; no bounds checks so shapes must divide the tiles
    assert((B * T) % BM == 0 && OC % BN == 0 && C % BK == 0);
    dim3 grid(OC / BN, (B * T) / BM);
    dim3 block(BN / TN, BM / TM); // 16x16 = 256 threads
    matmul_forward_kernel5<<<grid, block>>>(out, inp, weight, bias, B * T, C, OC);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void matmul_forward(int kernel_num,
                    float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC, int block_size) {
    switch (kernel_num) {
        case 1: matmul_forward1(out, inp, weight, bias, B, T, C, OC, block_size); break;
        case 2: matmul_forward2(out, inp, weight, bias, B, T, C, OC, block_size); break;
        case 3: matmul_forward3(out, inp, weight, bias, B, T, C, OC, block_size); break;
        case 4: matmul_forward4(out, inp, weight, bias, B, T, C, OC, block_size); break;
        case 5: matmul_forward5(out, inp, weight, bias, B, T, C, OC, block_size); break;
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
    int OC = 768 * 4; // MLP up projection shape

    float* out = (float*)malloc(B * T * OC * sizeof(float));
    float* inp = make_random_float(B * T * C);
    float* weight = make_random_float(OC * C);
    float* bias = make_random_float(OC);

    float *d_out, *d_inp, *d_weight, *d_bias;
    cudaCheck(cudaMalloc(&d_out, B * T * OC * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp, B * T * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_weight, OC * C * sizeof(float)));
    cudaCheck(cudaMalloc(&d_bias, OC * sizeof(float)));
    cudaCheck(cudaMemcpy(d_inp, inp, B * T * C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_weight, weight, OC * C * sizeof(float), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_bias, bias, OC * sizeof(float), cudaMemcpyHostToDevice));

    int kernel_num = 1;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    // only kernel 1 uses block_size (sqrt x sqrt block); kernel 2 uses it for the bias add
    int block_sizes[] = {64, 256, 1024};

    matmul_forward_cpu(out, inp, weight, bias, B, T, C, OC);

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        matmul_forward(kernel_num, d_out, d_inp, d_weight, d_bias, B, T, C, OC, block_size);
        validate_result(d_out, out, "out", B * T * OC, 1e-3f); // fp32 sum over C=768 in a different order
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 20;
        float elapsed_time = benchmark_kernel(repeat_times, matmul_forward, kernel_num,
                                              d_out, d_inp, d_weight, d_bias, B, T, C, OC, block_size);
        // compute bound: 2 flops (mul+add) per multiply-accumulate
        float tflops = (float)B * T * C * OC * 2 / elapsed_time * 1e3f / 1e12f;
        printf("block_size %4d | time %.4f ms | tflops %.2f\n", block_size, elapsed_time, tflops);
    }

    free(out); free(inp); free(weight); free(bias);
    cudaCheck(cudaFree(d_out)); cudaCheck(cudaFree(d_inp));
    cudaCheck(cudaFree(d_weight)); cudaCheck(cudaFree(d_bias));
    return 0;
}
