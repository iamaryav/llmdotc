/*
Fused classifier: softmax + cross-entropy loss + backward into logits, one kernel.
logits (B,T,Vp), V real vocab (Vp >= V is padded for alignment), targets (B,T)
losses[b,t]  = -log softmax(logits[b,t,:V])[target]
dlogits      = (softmax - onehot(target)) * dloss, dloss = 1/(B*T) (mean loss); padded [V,Vp) -> 0
The (B,T,V) probs tensor is never materialized.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt classifier_fused.cu -o classifier_fused
add -DENABLE_BF16 or -DENABLE_FP16 for 16-bit logits/dlogits (softmax math and losses stay fp32)

version 1 is unfused: softmax kernel, crossentropy kernel, crossentropy_softmax_backward kernel
./classifier_fused 1

version 2 is fused, block per row: online max/sum, then writes dlogits to a separate buffer
./classifier_fused 2

version 3 is version 2 in place (dlogits overwrite logits) with 128-bit loads/stores
./classifier_fused 3
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <assert.h>
#include <float.h>
// #define ENABLE_BF16
#include "common.h"

// ----------------------------------------------------------------------------
// CPU code reference

void softmax_forward_cpu(float* probs, const float* logits, int N, int V, int Vp) {
    for (int i = 0; i < N; i++) {
        const float* x = logits + i * Vp;
        float* p = probs + i * Vp;
        float maxval = -FLT_MAX;
        for (int j = 0; j < V; j++) { maxval = fmaxf(maxval, x[j]); }
        double sum = 0.0;
        for (int j = 0; j < V; j++) { p[j] = expf(x[j] - maxval); sum += p[j]; }
        for (int j = 0; j < V; j++) { p[j] /= sum; }
        for (int j = V; j < Vp; j++) { p[j] = 0.0f; }
    }
}

void crossentropy_forward_cpu(float* losses, const float* probs, const int* targets, int N, int Vp) {
    for (int i = 0; i < N; i++) {
        losses[i] = -logf(probs[i * Vp + targets[i]]);
    }
}

void crossentropy_softmax_backward_cpu(float* dlogits, const float* dlosses, const float* probs, const int* targets,
                                       int N, int V, int Vp) {
    for (int i = 0; i < N; i++) {
        float dl = dlosses[i];
        for (int j = 0; j < V; j++) {
            float indicator = (j == targets[i]) ? 1.0f : 0.0f;
            dlogits[i * Vp + j] = (probs[i * Vp + j] - indicator) * dl;
        }
        for (int j = V; j < Vp; j++) { dlogits[i * Vp + j] = 0.0f; }
    }
}

// ----------------------------------------------------------------------------
// GPU kernels

// (max, sum) pair for online softmax: sum is relative to max
struct SoftmaxParams {
    float maxval;
    float sum;
};

// merge two online-softmax partials: rescale both sums to the larger max
__device__ SoftmaxParams merge(SoftmaxParams a, SoftmaxParams b) {
    float m = fmaxf(a.maxval, b.maxval);
    SoftmaxParams r;
    r.maxval = m;
    r.sum = a.sum * expf(a.maxval - m) + b.sum * expf(b.maxval - m);
    return r;
}

// block-wide merge via warp shuffles + smem; every thread gets the result
__device__ SoftmaxParams block_reduce_softmax(SoftmaxParams p) {
    __shared__ float s_max[32];
    __shared__ float s_sum[32];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    int num_warps = blockDim.x / 32;
    for (int offset = 16; offset > 0; offset /= 2) {
        SoftmaxParams o;
        o.maxval = __shfl_xor_sync(0xFFFFFFFF, p.maxval, offset);
        o.sum = __shfl_xor_sync(0xFFFFFFFF, p.sum, offset);
        p = merge(p, o);
    }
    if (lane == 0) { s_max[warp_id] = p.maxval; s_sum[warp_id] = p.sum; }
    __syncthreads();
    // every warp redoes the final merge so no broadcast step is needed
    p.maxval = (lane < num_warps) ? s_max[lane] : -FLT_MAX;
    p.sum = (lane < num_warps) ? s_sum[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
        SoftmaxParams o;
        o.maxval = __shfl_xor_sync(0xFFFFFFFF, p.maxval, offset);
        o.sum = __shfl_xor_sync(0xFFFFFFFF, p.sum, offset);
        p = merge(p, o);
    }
    __syncthreads(); // smem is reused if called again
    return p;
}

// version 1 part 1: block per row softmax, writes full probs (fp32: tiny probs underflow in fp16)
__global__ void softmax_forward_kernel(float* probs, const floatX* logits, int N, int V, int Vp) {
    int row = blockIdx.x;
    const floatX* x = logits + (size_t)row * Vp;
    float* p = probs + (size_t)row * Vp;
    SoftmaxParams sp = {-FLT_MAX, 0.0f};
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        sp = merge(sp, SoftmaxParams{(float)x[j], 1.0f});
    }
    sp = block_reduce_softmax(sp);
    float inv_sum = 1.0f / sp.sum;
    for (int j = threadIdx.x; j < Vp; j += blockDim.x) {
        p[j] = (j < V) ? expf((float)x[j] - sp.maxval) * inv_sum : 0.0f;
    }
}

// version 1 part 2: thread per row loss
__global__ void crossentropy_forward_kernel(float* losses, const float* probs, const int* targets, int N, int Vp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        losses[i] = -logf(probs[(size_t)i * Vp + targets[i]]);
    }
}

// version 1 part 3: thread per element gradient
__global__ void crossentropy_softmax_backward_kernel(floatX* dlogits, const float* probs, const int* targets,
                                                     float dloss, int N, int V, int Vp) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * Vp) return;
    int i = idx / Vp;
    int j = idx % Vp;
    float indicator = (j == targets[i]) ? 1.0f : 0.0f;
    dlogits[idx] = (floatX)((j < V) ? (probs[idx] - indicator) * dloss : 0.0f);
}

// version 2: block per row; pass 1 online max/sum, pass 2 writes dlogits. logits read twice, probs never stored
__global__ void classifier_fused_kernel2(floatX* dlogits, float* losses, const floatX* logits, const int* targets,
                                         float dloss, int N, int V, int Vp) {
    int row = blockIdx.x;
    const floatX* x = logits + (size_t)row * Vp;
    floatX* dx = dlogits + (size_t)row * Vp;
    int target = targets[row];

    SoftmaxParams sp = {-FLT_MAX, 0.0f};
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        sp = merge(sp, SoftmaxParams{(float)x[j], 1.0f});
    }
    sp = block_reduce_softmax(sp);
    float inv_sum = 1.0f / sp.sum;

    // loss = -log p[target] = log(sum) + max - x[target], no exp/log round trip
    if (threadIdx.x == 0) {
        losses[row] = logf(sp.sum) + sp.maxval - (float)x[target];
    }
    for (int j = threadIdx.x; j < Vp; j += blockDim.x) {
        float prob = expf((float)x[j] - sp.maxval) * inv_sum;
        float indicator = (j == target) ? 1.0f : 0.0f;
        dx[j] = (floatX)((j < V) ? (prob - indicator) * dloss : 0.0f);
    }
}

// version 3: in place, x128 loads; Vp % x128::size == 0 so whole chunks never straddle the row end
__global__ void classifier_fused_kernel3(floatX* logits, float* losses, const int* targets,
                                         float dloss, int N, int V, int Vp) {
    int row = blockIdx.x;
    floatX* x = logits + (size_t)row * Vp;
    int target = targets[row];

    // pass 1: thread-local online softmax over x128 chunks
    SoftmaxParams sp = {-FLT_MAX, 0.0f};
    for (int c = threadIdx.x * x128::size; c < Vp; c += blockDim.x * x128::size) {
        x128 v = load128(x + c); // keep cached for pass 2
        for (int k = 0; k < x128::size; k++) {
            if (c + k < V) { sp = merge(sp, SoftmaxParams{(float)v[k], 1.0f}); }
        }
    }
    sp = block_reduce_softmax(sp);
    float inv_sum = 1.0f / sp.sum;

    // read the target logit before anyone overwrites it
    float x_target = (float)x[target];
    __syncthreads();
    if (threadIdx.x == 0) {
        losses[row] = logf(sp.sum) + sp.maxval - x_target;
    }

    // pass 2: overwrite logits with dlogits
    for (int c = threadIdx.x * x128::size; c < Vp; c += blockDim.x * x128::size) {
        x128 v = load128cs(x + c); // last read
        x128 d;
        for (int k = 0; k < x128::size; k++) {
            int j = c + k;
            float prob = expf((float)v[k] - sp.maxval) * inv_sum;
            float indicator = (j == target) ? 1.0f : 0.0f;
            d[k] = (floatX)((j < V) ? (prob - indicator) * dloss : 0.0f);
        }
        store128(x + c, d);
    }
}

// ----------------------------------------------------------------------------
// kernel launchers

void classifier_fused1(floatX* dlogits, float* losses, float* probs, floatX* logits, const int* targets,
                       int B, int T, int V, int Vp, int block_size) {
    int N = B * T;
    float dloss = 1.0f / N;
    softmax_forward_kernel<<<N, block_size>>>(probs, logits, N, V, Vp);
    cudaCheck(cudaGetLastError());
    crossentropy_forward_kernel<<<ceil_div(N, block_size), block_size>>>(losses, probs, targets, N, Vp);
    cudaCheck(cudaGetLastError());
    crossentropy_softmax_backward_kernel<<<ceil_div(N * Vp, block_size), block_size>>>(dlogits, probs, targets, dloss, N, V, Vp);
    cudaCheck(cudaGetLastError());
}

void classifier_fused2(floatX* dlogits, float* losses, float* probs, floatX* logits, const int* targets,
                       int B, int T, int V, int Vp, int block_size) {
    int N = B * T;
    classifier_fused_kernel2<<<N, block_size>>>(dlogits, losses, logits, targets, 1.0f / N, N, V, Vp);
    cudaCheck(cudaGetLastError());
}

void classifier_fused3(floatX* dlogits, float* losses, float* probs, floatX* logits, const int* targets,
                       int B, int T, int V, int Vp, int block_size) {
    assert(Vp % x128::size == 0);
    int N = B * T;
    // in place: result lands in logits; caller copies when comparing
    classifier_fused_kernel3<<<N, block_size>>>(logits, losses, targets, 1.0f / N, N, V, Vp);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void classifier_fused(int kernel_num, floatX* dlogits, float* losses, float* probs, floatX* logits, const int* targets,
                      int B, int T, int V, int Vp, int block_size) {
    switch (kernel_num) {
        case 1: classifier_fused1(dlogits, losses, probs, logits, targets, B, T, V, Vp, block_size); break;
        case 2: classifier_fused2(dlogits, losses, probs, logits, targets, B, T, V, Vp, block_size); break;
        case 3: classifier_fused3(dlogits, losses, probs, logits, targets, B, T, V, Vp, block_size); break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    setup_main();

    int B = 4;      // small enough for a 4GB GPU: N*Vp floats is ~412MB per buffer
    int T = 512;
    int V = 50257;
    int Vp = 50304; // padded to a multiple of 128
    int N = B * T;
    size_t NV = (size_t)N * Vp;

    float* logits = make_random_float(NV);
    for (size_t i = 0; i < NV; i++) { logits[i] = (float)(floatX)(logits[i] * 4.0f); } // wider spread -> peakier softmax; reference sees the 16-bit rounding too
    int* targets = make_random_int(N, V);
    float* probs = (float*)malloc(NV * sizeof(float));
    float* losses = (float*)malloc(N * sizeof(float));
    float* dlosses = (float*)malloc(N * sizeof(float));
    float* dlogits = (float*)malloc(NV * sizeof(float));
    for (int i = 0; i < N; i++) { dlosses[i] = 1.0f / N; }

    softmax_forward_cpu(probs, logits, N, V, Vp);
    crossentropy_forward_cpu(losses, probs, targets, N, Vp);
    crossentropy_softmax_backward_cpu(dlogits, dlosses, probs, targets, N, V, Vp);

    floatX *d_logits, *d_logits_copy, *d_dlogits;
    float *d_probs, *d_losses;
    int* d_targets;
    cudaCheck(cudaMalloc(&d_logits, NV * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_logits_copy, NV * sizeof(floatX))); // pristine copy, version 3 destroys logits
    cudaCheck(cudaMalloc(&d_probs, NV * sizeof(float)));
    cudaCheck(cudaMalloc(&d_losses, N * sizeof(float)));
    cudaCheck(cudaMalloc(&d_dlogits, NV * sizeof(floatX)));
    cudaCheck(cudaMalloc(&d_targets, N * sizeof(int)));
    cudaCheck(memcpy_convert(d_logits_copy, logits, NV));
    cudaCheck(cudaMemcpy(d_targets, targets, N * sizeof(int), cudaMemcpyHostToDevice));

    int kernel_num = 3;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

#if !defined(ENABLE_BF16) && !defined(ENABLE_FP16)
    float tol_dlogits = 1e-6f; // values are ~1/(N*V), tiny
#else
    float tol_dlogits = 1e-5f; // target entry ~ -1/N rounds to 16 bits; fp16 flushes the ~1e-8 entries to 0
#endif

    int block_sizes[] = {32, 64, 128, 256, 512, 1024};

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        cudaCheck(cudaMemcpy(d_logits, d_logits_copy, NV * sizeof(floatX), cudaMemcpyDeviceToDevice));
        classifier_fused(kernel_num, d_dlogits, d_losses, d_probs, d_logits, d_targets, B, T, V, Vp, block_size);
        validate_result(d_losses, losses, "losses", N, 1e-4f);
        floatX* d_result = (kernel_num == 3) ? d_logits : d_dlogits; // in-place version
        validate_result(d_result, dlogits, "dlogits", NV, tol_dlogits);
    }

    printf("All results match. Starting benchmarks.\n\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 20;
        // timing version 3 repeatedly on already-overwritten logits is fine: same work, values don't matter
        float elapsed_time = benchmark_kernel(repeat_times, classifier_fused, kernel_num,
                                              d_dlogits, d_losses, d_probs, d_logits, d_targets, B, T, V, Vp, block_size);
        // ideal fused traffic: read logits once, write dlogits once
        long memory_ops = 2L * NV * sizeof(floatX);
        float memory_bandwidth = memory_ops / elapsed_time / 1e6;
        printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n", block_size, elapsed_time, memory_bandwidth);
    }

    free(logits); free(targets); free(probs); free(losses); free(dlosses); free(dlogits);
    cudaCheck(cudaFree(d_logits)); cudaCheck(cudaFree(d_logits_copy)); cudaCheck(cudaFree(d_probs));
    cudaCheck(cudaFree(d_losses)); cudaCheck(cudaFree(d_dlogits)); cudaCheck(cudaFree(d_targets));
    return 0;
}
