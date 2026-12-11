/*
NCCL all-reduce for data-parallel gradient averaging.
Each GPU (rank) holds its own gradient buffer; after all-reduce every rank holds the mean.
Single process drives all visible GPUs (ncclCommInitAll), so no MPI is needed.
With one GPU, world size is 1: the call still runs end to end, it just has nothing to exchange.

Compile example (NCCL from the torch wheel in .venv):
NCCL=../../.venv/lib/python3.10/site-packages/nvidia/nccl
nvcc -O3 --use_fast_math -I$NCCL/include -L$NCCL/lib -l:libnccl.so.2 -Xlinker -rpath=$NCCL/lib -lcublas -lcublasLt nccl_all_reduce.cu -o nccl_all_reduce

version 1 is ncclAllReduce with ncclSum, then a scale kernel divides by world size
./nccl_all_reduce 1

version 2 is ncclAllReduce with ncclAvg (division done inside NCCL, one pass)
./nccl_all_reduce 2
*/

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <nccl.h>
#include "common.h"

#define ncclCheck(cmd) do { \
    ncclResult_t nccl_status_ = (cmd); \
    if (nccl_status_ != ncclSuccess) { \
        printf("[NCCL ERROR] %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(nccl_status_)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define MAX_GPUS 16

// ----------------------------------------------------------------------------
// GPU kernels

// grads *= 1/world_size, thread per element
__global__ void scale_kernel(float* data, float factor, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { data[i] *= factor; }
}

// fill rank r's buffer with value (r + 1) * (i % 7), so the expected mean is easy to compute
__global__ void fill_kernel(float* data, int rank, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { data[i] = (float)(rank + 1) * (float)(i % 7); }
}

// ----------------------------------------------------------------------------
// all-reduce versions

void all_reduce(int kernel_num, float** bufs, ncclComm_t* comms, cudaStream_t* streams, int world, size_t N) {
    // group calls: NCCL must see every rank's call before any can block
    ncclCheck(ncclGroupStart());
    for (int r = 0; r < world; r++) {
        cudaCheck(cudaSetDevice(r));
        ncclRedOp_t op = (kernel_num == 2) ? ncclAvg : ncclSum;
        ncclCheck(ncclAllReduce(bufs[r], bufs[r], N, ncclFloat, op, comms[r], streams[r])); // in place
    }
    ncclCheck(ncclGroupEnd());
    if (kernel_num == 1) {
        for (int r = 0; r < world; r++) {
            cudaCheck(cudaSetDevice(r));
            scale_kernel<<<ceil_div(N, (size_t)512), 512, 0, streams[r]>>>(bufs[r], 1.0f / world, N);
            cudaCheck(cudaGetLastError());
        }
    }
    for (int r = 0; r < world; r++) {
        cudaCheck(cudaSetDevice(r));
        cudaCheck(cudaStreamSynchronize(streams[r]));
    }
}

// ----------------------------------------------------------------------------

int main(int argc, char **argv) {
    int kernel_num = 2;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    if (kernel_num != 1 && kernel_num != 2) {
        printf("Invalid kernel number\n");
        exit(1);
    }
    printf("Using kernel %d\n", kernel_num);

    int world = 0;
    cudaCheck(cudaGetDeviceCount(&world));
    if (world > MAX_GPUS) { world = MAX_GPUS; }
    printf("world size (GPUs in this process): %d\n", world);

    size_t N = 124475904; // ~GPT-2 124M gradient floats
    int devs[MAX_GPUS];
    ncclComm_t comms[MAX_GPUS];
    cudaStream_t streams[MAX_GPUS];
    float* bufs[MAX_GPUS];
    for (int r = 0; r < world; r++) { devs[r] = r; }
    ncclCheck(ncclCommInitAll(comms, world, devs)); // one communicator per GPU

    for (int r = 0; r < world; r++) {
        cudaCheck(cudaSetDevice(r));
        cudaCheck(cudaStreamCreate(&streams[r]));
        cudaCheck(cudaMalloc(&bufs[r], N * sizeof(float)));
    }

    // check: mean over ranks of (r+1)*(i%7) = (world+1)/2 * (i%7)
    for (int r = 0; r < world; r++) {
        cudaCheck(cudaSetDevice(r));
        fill_kernel<<<ceil_div(N, (size_t)512), 512, 0, streams[r]>>>(bufs[r], r, N);
    }
    all_reduce(kernel_num, bufs, comms, streams, world, N);
    float* expected = (float*)malloc(N * sizeof(float));
    for (size_t i = 0; i < N; i++) { expected[i] = (world + 1) / 2.0f * (float)(i % 7); }
    for (int r = 0; r < world; r++) {
        cudaCheck(cudaSetDevice(r));
        validate_result(bufs[r], expected, "allreduced grads", N, 1e-5f);
    }
    printf("All results match. Starting benchmarks.\n\n");

    // timing with cuda events on rank 0's stream
    cudaCheck(cudaSetDevice(0));
    cudaEvent_t start, stop;
    cudaCheck(cudaEventCreate(&start));
    cudaCheck(cudaEventCreate(&stop));
    int repeat_times = 20;
    cudaCheck(cudaEventRecord(start, streams[0]));
    for (int i = 0; i < repeat_times; i++) {
        all_reduce(kernel_num, bufs, comms, streams, world, N);
    }
    cudaCheck(cudaSetDevice(0));
    cudaCheck(cudaEventRecord(stop, streams[0]));
    cudaCheck(cudaEventSynchronize(stop));
    float ms = 0.0f;
    cudaCheck(cudaEventElapsedTime(&ms, start, stop));
    ms /= repeat_times;
    // ring all-reduce "bus bandwidth": each rank sends/receives 2*(world-1)/world of the data
    double bus_gb = world > 1 ? 2.0 * (world - 1) / world * N * 4 / 1e9 : 0.0;
    printf("time %.4f ms | bus bandwidth %.2f GB/s%s\n", ms, bus_gb / (ms / 1e3),
           world == 1 ? " (single GPU: nothing to exchange)" : "");

    free(expected);
    for (int r = 0; r < world; r++) {
        cudaCheck(cudaSetDevice(r));
        cudaCheck(cudaFree(bufs[r]));
        cudaCheck(cudaStreamDestroy(streams[r]));
        ncclCheck(ncclCommDestroy(comms[r]));
    }
    return 0;
}
