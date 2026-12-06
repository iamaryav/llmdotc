/*
Kernels for softmax forward pass.

Compile example:
nvcc -O3 --use_fast_math -lcublas -lcublasLt softmax_forward.cu -o softmax_forward

version 1 is naive port from CPU code to GPU, one thread per row
./softmax_forward 1

version 2 is one block per row, shared memory reductions for max and sum
./softmax_forward 2

version 3 is one warp per row, warp shuffle reductions
./softmax_forward 3

version 4 is one block per row, warp shuffles + shared memory across warps
./softmax_forward 4

version 5 is online softmax, one thread per row, single pass max/sum
./softmax_forward 5

version 6 is online softmax, one warp per row, cooperative groups reduce
./softmax_forward 6

version 7 is one block per row, unrolled loads with thread coarsening
./softmax_forward 7

version 8 is online softmax, one warp per row, manual warp shuffle reduce
./softmax_forward 8
*/

#include <assert.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include "common.h"

//---------------------------------------------------------------------------------------
// CPU code ref

void softmax_forward_cpu(float* out, const float* inp, int N, int C) {
    for (int i = 0; i < N; i++) {
        const float* inp_row = inp + i * C;
        float* out_row = out + i * C;

        // calculate max for each row
        float maxval = -INFINITY;
        for (int j = 0; j < C; j++) {
            if (inp_row[j] > maxval) {
                maxval = inp_row[j];
            }
        }

        // denominator - sum over all the logits
        double sum = 0.0;
        for (int j = 0; j < C; j++) {
            out_row[j] = expf(inp_row[j] - maxval);
            sum += out_row[j];
        }

        // softmax calculation for word in vocab for each token
        float norm = 1.f / (float)sum;
        for (int j = 0; j < C; j++) {
            out_row[j] *= norm;
        }
    }
}

// Online normalizer calculation for softmax
void softmax_forward_online_cpu(float* out, const float* inp, int N, int C) {
    for (int i = 0; i < N; i++) {
        const float* inp_row = inp + i * C;
        float* out_row = out + i * C;

        // online max/sum calculation
        float max_val = -INFINITY;
        double sum = 0.0;
        for (int j = 0; j < C; j++) {
            float max_val_prev = max_val;
            if (max_val < inp_row[j]) {
                max_val = inp_row[j];
                sum = sum * expf(max_val_prev - max_val) + expf(inp_row[j] - max_val);
            } else {
                sum += expf(inp_row[j] - max_val);
            }
        }

        for (int j = 0; j < C; j++) {
            out_row[j] = expf(inp_row[j] - max_val) / (float)sum;
        }
    }
}

//---------------------------------------------------------------------------------------
// GPU Kernels
__global__ void softmax_forward_kernel1(float* out, const float* inp, int N, int C) {
    // thread per row naive way
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float max_val = -INFINITY;
    if (idx < N){
        const float* inp_row = inp + idx * C;
        float* out_row = out + idx * C;

        for (int j = 0; j < C; j++) {
            if (max_val < inp_row[j]) {
                max_val = inp_row[j];
            }
        }

        double sum = 0.0;
        for (int j = 0; j < C; j++) {
            out_row[j] = expf(inp_row[j] - max_val);
            sum += out_row[j];
        }

        for (int j = 0; j < C; j++) {
            out_row[j] /= (float)sum;
        }
    }
}

__global__ void softmax_forward_kernel2(float* out, const float* inp, int N, int C) {
    // one block per row
    // thread coarsening, parallel reduction, syncthreads
    extern __shared__ float shared[];
    int idx = blockIdx.x; // block index
    int tid = threadIdx.x;
    const float* x = inp + idx * C; // idx-the row in the inp
    int block_size = blockDim.x;
    float max_val = -INFINITY;
    // thread coarsening
    for(int i = tid; i < C; i += block_size){
            max_val = fmaxf(max_val, x[i]);
    }
    shared[tid] = max_val;

    // parallel reductions
    for (int stride = block_size / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (tid < stride){
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);
        }
    }

    __syncthreads();
    float offset = shared[0];
    // exponent calculation
    for (int i = tid; i < C; i += block_size) {
        out[idx * C + i] = expf(x[i] - offset);
    }

    __syncthreads();
    // sum using thread coarsening
    x = out + idx * C; // idx-th row of out
    float sum_val = 0.0f;
    for(int i = tid; i < C; i += block_size) {
        sum_val += x[i];
    }
    shared[tid] = sum_val;

    //reductions
    for (int stride = block_size / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
    }

    // broadcast the sum to all threads in the block
    __syncthreads();
    float sum = shared[0];
    // divide the input values by the sum
    for (int i = tid; i < C; i += block_size) {
        out[idx * C + i] = x[i] / sum;
    }
}

__device__ float warpReduceSum(float val){
    // intra warp reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__device__ float warpReduceMax(float val){
    // intra warp reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__global__ void softmax_forward_kernel3(float* out, const float* inp, int N, int C) {
    // one warp per row
    // kernel must use block size of 32
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    const float* x = inp + idx * C;

    float max_val = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x) {
        max_val = fmaxf(max_val, x[i]);
    }
    max_val = warpReduceMax(max_val);

    // broadcast maxval within the warp
    float offset = __shfl_sync(0xFFFFFFFF, max_val, 0);

    for (int i = tid; i < C; i += blockDim.x) {
        out[idx * C + i] = expf(x[i] - offset);
    }

    x = out + idx * C;
    float sumval = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        sumval += x[i];
    }
    // __shfl_xor_sync is bidirectional so no need to broadcast sumval value after this operation
    sumval = warpReduceSum(sumval);

    // divide input values by the sum
    for (int i = tid; i < C; i += blockDim.x) {
         out[idx * C + i] = x[i] / sumval;
    }
}

__global__ void softmax_forward_kernel4(float* out, const float* inp, int N, int C) {

    // more than one warp per row
    extern __shared__ float shared[]; // shared memory for inter warp reduction
    int idx = blockIdx.x; // block index inside grid
    int tid = threadIdx.x; // thread number in a block
    int warp_id = threadIdx.x / 32; // warp index within block
    int lane_id = threadIdx.x % 32; // thread index within a warp

    // Number of warps per block
    // blocDim.x == block_size
    int warps_per_block = blockDim.x / 32;

    // renaming it for clarity of uses
    float* max_or_sum_storage = shared;

    // number of rows = N, C is the no of column in each row
    // one row of inp[idx, :] of shape (C,)
    // idx * C jump each row for next row
    const float* x = inp + idx * C;

    // first thread coarsening by directly accessing global memory in series
    float maxval = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x) {
        maxval = fmaxf(maxval, x[i]);
    }
    // within warp reduction for maxval
    maxval = warpReduceMax(maxval);

    // 0th thread of each warp writes the maxval of that warp to shared memory
    if (lane_id == 0) {
        max_or_sum_storage[warp_id] = maxval;
    }
    __syncthreads();

    // 0th thread of the block reduces the max values in shared memory i.e. across warps

    if (tid == 0) {
        float val = max_or_sum_storage[tid];

        for (int i = 1; i < warps_per_block; i++) {
            val = fmaxf(val, max_or_sum_storage[i]);
        }
        // final max for a block_dim is stored in first position
        max_or_sum_storage[0] = val;
    }
    __syncthreads();

    float offset = max_or_sum_storage[0];
    __syncthreads(); // all threads must read offset before shared[0] is reused for sums

    // compute the expf and write the result to global memory
    for (int i = tid; i < C; i += blockDim.x) {
        out[idx * C + i] = expf(x[i] - offset);
    }

    // step 2: sum all the values and divide by the sum
    // thread coarsening for sum
    x = out + idx * C;
    float sumval = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        sumval += x[i];
    }
    // with in warp reduction sum val
    sumval = warpReduceSum(sumval);

    // write sum val to shared memory
    if (lane_id == 0) {
        max_or_sum_storage[warp_id] = sumval;
    }
    // sync all threads in the block
    __syncthreads();

    // inter-thread reduction of shum
    if (tid == 0) {
        float val = max_or_sum_storage[0];
        for (int i = 1; i < warps_per_block; i++) {
            val += max_or_sum_storage[i];
        }
        max_or_sum_storage[0] = val;
    }

    __syncthreads();
    // broadcasting the sum to all threads
    float sum = max_or_sum_storage[0];

    // divide the whole row by the sum
    for (int i = tid; i < C; i += blockDim.x) {
        out[idx * C + i] = x[i] / sum;
    }
}

__global__ void softmax_forward_online_kernel1(float* out, const float* inp, const int N, const int C) {
    // N -> (B * T) number of rows
    // C -> number of columns per row
    // in this naive kernel thread per row
    //

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const float* inp_row = inp + i * C;
        float* out_row = out + i * C;

        float max_val = -INFINITY;
        double sum = 0.0; // double: float loses precision over ~50k sequential adds
        for (int j = 0; j < C; j++) {
            float prev_max_val = max_val;
            float cur_val = inp_row[j];
            if (cur_val > max_val){
                max_val = cur_val;
                sum = sum * expf(prev_max_val - max_val) + expf(cur_val - max_val);
            } else{
                sum += expf(cur_val - max_val);
            }
        }

        for (int j = 0; j < C; j++) {
            out_row[j] = expf(inp_row[j] - max_val) / (float)sum;
        }
    }
}

struct __align__(8) SumMax
{
    float maxval;
    float sum;
};

__device__ __forceinline__ SumMax reduce_sum_max_op(SumMax a, SumMax b) {
    bool a_bigger = (a.maxval > b.maxval);
    SumMax bigger_m = a_bigger ? a : b;
    SumMax smaller_m = a_bigger ? b : a;

    SumMax res;
    res.maxval = bigger_m.maxval;
    res.sum = bigger_m.sum + smaller_m.sum * expf(smaller_m.maxval - bigger_m.maxval);
    return res;
}

__global__ void softmax_forward_online_kernel2(float* out, const float* inp, const int N, const int C) {
    // a warp per block
    // one warp per row

    namespace cg = cooperative_groups;
    cg::thread_block block = cg::this_thread_block(); // handle to current thread block
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block); // split current thread block into 32 thread warp
    int idx = blockIdx.x * warp.meta_group_size() + warp.meta_group_rank();

    if (idx >= N) {
        return;
    }

    // base address for the input row that current thread will be working on
    const float* x = inp + idx * C;

    // base case for the reduction
    SumMax sm_partial;
    sm_partial.maxval = -INFINITY;
    sm_partial.sum = 0.0f;

    // thread coarsening by directly accessing global memory in series
    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        sm_partial = reduce_sum_max_op(sm_partial, {x[i], 1.0f});
    }

    // reduction
    SumMax sm_total = cg::reduce(warp, sm_partial, reduce_sum_max_op);

    // divide the whole row by sum

    for (int i = warp.thread_rank(); i < C; i += warp.size()) {
        // out[idx * C + i] = expf(x[i] - sm_total.maxval) / sm_total.sum;
        __stcs(out + idx * C + i, expf(x[i] - sm_total.maxval) / sm_total.sum);
    }
}

__global__ void softmax_forward_kernel7 (float* out, const float* inp, int N, int C) {
    // out - (N, C)
    // inp - (N, C)

    const int UNROLL_FACTOR = 8;
    const int warps_per_block = blockDim.x / 32;

    extern __shared__ float shared[];
    int idx = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid / 32; // warp index with in a block
    int lane_id = threadIdx.x % 32; // thread id with in a block

    // size for shared 2 * warps_per_block
    float* maxvals = shared;
    float* sumvals = &shared[warps_per_block];
    
    const float* x = inp + idx * C; // start address of input row for this thread
    // start address of output row where data will be saved for this thread
    float* y = out + idx * C;

    float maxval = -INFINITY;
    for (int i = tid; i < C; i += blockDim.x * UNROLL_FACTOR) {
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR; u++){
            maxval = fmaxf(maxval, x[min(C - 1, i + u*blockDim.x)]);
        }
    }

    // within warp reductions for maxval
    maxval = warpReduceMax(maxval);

    // 0th thread of each warp writes the maxval of that warp to shared memory
    if (lane_id == 0) {
        maxvals[warp_id] = maxval;
    }
    __syncthreads();

    // 0th thread reduces the maxvals in shared memory across warps

    if (tid == 0) {
        float val = maxvals[tid];
        #pragma unroll
        for (int i = 1; i < warps_per_block; i++) {
            val = fmaxf(val, maxvals[i]);
        }
        // store the final max in the first position
        maxvals[0] = val;
    }
    __syncthreads();
    // broadcast the max to all threads
    float offset = maxvals[0];

    // compute expf and write the result to global memory
    // + thread coarsening for sum
    float sumval = 0.0f;
    for (int i = tid; i < C; i += blockDim.x * UNROLL_FACTOR) {
        float reg_array[UNROLL_FACTOR];
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR; u++){
            reg_array[u] = __ldcs(&x[min( C - 1, i + u*blockDim.x)]);
        }

        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR; u++) {
            if (i + u * blockDim.x < C) {
                float output = expf(reg_array[u] - offset);
                y[min(C - 1, i + u * blockDim.x)] = output; // compiler likes redundant min()
                sumval += output; // combined into the sam loop
            }
        }
    }

    // calculate exp(x - max(x))
    // sum all the values and divide by the sum
    // within warp reduction for sumval
    sumval = warpReduceSum(sumval);
    if (lane_id == 0) {
        sumvals[warp_id] = sumval;
    }
    __syncthreads();

    // inter warp reduction of sum
    if (tid == 0) {
        float val = sumvals[tid];
        #pragma unroll
        for (int i = 1; i < warps_per_block; ++i) {
            val += sumvals[i];
        }
        sumvals[0] = val;
    }
    __syncthreads();
    // broadcast the sum
    float sum = sumvals[0];

    // divide teh whole row by the sum
    for (int i = tid; i < C; i += blockDim.x * UNROLL_FACTOR) {
        float reg_array[UNROLL_FACTOR];
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR; u++) {
            reg_array[u] = y[min(C - 1, i + u * blockDim.x)];
        }
        
        #pragma unroll
        for (int u = 0; u < UNROLL_FACTOR; u++) {
            if ( i + u * blockDim.x < C) {
                y[i + u * blockDim.x] = reg_array[u] / sum;
            }
        }
    }
}

__global__ void softmax_forward_kernel8 (float* out, const float* inp, int N, int C) {
    // online softmax reduces loops from 3 to 2
    // calculates sumval and maxval in one loop
    // one warp per row
    
    const int warps_per_block = blockDim.x / warpSize;
    int warp_id = threadIdx.x / warpSize;
    int lane_id = threadIdx.x % warpSize;
    // one warp per row
    int row = blockIdx.x * warps_per_block + warp_id;
    
    if (row >= N) {
        return;
    }

    const float* x = inp + row * C;
    float* y = out + row * C;

    // calculate maxval and sumval in one loop
    float maxval = -INFINITY;
    float sumval = 0.0f;
    float bigger;
    for(int i = lane_id; i < C; i += warpSize) {
        bigger = fmaxf(maxval, x[i]);
        sumval = sumval * expf(maxval - bigger) + expf(x[i] - bigger);
        maxval = bigger;
    }

    float offset_maxval, offset_sumval;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        __syncwarp();
        offset_maxval = __shfl_down_sync(0xFFFFFFFF, maxval, offset);
        offset_sumval = __shfl_down_sync(0xFFFFFFFF, sumval, offset);
        if (offset_maxval > maxval) {
            sumval *= expf(maxval - offset_maxval);
            maxval = offset_maxval;
        } else {
            offset_sumval *= expf(offset_maxval - maxval);
        }
        sumval += offset_sumval;
    }

    // sync the warps wised maxval and sumval
    // which are also the maxval and sumval of one row in C

    maxval = __shfl_sync(0xFFFFFFFF, maxval, 0);
    sumval = __shfl_sync(0xFFFFFFFF, sumval, 0);

    for (int i = lane_id; i < C; i += warpSize) {
        y[i] = expf(x[i] - maxval) / sumval;
    }
}


//---------------------------------------------------------------------------------------

// kernel launcher
void softmax_forward1(float* out, const float* inp, int N, int C, const int block_size) {
    // one thread per row
    int grid_size = ceil_div(N, block_size);
    softmax_forward_kernel1<<<grid_size, block_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void softmax_forward2(float* out, const float* inp, int N, int C, const int block_size) {
    // one block per row, one shared float per thread
    int grid_size = N;
    size_t shared_mem_size = block_size * sizeof(float);
    softmax_forward_kernel2<<<grid_size, block_size, shared_mem_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void softmax_forward3(float* out, const float* inp, int N, int C, int block_size) {
    // one warp per row, block_size forced to 32
    block_size = 32;
    int grid_size = N;
    // size_t shared_mem_size = block_size * sizeof(float);
    softmax_forward_kernel3<<<grid_size, block_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void softmax_forward4(float* out, const float* inp, int N, int C, int block_size) {
    // one block per row, one shared float per warp
    int grid_size = N;
    size_t shared_mem_size = (block_size / 32) * sizeof(float);
    softmax_forward_kernel4<<<grid_size, block_size, shared_mem_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void softmax_forward_online1(float* out, const float* inp, int N, int C, int block_size) {
    // one thread per row, single pass max/sum
    int grid_size = ceil_div(N, block_size);
    softmax_forward_online_kernel1<<<grid_size, block_size>>> (out, inp, N, C);
}

void softmax_forward_online2(float* out, const float* inp, int N, int C, int block_size) {
    // one warp per row, block_size/32 rows per block
    //int grid_size = ceil_div(N * 32, block_size);
    //number of threads divided by block size 
    int grid_size = ceil_div(N * 32, block_size);
    softmax_forward_online_kernel2<<<grid_size, block_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void softmax_forward7(float* out, const float* inp, int N, int C, int block_size) {
    // one block per row, 2 shared floats per warp (max, sum)
    int grid_size = N;
    size_t shared_mem_size = 2 * block_size / 32 * sizeof(float);
    softmax_forward_kernel7<<<grid_size, block_size, shared_mem_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

void softmax_forward_online8(float* out, const float* inp, int N, int C, int block_size) {
    // one warp per row, block_size/32 rows per block
    //int grid_size = ceil_div(N * 32, block_size);
    //number of threads divided by block size 
    const int grid_size = ceil_div(N * 32, block_size);
    softmax_forward_kernel8<<<grid_size, block_size>>>(out, inp, N, C);
    cudaCheck(cudaGetLastError());
}

// kernel version dispatch
void softmax_forward(int kernel_num, float* out, const float* inp, int N, int C, int block_size) {
    switch (kernel_num) {
        case 1:
            softmax_forward1(out, inp, N, C, block_size);
            break;
        case 2:
            softmax_forward2(out, inp, N, C, block_size);
            break;
        case 3:
            softmax_forward3(out, inp, N, C, block_size);
            break;
        case 4:
            softmax_forward4(out, inp, N, C, block_size);
            break;
        case 5:
            softmax_forward_online1(out, inp, N, C, block_size);
            break;
        case 6:
            softmax_forward_online2(out, inp, N, C, block_size);
            break;
        case 7:
            softmax_forward7(out, inp, N, C, block_size);
            break;
        case 8:
            softmax_forward_online8(out, inp, N, C, block_size);
            break;
        default:
            printf("Invalid kernel number\n");
            exit(1);
    }
}




// nsighe compute 
//---------------------------------------------------------------------------------------
int main(int argc, char** argv) {
    int B = 8;
    int T = 64;
    int V = 50257;
    int N = B * T * V;

    // read the kernel from command line
    int kernel_num = 1;
    if (argc > 1) {
        kernel_num = atoi(argv[1]);
    }
    printf("Using kernel %d\n", kernel_num);

    float* out = (float*)malloc(N * sizeof(float));
    float* out2 = (float*)malloc(N * sizeof(float));
    float* inp = make_random_float(N);

    int* outliers = make_random_int(B * T * 3, V);
    for(int k = 0; k < 3; ++k){
        for (int j = 0; j < B * T; ++j) {
            inp[j * V + outliers[j*3 + k]] *= 20;
        }
    }

    // device
    float* d_out;
    float* d_inp;

    // allocate memory on the device
    cudaCheck(cudaMalloc(&d_out, N * sizeof(float)));
    cudaCheck(cudaMalloc(&d_inp, N * sizeof(float)));

    // move input from host to device
    cudaCheck(cudaMemcpy(d_inp, inp, N * sizeof(float), cudaMemcpyHostToDevice));

    softmax_forward_cpu(out, inp, B*T, V);
    {
        float max_el = -INFINITY;
        for (int i = 0; i < B * T * V; ++i) {
            max_el = max(max_el, out[i]);
        }
        assert(max_el > 1e-4);
        printf("Largest output is: %f\n", max_el);
    }

    softmax_forward_online_cpu(out2, inp, B*T, V);
    {
        // online softmax must match the 3-pass reference
        float max_diff = 0.0f;
        for (int i = 0; i < B * T * V; ++i) {
            max_diff = max(max_diff, fabsf(out[i] - out2[i]));
        }
        printf("Online vs reference max abs diff: %e\n", max_diff);
        assert(max_diff < 1e-6);
    }

    // check the kernel against the CPU reference at different block sizes
    int block_sizes[] = {32, 64, 128, 256, 512, 1024};
    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        printf("Checking block size %d.\n", block_size);
        softmax_forward(kernel_num, d_out, d_inp, B * T, V, block_size);
        validate_result(d_out, out, "out", N, 1e-4f);
    }
    printf("All results matched. Starting benchmarks.\n");

    for (int j = 0; j < sizeof(block_sizes) / sizeof(int); j++) {
        int block_size = block_sizes[j];
        int repeat_times = 100;

        float elapsed_time = benchmark_kernel(repeat_times, softmax_forward,
                                              kernel_num, d_out, d_inp,
                                              B * T, V, block_size);

        // napkin math: read inp twice (max, exp), write out, then read + write out (normalize)
        // kernel 2 does 6 passes
        // long memory_ops = (long)N * 5 * sizeof(float);
        // float memory_bandwidth = memory_ops / elapsed_time / 1e6;

        printf("block_size %4d | time %.4f ms | per token %.2f µs\n", block_size, elapsed_time, elapsed_time * 1'000 / (B*T));
    }


    cudaCheck(cudaFree(d_out));
    cudaCheck(cudaFree(d_inp));
    free(inp);
    free(out);
    free(out2);
    free(outliers);
    return 0;

}
