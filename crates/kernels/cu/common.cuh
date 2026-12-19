#pragma once
#include <cuda_bf16.h>
#include <cstring>
#include <cuda_runtime.h>
#include <cublas_v2.h>

using B = __nv_bfloat16;
constexpr int BLOCK = 256;
constexpr int WARPS = BLOCK / 32;

__device__ inline float warp_sum(float f) {
    for (int delta = 16; delta; delta /= 2)
        f += __shfl_down_sync(0xffffffff, f, delta);
    return f;
}

template<bool MAX=false>
__device__ float reduce(float value) {
    __shared__ float sums[WARPS];
    const int i = threadIdx.x;
    for (int delta = 16; delta; delta /= 2) {
        float other = __shfl_down_sync(0xffffffff, value, delta);
        value = MAX ? fmaxf(value, other) : value + other;
    }
    if (i % 32 == 0) sums[i/32] = value;
    __syncthreads();
    float result = sums[0];
    #pragma unroll
    for (int j = 1; j < WARPS; ++j)
        result = MAX ? fmaxf(result, sums[j]) : result + sums[j];
    __syncthreads();
    return result;
}
