// RMS norm: one threadgroup per row. Each thread takes every 256th float4, so a row of 5120 is five per thread.
#include <metal_stdlib>
using namespace metal;

struct RMSNormShape {
    uint width;
    float epsilon;
};

constant int addResidualConstant [[function_constant(0)]];
constant bool addResidual = addResidualConstant != 0;

kernel void rms_norm(const device float4* input [[buffer(0)]],
                     const device float4* weight [[buffer(1)]],
                     device float4* output [[buffer(2)]],
                     constant RMSNormShape& shape [[buffer(3)]],
                     const device float4* other [[buffer(4), function_constant(addResidual)]],
                     device float4* sum [[buffer(5), function_constant(addResidual)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint thread_index [[thread_index_in_threadgroup]],
                     uint threads [[threads_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint group [[simdgroup_index_in_threadgroup]],
                     uint groups [[simdgroups_per_threadgroup]])
{
    threadgroup float partial[32];
    const uint vectors = shape.width / 4;
    const uint first = row * vectors;
    float squares = 0;
    for (uint i = thread_index; i < vectors; i += threads) {
        float4 x = input[first + i];
        if (addResidual) {
            x += other[first + i];
            sum[first + i] = x;
        }
        squares += dot(x, x);
    }
    const float simd_squares = simd_sum(squares);
    if (lane == 0) partial[group] = simd_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < groups; g++) total += partial[g];
    const float scale = rsqrt(total / float(shape.width) + shape.epsilon);
    for (uint i = thread_index; i < vectors; i += threads) {
        const float4 x = addResidual ? sum[first + i] : input[first + i];
        output[first + i] = x * scale * weight[i];
    }
}
