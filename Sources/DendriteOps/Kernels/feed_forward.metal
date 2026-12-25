// The two element-wise steps of a feed-forward block: SiLU-gated activation and the residual.
#include <metal_stdlib>
using namespace metal;

// `add_floats` runs one thread per four elements and never touches one past the count, so it may add in place.
struct ElementCount {
    uint count;
};

kernel void silu_gate(const device float4* gate [[buffer(0)]],
                      const device float4* up [[buffer(1)]],
                      device float4* output [[buffer(2)]],
                      uint i [[thread_position_in_grid]])
{
    const float4 g = gate[i];
    output[i] = g / (1.0f + exp(-g)) * up[i];
}

kernel void add_floats(const device float* a [[buffer(0)]],
                       const device float* b [[buffer(1)]],
                       device float* output [[buffer(2)]],
                       constant ElementCount& elements [[buffer(3)]],
                       uint i [[thread_position_in_grid]])
{
    const uint first = i * 4;
    if (first + 4 <= elements.count) {
        *reinterpret_cast<device float4*>(output + first) =
            *reinterpret_cast<const device float4*>(a + first) + *reinterpret_cast<const device float4*>(b + first);
    } else {
        for (uint k = first; k < elements.count; k++) output[k] = a[k] + b[k];
    }
}
