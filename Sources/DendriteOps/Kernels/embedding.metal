// The rows of a table that a list of numbers picks, unpacked to Float32. Compiled after unpack.h.metal.
#include <metal_stdlib>
using namespace metal;

// The type of the table as its number in GGUF: 0 is F32, 23 IQ4_XS.
constant int embedding_type [[function_constant(0)]];

// One thread for each block of 256 weights (IQ4_XS) or each weight (F32) of each row.
kernel void embed_rows(device const uchar *table [[buffer(0)]],
                       device const int *picks [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant uint &width [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]])
{
    const uint row = at.y, pick = uint(picks[row]);
    device float *out = output + ulong(row) * width;
    if (embedding_type == 23) {
        const uint blocks = width / 256;
        device const dnr_iq4_block *first = (device const dnr_iq4_block *)table + ulong(pick) * blocks;
        float values[256];
        dnr_iq4_unpack(first[at.x], values);
        for (uint i = 0; i < 256; i++) out[256 * at.x + i] = values[i];
    } else {
        out[at.x] = ((device const float *)table)[ulong(pick) * width + at.x];
    }
}

// A plain copy, for tests that keep the values between two layers.
kernel void copy_floats(device const float *from [[buffer(0)]], device float *to [[buffer(1)]],
                        uint i [[thread_position_in_grid]])
{
    to[i] = from[i];
}
