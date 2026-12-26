// The rows of a table that a list of numbers picks, unpacked to Float32. Compiled after unpack.h.metal.
#include <metal_stdlib>
using namespace metal;

// The type of the table as its number in GGUF. Embedding.swift refuses any other than these.
constant int embedding_type [[function_constant(0)]];
constant int EMBED_F32 = 0, EMBED_Q8_0 = 8, EMBED_Q4_K = 12, EMBED_Q6_K = 14, EMBED_IQ4_XS = 23;

// One thread for each block (256 weights, 32 of Q8_0) or each weight (F32) of each row.
kernel void embed_rows(device const uchar *table [[buffer(0)]],
                       device const int *picks [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant uint &width [[buffer(3)]],
                       uint2 at [[thread_position_in_grid]])
{
    const uint row = at.y, pick = uint(picks[row]);
    device float *out = output + ulong(row) * width;
    if (embedding_type == EMBED_F32) out[at.x] = ((device const float *)table)[ulong(pick) * width + at.x];
    if (embedding_type == EMBED_Q8_0) {
        float values[32];
        dnr_q8_unpack(((device const dnr_q8_block *)table)[ulong(pick) * (width / 32) + at.x], values);
        for (uint i = 0; i < 32; i++) out[32 * at.x + i] = values[i];
    }
    if (embedding_type == EMBED_Q4_K || embedding_type == EMBED_Q6_K || embedding_type == EMBED_IQ4_XS) {
        const ulong block = ulong(pick) * (width / 256) + at.x;
        float values[256];
        if (embedding_type == EMBED_Q4_K) dnr_q4_unpack(((device const dnr_q4_block *)table)[block], values);
        if (embedding_type == EMBED_Q6_K) dnr_q6_unpack(((device const dnr_q6_block *)table)[block], values);
        if (embedding_type == EMBED_IQ4_XS) dnr_iq4_unpack(((device const dnr_iq4_block *)table)[block], values);
        for (uint i = 0; i < 256; i++) out[256 * at.x + i] = values[i];
    }
}

// A plain copy, for tests that keep the values between two layers.
kernel void copy_floats(device const float *from [[buffer(0)]], device float *to [[buffer(1)]],
                        uint i [[thread_position_in_grid]])
{
    to[i] = from[i];
}
