// The block layouts of the three packed weight types, and how to turn them back into numbers.
// This file is put in front of every matrix kernel file when it is compiled.
//
// A matrix is stored output row after output row; each row is inputs/256 blocks. A buffer offset is at least
// 2-byte aligned, which is all these structs need.
//
// Every value below is bit-exact to llama.cpp's: the products of a block's scales fit a float exactly, and only
// Q5_K's subtraction rounds, once.
#ifndef DENDRITE_UNPACK
#define DENDRITE_UNPACK
#include <metal_stdlib>
using namespace metal;

// A half read as its bits. The `d` of a block is often a subnormal half (198 * 2^-24), which a conversion by the
// hardware may flush to zero. A subnormal half is a whole number times 2^-24, and that product is a normal float.
static inline float dnr_half(ushort bits) {
    uint sign = uint(bits & 0x8000) << 16;
    uint exponent = (bits >> 10) & 31;
    uint mantissa = bits & 1023;
    float size = exponent == 0 ? float(mantissa) * 0x1p-24f : as_type<float>(((exponent + 112) << 23) | (mantissa << 13));
    return as_type<float>(as_type<uint>(size) | sign);
}

// ---------------------------------------------------------------------------------------------- IQ4_XS
// 256 weights in 136 bytes: 8 sub-blocks of 32. In sub-block ib, byte qs[16*ib + j] holds weight 32*ib + j in its
// low nibble and weight 32*ib + 16 + j in its high nibble.
struct dnr_iq4_block {
    ushort d;
    ushort scales_h;
    uchar scales_l[4];
    uchar qs[128];
};
static_assert(sizeof(dnr_iq4_block) == 136, "IQ4_XS block");

// The 16 values a nibble can stand for.
#define DNR_IQ4_VALUES -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
constant float dnr_iq4_table[16] = { DNR_IQ4_VALUES };

// The 6-bit scale of sub-block ib: 4 bits from scales_l[ib / 2], 2 bits from scales_h.
static inline int dnr_iq4_ls(device const dnr_iq4_block &block, uint ib) {
    return int(((block.scales_l[ib / 2] >> (4 * (ib & 1))) & 15) | (((block.scales_h >> (2 * ib)) & 3) << 4));
}

// The factor of sub-block ib's table values.
static inline float dnr_iq4_scale(device const dnr_iq4_block &block, uint ib) {
    return dnr_half(block.d) * float(dnr_iq4_ls(block, ib) - 32);
}

static inline void dnr_iq4_unpack(device const dnr_iq4_block &block, thread float *w) {
    for (uint ib = 0; ib < 8; ib++) {
        float scale = dnr_iq4_scale(block, ib);
        for (uint j = 0; j < 16; j++) {
            uint byte = block.qs[16 * ib + j];
            w[32 * ib + j] = scale * dnr_iq4_table[byte & 15];
            w[32 * ib + 16 + j] = scale * dnr_iq4_table[byte >> 4];
        }
    }
}

// ---------------------------------------------------------------------------------------------- Q5_K
// 256 weights in 176 bytes: four groups of 64. Group g takes ql[32g .. 32g+31]; weight 64g + l uses its low nibble
// and bit 2g of qh[l], weight 64g + 32 + l its high nibble and bit 2g + 1. Each 32 weights j = 0..7 have a 6-bit
// scale and a 6-bit minimum: w = d * scale * q - dmin * minimum, with q from 0 to 31.
struct dnr_q5_block {
    ushort d;
    ushort dmin;
    uchar scales[12];
    uchar qh[32];
    uchar ql[128];
};
static_assert(sizeof(dnr_q5_block) == 176, "Q5_K block");

// (scale, minimum) of the 32 weights j.
static inline uint2 dnr_q5_scale_min(device const dnr_q5_block &block, uint j) {
    if (j < 4) {
        return uint2(block.scales[j] & 63, block.scales[j + 4] & 63);
    }
    uint low = block.scales[j + 4];
    return uint2((low & 15) | ((block.scales[j - 4] >> 6) << 4), (low >> 4) | ((block.scales[j] >> 6) << 4));
}

static inline uint dnr_q5_q(device const dnr_q5_block &block, uint i) {
    uint g = i / 64, half_ = (i / 32) & 1, l = i % 32;
    uint low = (block.ql[32 * g + l] >> (4 * half_)) & 15;
    uint high = (block.qh[l] >> (2 * g + half_)) & 1;
    return low | (high << 4);
}

static inline void dnr_q5_unpack(device const dnr_q5_block &block, thread float *w) {
    float d = dnr_half(block.d), dmin = dnr_half(block.dmin);
    for (uint j = 0; j < 8; j++) {
        uint2 sm = dnr_q5_scale_min(block, j);
        for (uint l = 0; l < 32; l++) {
            w[32 * j + l] = d * float(sm.x) * float(dnr_q5_q(block, 32 * j + l)) - dmin * float(sm.y);
        }
    }
}

// ---------------------------------------------------------------------------------------------- Q6_K
// 256 weights in 210 bytes: two halves of 128. In half h, for l = 0..31, with a = ql[64h + l], b = ql[64h + 32 + l],
// c = qh[32h + l]: weights 128h + l, +32, +64, +96 take their low 4 bits from a low, b low, a high, b high and their
// high 2 bits from bits 0-1, 2-3, 4-5, 6-7 of c. Every 16 weights have one int8 scale: w = d * scale * (q - 32).
struct dnr_q6_block {
    uchar ql[128];
    uchar qh[64];
    char scales[16];
    ushort d;
};
static_assert(sizeof(dnr_q6_block) == 210, "Q6_K block");

static inline uint dnr_q6_q(device const dnr_q6_block &block, uint i) {
    uint h = i / 128, quarter = (i / 32) & 3, l = i % 32;
    uint low = (block.ql[64 * h + 32 * (quarter & 1) + l] >> (4 * (quarter >> 1))) & 15;
    uint high = (block.qh[32 * h + l] >> (2 * quarter)) & 3;
    return low | (high << 4);
}

static inline void dnr_q6_unpack(device const dnr_q6_block &block, thread float *w) {
    float d = dnr_half(block.d);
    for (uint i = 0; i < 256; i++) {
        w[i] = d * float(block.scales[i / 16]) * float(int(dnr_q6_q(block, i)) - 32);
    }
}
#endif
