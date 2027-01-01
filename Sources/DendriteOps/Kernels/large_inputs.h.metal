// Large inputs of the accelerator paths. Compiled after unpack.h.metal, in front of the two libraries that take the
// activations as halves.
//
// A half ends at 65504, so a row whose largest absolute value is over 32768 is multiplied by the power of two that
// brings it to 32768 or below before it becomes halves, and its results by the inverse. A power of two rounds nothing
// in float. The exponent of each row's power is kept, 0 for a row that is left as it is.
//
// The sizes are compared as bits, which order as the values do and put infinity and NaN above every number whatever the
// compiler assumes about them. Such a row is left as it is, so that it reaches the matrix unit not finite.
#ifndef DENDRITE_LARGE_INPUTS
#define DENDRITE_LARGE_INPUTS

// The absolute value of a float, as its bits.
static inline uint dnr_size(float value) { return as_type<uint>(value) & 0x7fffffffu; }

// The exponent of a row, from the largest size each thread of its threadgroup has seen. Every thread of the threadgroup
// calls it, and `parts` is threadgroup memory for one number of each of its simdgroups.
__attribute__((always_inline))
static inline uint dnr_row_exponent(uint seen, threadgroup uint *parts, uint sg, uint sgs, uint lane) {
    uint largest = simd_max(seen);
    if (lane == 0) parts[sg] = largest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < sgs; s++) largest = max(largest, parts[s]);
    return largest > 0x47000000u && largest < 0x7f800000u ? (largest - 0x47000000u + 0x7fffffu) >> 23 : 0;
}

// What a row of this exponent is multiplied by before it becomes halves.
static inline float dnr_scale_down(uint exponent) { return as_type<float>((127 - exponent) << 23); }

// Multiplies one row of results by the inverse, the threadgroup's threads together. A result that is beyond a float
// becomes infinity, which it is.
static inline void dnr_scale_back(device float *row, uint outputs, uint exponent, uint me, uint threads) {
    if (exponent == 0) return;
    float back = as_type<float>((127 + exponent) << 23);
    for (uint o = me; o < outputs; o += threads) row[o] *= back;
}
#endif
