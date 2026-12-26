// A quick output head for guesses: the whole output table at one bit a weight picks candidates, whose exact rows are then
// scored. A guess may be wrong without harm, so the picking is allowed to be rough; the exact rows make the last choice.
// The output table is Q6_K or BF16. Only making the reduced table and the exact rows read it: the build takes the format
// as a function constant, and each format has an exact kernel of its own.
//
// The reduced table is the output table less its mean row (which moves every score of a state alike, so picks stay),
// each row turned in runs of 256 (fixed random signs, then a Walsh-Hadamard transform, which spreads a few large weights
// over many), and then one sign a weight and one scale to each block of weights: the block's mean size. The state is
// turned the same way and quantised to four bits a value, held as bit planes, so that a score is a count of bits.
//
// Layout: bricks of 32 tokens, one to a threadgroup of one simdgroup, which reads it from its start to its end. A brick
// is, for each block of 256 weights, 32 scales (halves), then for each half of the block 32 x 4 words of signs: lane L's
// words are those of token L. A set bit is a negative weight.
#include <metal_stdlib>
using namespace metal;

constant constexpr int quick_bits = 4;      // bits of a state value
// The largest code: the values are -level ... level, held plus `level`.
constant constexpr int quick_level = (1 << (quick_bits - 1)) - 1;
// A block's scales, then the signs of its two halves of 128 weights.
constant constexpr uint quick_block_bytes = 64 + 2 * 512;

struct quick_shape {
    uint runs;        // runs of 256 weights in a row, and so of blocks
    uint tokens;
    uint bricks;
    uint kept;        // how many candidates are asked for
    // How many can be exact-scored. When more are level or near the best, the rest are dropped in the order the threads
    // reach the list: that can only cost right guesses.
    uint room;
};

// ---------------------------------------------------------------------------------------------- building the table

constant int quick_type [[function_constant(0)]];  // the TensorType of the output table
constant int QUICK_Q6_K = 14, QUICK_BF16 = 30;
// The largest half. BF16 has a float's range, so a block's scale can be beyond it, and would be infinity as a half.
// Held at the end instead: the block counts for less than it should in the scan, which can only cost a guess.
constant constexpr float quick_half_end = 65504.0f;

// The 256 weights of run `at` of the table, counted in runs from its start.
__attribute__((always_inline)) static inline void quick_unpack(device const uchar *weights, ulong at, thread float *w) {
    if (quick_type == QUICK_Q6_K) {
        dnr_q6_unpack(((device const dnr_q6_block *)weights)[at], w);
    } else if (quick_type == QUICK_BF16) {
        device const ushort *mine = (device const ushort *)weights + at * 256;
        for (uint i = 0; i < 256; i++) w[i] = dnr_bf16(mine[i]);
    }
}

// Grid: chunks x runs. Each thread sums its chunk of rows over one block of 256 weights.
kernel void quick_mean_chunks(device const uchar *weights [[buffer(0)]],
                              device float *partial [[buffer(1)]],
                              constant quick_shape &shape [[buffer(2)]],
                              constant uint &per_chunk [[buffer(3)]],
                              uint2 at [[thread_position_in_grid]]) {
    float sum[256], w[256];
    for (uint i = 0; i < 256; i++) sum[i] = 0;
    for (uint t = at.x * per_chunk; t < min((at.x + 1) * per_chunk, shape.tokens); t++) {
        quick_unpack(weights, ulong(t) * shape.runs + at.y, w);
        for (uint i = 0; i < 256; i++) sum[i] += w[i];
    }
    device float *out = partial + (ulong(at.x) * shape.runs + at.y) * 256;
    for (uint i = 0; i < 256; i++) out[i] = sum[i];
}

// Grid: one thread per weight of a row.
kernel void quick_mean(device const float *partial [[buffer(0)]],
                       device float *mean [[buffer(1)]],
                       constant quick_shape &shape [[buffer(2)]],
                       constant uint &chunks [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint c = 0; c < chunks; c++) sum += partial[ulong(c) * shape.runs * 256 + i];
    mean[i] = sum / float(shape.tokens);
}

// Grid: 32 * bricks x runs. Turns one run of one row and writes its signs and scales into the row's brick. The places of
// the tokens that fill up the last brick get zeros.
kernel void quick_rows(device const uchar *weights [[buffer(0)]],
                       device const float *mean [[buffer(1)]],
                       device const uint *signs [[buffer(2)]],
                       device uchar *table [[buffer(3)]],
                       constant quick_shape &shape [[buffer(4)]],
                       uint2 at [[thread_position_in_grid]]) {
    uint token = at.x, run = at.y, brick = token / 32, lane = token % 32;
    float v[256];
    if (token < shape.tokens) {
        quick_unpack(weights, ulong(token) * shape.runs + run, v);
        for (uint i = 0; i < 256; i++) {
            float x = v[i] - mean[run * 256 + i];
            v[i] = (signs[run * 8 + i / 32] >> (i % 32)) & 1 ? -x : x;
        }
        for (uint h = 1; h < 256; h *= 2) {
            for (uint from = 0; from < 256; from += 2 * h) {
                for (uint i = from; i < from + h; i++) {
                    float a = v[i], b = v[i + h];
                    v[i] = a + b;
                    v[i + h] = a - b;
                }
            }
        }
        for (uint i = 0; i < 256; i++) v[i] /= 16;
    } else {
        for (uint i = 0; i < 256; i++) v[i] = 0;
    }
    device uchar *block = table + (ulong(brick) * shape.runs + run) * quick_block_bytes;
    float total = 0;
    for (uint i = 0; i < 256; i++) total += fabs(v[i]);
    ((device half *)block)[lane] = half(min(total / 256.0f, quick_half_end));
    for (uint w = 0; w < 8; w++) {
        uint word = 0;
        for (uint i = 0; i < 32; i++) word |= uint(v[32 * w + i] < 0) << i;
        ((device uint *)(block + 64 + (w / 4) * 512))[4 * lane + w % 4] = word;
    }
}

// ---------------------------------------------------------------------------------------------- the state

// One threadgroup of 256 threads (8 simdgroups) per run. Turns the run of the state, quantises it, and writes its bit
// planes (planes[plane][word]) and the block's scale and the sum of its codes.
kernel void quick_state(device const float *state [[buffer(0)]],
                        device const uint *signs [[buffer(1)]],
                        device uint *planes [[buffer(2)]],
                        device float2 *blocks [[buffer(3)]],
                        constant quick_shape &shape [[buffer(4)]],
                        uint run [[threadgroup_position_in_grid]],
                        uint group [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[8];
    threadgroup int sums[8];
    uint mine = group * 32 + lane;
    float value = 0;
    for (uint j = 0; j < 256; j++) {
        uint sign = ((signs[run * 8 + j / 32] >> (j % 32)) ^ popcount(mine & j)) & 1;
        float x = state[run * 256 + j];
        value += sign ? -x : x;
    }
    value /= 16;
    float peak = simd_max(fabs(value));
    if (lane == 0) peaks[group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < 8; g++) peak = max(peak, peaks[g]);
    float scale = peak > 0 ? peak / float(quick_level) : 1.0f;
    int code = clamp(int(rint(value / scale)), -quick_level, quick_level);
    uint held = uint(code + quick_level);
    for (int k = 0; k < quick_bits; k++) {
        uint word = simd_or(((held >> k) & 1u) << lane);
        if (lane == 0) planes[uint(k) * shape.runs * 8 + run * 8 + group] = word;
    }
    int sum = simd_sum(code);
    if (lane == 0) sums[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine != 0) return;
    int total = 0;
    for (uint g = 0; g < 8; g++) total += sums[g];
    blocks[run] = float2(scale, float(total));
}

// ---------------------------------------------------------------------------------------------- the scan

// One threadgroup of one simdgroup per brick; lane L scores token 32 * brick + L, and the best of the brick is noted.
kernel void quick_scan(device const uchar *table [[buffer(0)]],
                       device const uint4 *planes [[buffer(1)]],
                       device const float2 *blocks [[buffer(2)]],
                       device float *scores [[buffer(3)]],
                       device float *best [[buffer(4)]],
                       constant quick_shape &shape [[buffer(5)]],
                       uint brick [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint quads = shape.runs * 2;  // the words of a plane, four to a half block
    device const uchar *block = table + ulong(brick) * shape.runs * quick_block_bytes;
    float score = 0;
    for (uint b = 0; b < shape.runs; b++, block += quick_block_bytes) {
        uint4 ones = 0, negative = 0;
        for (uint s = 0; s < 2; s++) {
            uint4 word = *(device const uint4 *)(block + 64 + 512 * s + 16 * lane);
            ones += popcount(word);
            for (int k = 0; k < quick_bits; k++) negative += popcount(word & planes[uint(k) * quads + 2 * b + s]) << k;
        }
        uint4 pairs = negative - ones * uint(quick_level);  // modulo 2^32, read back as an int below
        int below = int(pairs.x + pairs.y + pairs.z + pairs.w);
        score += float(((device const half *)block)[lane]) * blocks[b].x * (blocks[b].y - 2 * float(below));
    }
    uint token = brick * 32 + lane;
    bool real = token < shape.tokens;
    if (real) scores[token] = score;
    float highest = simd_max(real ? score : -INFINITY);
    if (lane == 0) best[brick] = highest;
}

// ---------------------------------------------------------------------------------------------- choosing
// The candidates are every token whose score is in the best bins of a histogram that together hold `kept` tokens. A bin
// is 2^15 steps of the float's own order below the best score, so about 0.4 % of it; 1024 bins reach down to a
// sixteenth of the best.

constant constexpr uint quick_bins = 1024;

// Floats as integers in the same order.
static inline int quick_order(float x) {
    int bits = as_type<int>(x);
    return bits ^ ((bits >> 31) & 0x7fffffff);
}

static inline uint quick_bin(float score, int top) {
    return (uint(top) - uint(quick_order(score))) >> 15;
}

// One threadgroup of 256 threads: the best score of all, and an empty histogram and list.
kernel void quick_top(device const float *best [[buffer(0)]],
                      device int *top [[buffer(1)]],
                      device uint *histogram [[buffer(2)]],
                      device uint *count [[buffer(3)]],
                      constant quick_shape &shape [[buffer(4)]],
                      threadgroup float *found [[threadgroup(0)]],
                      uint i [[thread_position_in_threadgroup]]) {
    float highest = -INFINITY;
    for (uint b = i; b < shape.bricks; b += 256) highest = max(highest, best[b]);
    found[i] = highest;
    for (uint b = i; b < quick_bins; b += 256) histogram[b] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i != 0) return;
    for (uint t = 1; t < 256; t++) highest = max(highest, found[t]);
    *top = quick_order(highest);
    *count = 0;
}

// Grid: one thread per token.
kernel void quick_histogram(device const float *scores [[buffer(0)]],
                            device const int *top [[buffer(1)]],
                            device atomic_uint *histogram [[buffer(2)]],
                            uint token [[thread_position_in_grid]]) {
    uint bin = quick_bin(scores[token], *top);
    if (bin < quick_bins) atomic_fetch_add_explicit(&histogram[bin], 1, memory_order_relaxed);
}

// One thread.
kernel void quick_threshold(device const uint *histogram [[buffer(0)]],
                            device uint *last [[buffer(1)]],
                            constant quick_shape &shape [[buffer(2)]]) {
    uint held = 0, bin = 0;
    for (; bin < quick_bins - 1; bin++) {
        held += histogram[bin];
        if (held >= shape.kept) break;
    }
    *last = bin;
}

// Grid: one thread per token.
kernel void quick_gather(device const float *scores [[buffer(0)]],
                         device const int *top [[buffer(1)]],
                         device const uint *last [[buffer(2)]],
                         device atomic_uint *count [[buffer(3)]],
                         device uint *list [[buffer(4)]],
                         constant quick_shape &shape [[buffer(5)]],
                         uint token [[thread_position_in_grid]]) {
    if (quick_bin(scores[token], *top) > *last) return;
    uint at = atomic_fetch_add_explicit(count, 1, memory_order_relaxed);
    if (at < shape.room) list[at] = token;
}

// One thread: how many threadgroups the exact rows need.
kernel void quick_arguments(device const uint *count [[buffer(0)]],
                            device uint *arguments [[buffer(1)]],
                            constant quick_shape &shape [[buffer(2)]]) {
    arguments[0] = min(*count, shape.room);
    arguments[1] = 1;
    arguments[2] = 1;
}

// ---------------------------------------------------------------------------------------------- the exact rows

// One threadgroup of one simdgroup per candidate: its Q6_K row times the state, read as matmul_row reads it.
kernel void quick_exact(device const uchar *weights [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device const uint *list [[buffer(2)]],
                        device float *exact [[buffer(3)]],
                        constant quick_shape &shape [[buffer(4)]],
                        uint candidate [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *mine = weights + ulong(list[candidate]) * shape.runs * sizeof(dnr_q6_block);
    float sum = 0;
    for (uint turn = 0; turn < shape.runs / 4; turn++) {
        uint unit = lane + 32 * turn;
        uint block = unit / 8, u = unit % 8;
        device const packed_float4 *xb = (device const packed_float4 *)x + 64 * block;
        device const uchar *w = mine + block * sizeof(dnr_q6_block);
        uint h = u / 4, k = u % 4;
        uint base = 32 * h + 2 * k;
        uint2 a = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(w + 64 * h + 8 * k)));
        uint2 b = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(w + 64 * h + 32 + 8 * k)));
        uint2 c = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(w + 128 + 32 * h + 8 * k)));
        device const char *scales = (device const char *)w + 192 + 8 * h + k / 2;
        float total = 0;
        for (uint quarter = 0; quarter < 4; quarter++) {
            uint2 nibble = (quarter & 1) ? b : a;
            uint2 q = ((nibble >> (4 * (quarter >> 1))) & 0x0f0f0f0fu) | (((c >> (2 * quarter)) & 0x03030303u) << 4);
            float s = dot(float4(as_type<uchar4>(q.x)) - 32.0f, float4(xb[base + 8 * quarter]))
                    + dot(float4(as_type<uchar4>(q.y)) - 32.0f, float4(xb[base + 8 * quarter + 1]));
            total += float(scales[2 * quarter]) * s;
        }
        sum += dnr_half(*(device const ushort *)(w + 208)) * total;
    }
    float total = simd_sum(sum);
    if (lane == 0) exact[candidate] = total;
}

// The same for a BF16 row, which is the weights themselves: a unit is 32 of them, and a row a multiple of 32.
kernel void quick_exact_bf16(device const uchar *weights [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device const uint *list [[buffer(2)]],
                             device float *exact [[buffer(3)]],
                             constant quick_shape &shape [[buffer(4)]],
                             uint candidate [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    device const ushort *mine = (device const ushort *)weights + ulong(list[candidate]) * shape.runs * 256;
    float sum = 0;
    for (uint unit = lane; unit < shape.runs * 8; unit += 32) {
        device const packed_ushort4 *w = (device const packed_ushort4 *)(mine + 32 * unit);
        device const packed_float4 *xb = (device const packed_float4 *)x + 8 * unit;
        for (uint i = 0; i < 8; i++) sum += dot(dnr_row_bf16(w + i), float4(xb[i]));
    }
    float total = simd_sum(sum);
    if (lane == 0) exact[candidate] = total;
}

// One threadgroup of one simdgroup: the best candidate, the lower token on a tie, and its score; -1 when there is none.
struct quick_picked {
    int token;
    float score;
};

kernel void quick_pick(device const float *exact [[buffer(0)]],
                       device const uint *list [[buffer(1)]],
                       device const uint *arguments [[buffer(2)]],
                       device quick_picked *pick [[buffer(3)]],
                       uint lane [[thread_index_in_simdgroup]]) {
    float value = -INFINITY;
    uint token = 0xffffffffu;
    for (uint i = lane; i < arguments[0]; i += 32) {
        if (exact[i] > value || (exact[i] == value && list[i] < token)) {
            value = exact[i];
            token = list[i];
        }
    }
    float highest = simd_max(value);
    uint lowest = simd_min(value == highest ? token : 0xffffffffu);
    if (lane == 0) {
        pick->token = int(lowest);
        pick->score = highest;
    }
}
