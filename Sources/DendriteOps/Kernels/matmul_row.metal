// One token times a matrix. There is one multiply-add per weight, so the work is reading the weights: each is read
// once, with one barrier after the table is filled and one before the simdgroups' sums are added.
//
// A row of a matrix is cut into units of 32 weights, 8 to a block of 256. One threadgroup of `row_simdgroups`
// simdgroups makes one output: its thread T takes units T, T + threads, ... of that row. Each unit is one 16-byte load
// of nibbles (IQ4_XS), two (Q5_K) or three 8-byte loads (Q6_K).
//
// Measured on an M6 (one IQ4_XS token through the whole model): reading alone in this pattern is no faster than the whole
// kernel, so the arithmetic is free and the reads are the limit. Three simdgroups to a row read IQ4_XS about 3 % faster
// than one; five or more, several rows per threadgroup, several outputs per simdgroup, tables of two weights at a time
// and half precision were all slower, or less exact (docs/proof-results.md). Q5_K and Q6_K gain from more at some widths
// (MatMulRow.swift).
constant int row_type [[function_constant(0)]];   // the TensorType of the weights
constant int row_turns [[function_constant(1)]];  // units per thread, rounded up
constant int row_even [[function_constant(2)]];   // 1 when every thread has exactly that many
constant int row_simdgroups [[function_constant(3)]];  // in the threadgroup that makes one output

// The values of TensorType for the weights this kernel takes.
constant int ROW_F32 = 0, ROW_Q5_K = 13, ROW_Q6_K = 14, ROW_IQ4_XS = 23;
// The size of a type's block of 256 weights. F32 has none, and neither has a type this kernel does not know.
constant uint row_block_bytes = row_type == ROW_F32    ? 0
                              : row_type == ROW_IQ4_XS ? sizeof(dnr_iq4_block)
                              : row_type == ROW_Q5_K   ? sizeof(dnr_q5_block)
                              : row_type == ROW_Q6_K   ? sizeof(dnr_q6_block)
                                                       : 0;

// 4 bytes of IQ4_XS weights against 4 activations, their high nibbles against 4 more.
static inline float dnr_row_iq4_word(uint word, float4 low_x, float4 high_x, threadgroup const float *table) {
    uint4 byte = uint4(word) >> uint4(0, 8, 16, 24);
    uint4 low = byte & 15, high = (byte >> 4) & 15;
    return dot(float4(table[low.x], table[low.y], table[low.z], table[low.w]), low_x)
         + dot(float4(table[high.x], table[high.y], table[high.z], table[high.w]), high_x);
}

static inline float4 dnr_row_bytes(uint word) {
    return float4(as_type<uchar4>(word));
}

kernel void matmul_row(device const uchar *weights [[buffer(0)]],
                       device const float *x [[buffer(1)]],
                       device float *y [[buffer(2)]],
                       constant uint &inputs [[buffer(3)]],
                       threadgroup float *table [[threadgroup(0)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                       uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    const uint threads = 32 * uint(row_simdgroups);
    if (row_type == ROW_IQ4_XS) {
        if (thread_index < 16) table[thread_index] = dnr_iq4_table[thread_index];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum = 0;

    if (row_type == ROW_F32) {  // rows of any width, so not in units
        device const float *mine = (device const float *)weights + ulong(row) * inputs;
        for (uint i = thread_index; i < inputs; i += threads) sum += mine[i] * x[i];
    }
    uint blocks = inputs / 256;
    device const uchar *mine = weights + ulong(row) * blocks * row_block_bytes;

    for (int turn = 0; row_type != ROW_F32 && turn < row_turns; turn++) {
        uint unit = thread_index + threads * uint(turn);
        if (row_even == 0 && unit >= 8 * blocks) break;
        uint block = unit / 8, u = unit % 8;
        device const packed_float4 *xb = (device const packed_float4 *)x + 64 * block;
        device const uchar *w = mine + block * row_block_bytes;

        if (row_type == ROW_IQ4_XS) {  // IQ4_XS: unit u is sub-block u
            device const dnr_iq4_block &header = *(device const dnr_iq4_block *)w;
            uint4 q = uint4(*(device const packed_uint4 *)(w + 8 + 16 * u));
            device const packed_float4 *xu = xb + 8 * u;
            float s = dnr_row_iq4_word(q.x, xu[0], xu[4], table) + dnr_row_iq4_word(q.y, xu[1], xu[5], table)
                    + dnr_row_iq4_word(q.z, xu[2], xu[6], table) + dnr_row_iq4_word(q.w, xu[3], xu[7], table);
            sum += dnr_iq4_scale(header, u) * s;
        } else if (row_type == ROW_Q5_K) {  // Q5_K: unit u is half u % 2 of group u / 2, 16 weights of each of two scales
            uint g = u / 2, part = u % 2;
            uint base = 16 * g + 4 * part;  // in float4 from the block's start
            float4 a0 = xb[base], a1 = xb[base + 1], a2 = xb[base + 2], a3 = xb[base + 3];
            float4 b0 = xb[base + 8], b1 = xb[base + 9], b2 = xb[base + 10], b3 = xb[base + 11];
            float4 ta = a0 + a1 + a2 + a3, tb = b0 + b1 + b2 + b3;
            device const dnr_q5_block &header = *(device const dnr_q5_block *)w;
            uint4 low = uint4(*(device const packed_uint4 *)(w + 48 + 32 * g + 16 * part));
            uint4 high = uint4(*(device const packed_uint4 *)(w + 16 + 16 * part));
            uint4 qa = (low & 0x0f0f0f0fu) | (((high >> (2 * g)) & 0x01010101u) << 4);
            uint4 qb = ((low >> 4) & 0x0f0f0f0fu) | (((high >> (2 * g + 1)) & 0x01010101u) << 4);
            float sa = dot(dnr_row_bytes(qa.x), a0) + dot(dnr_row_bytes(qa.y), a1)
                     + dot(dnr_row_bytes(qa.z), a2) + dot(dnr_row_bytes(qa.w), a3);
            float sb = dot(dnr_row_bytes(qb.x), b0) + dot(dnr_row_bytes(qb.y), b1)
                     + dot(dnr_row_bytes(qb.z), b2) + dot(dnr_row_bytes(qb.w), b3);
            uint2 ma = dnr_q5_scale_min(header, 2 * g), mb = dnr_q5_scale_min(header, 2 * g + 1);
            sum += dnr_half(header.d) * (float(ma.x) * sa + float(mb.x) * sb)
                 - dnr_half(header.dmin) * (float(ma.y) * dot(ta, float4(1)) + float(mb.y) * dot(tb, float4(1)));
        } else if (row_type == ROW_Q6_K) {  // Q6_K: unit u is weights 8k .. 8k+7 of each quarter of half h
            uint h = u / 4, k = u % 4;
            uint base = 32 * h + 2 * k;  // in float4
            uint2 a = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(w + 64 * h + 8 * k)));
            uint2 b = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(w + 64 * h + 32 + 8 * k)));
            uint2 c = as_type<uint2>(ushort4(*(device const packed_ushort4 *)(w + 128 + 32 * h + 8 * k)));
            device const char *scales = (device const char *)w + 192 + 8 * h + k / 2;
            float total = 0;
            for (uint quarter = 0; quarter < 4; quarter++) {
                uint2 nibble = (quarter & 1) ? b : a;
                uint2 q = ((nibble >> (4 * (quarter >> 1))) & 0x0f0f0f0fu) | (((c >> (2 * quarter)) & 0x03030303u) << 4);
                float s = dot(dnr_row_bytes(q.x) - 32.0f, float4(xb[base + 8 * quarter]))
                        + dot(dnr_row_bytes(q.y) - 32.0f, float4(xb[base + 8 * quarter + 1]));
                total += float(scales[2 * quarter]) * s;
            }
            sum += dnr_half(*(device const ushort *)(w + 208)) * total;
        }
    }
    const float mine_total = simd_sum(sum);
    if (lane == 0) partial[simdgroup] = mine_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index != 0) return;
    float total = 0;
    for (int i = 0; i < row_simdgroups; i++) total += partial[i];
    y[row] = total;
}

// ------------------------------------------------------------------------------------------------ Q4_K, Q8_0, BF16
// The same idea, in a kernel of their own so that the one above, and with it the older formats, stays as it was. A
// format says what one unit of 32 weights needs of the activations and what it adds to the output. How many simdgroups
// share an output is chosen by format and width, in MatMulRow.swift. Several outputs to a threadgroup, with each unit's
// activations read once for all of them, were no faster (2, 4 and 8 outputs, on an M6).
struct rows_q4 {
    struct Unit { float4 a0, a1, a2, a3, b0, b1, b2, b3; float ta, tb; };
    static inline Unit load(device const float *x, uint unit) {
        uint g = (unit % 8) / 2;
        device const packed_float4 *xb = (device const packed_float4 *)x + 64 * (unit / 8) + 16 * g + 4 * (unit % 2);
        Unit u = { xb[0], xb[1], xb[2], xb[3], xb[8], xb[9], xb[10], xb[11], 0, 0 };
        u.ta = dot(u.a0 + u.a1 + u.a2 + u.a3, float4(1));
        u.tb = dot(u.b0 + u.b1 + u.b2 + u.b3, float4(1));
        return u;
    }
    // Unit u is half u % 2 of group u / 2: 16 weights of each of two scales.
    static inline float part(device const uchar *row, uint unit, thread const Unit &u) {
        device const dnr_q4_block &block = *(device const dnr_q4_block *)(row + (unit / 8) * sizeof(dnr_q4_block));
        uint at = unit % 8, g = at / 2;
        uint4 q = uint4(*(device const packed_uint4 *)(block.qs + 16 * at));
        uint4 qa = q & 0x0f0f0f0fu, qb = (q >> 4) & 0x0f0f0f0fu;
        float sa = dot(dnr_row_bytes(qa.x), u.a0) + dot(dnr_row_bytes(qa.y), u.a1)
                 + dot(dnr_row_bytes(qa.z), u.a2) + dot(dnr_row_bytes(qa.w), u.a3);
        float sb = dot(dnr_row_bytes(qb.x), u.b0) + dot(dnr_row_bytes(qb.y), u.b1)
                 + dot(dnr_row_bytes(qb.z), u.b2) + dot(dnr_row_bytes(qb.w), u.b3);
        uint2 ma = dnr_q4_scale_min(block, 2 * g), mb = dnr_q4_scale_min(block, 2 * g + 1);
        return dnr_half(block.d) * (float(ma.x) * sa + float(mb.x) * sb)
             - dnr_half(block.dmin) * (float(ma.y) * u.ta + float(mb.y) * u.tb);
    }
};

struct rows_q8 {
    struct Unit { float4 x0, x1, x2, x3, x4, x5, x6, x7; };
    static inline Unit load(device const float *x, uint unit) {
        device const packed_float4 *xb = (device const packed_float4 *)x + 8 * unit;
        Unit u = { xb[0], xb[1], xb[2], xb[3], xb[4], xb[5], xb[6], xb[7] };
        return u;
    }
    // Unit u is block u. A block may start on any even byte, so nothing wider than 2 bytes is asked for at once.
    static inline float part(device const uchar *row, uint unit, thread const Unit &u) {
        device const uchar *block = row + unit * sizeof(dnr_q8_block);
        device const packed_ushort4 *q = (device const packed_ushort4 *)(block + 2);
        uint2 a = as_type<uint2>(ushort4(q[0])), b = as_type<uint2>(ushort4(q[1]));
        uint2 c = as_type<uint2>(ushort4(q[2])), d = as_type<uint2>(ushort4(q[3]));
        float s = dot(float4(as_type<char4>(a.x)), u.x0) + dot(float4(as_type<char4>(a.y)), u.x1)
                + dot(float4(as_type<char4>(b.x)), u.x2) + dot(float4(as_type<char4>(b.y)), u.x3)
                + dot(float4(as_type<char4>(c.x)), u.x4) + dot(float4(as_type<char4>(c.y)), u.x5)
                + dot(float4(as_type<char4>(d.x)), u.x6) + dot(float4(as_type<char4>(d.y)), u.x7);
        return dnr_half(*(device const ushort *)block) * s;
    }
};

struct rows_bf16 {
    typedef rows_q8::Unit Unit;
    static inline Unit load(device const float *x, uint unit) { return rows_q8::load(x, unit); }
    static inline float part(device const uchar *row, uint unit, thread const Unit &u) {
        device const packed_ushort4 *w = (device const packed_ushort4 *)(row + 64 * unit);
        return dot(dnr_row_bf16(w), u.x0) + dot(dnr_row_bf16(w + 1), u.x1) + dot(dnr_row_bf16(w + 2), u.x2)
             + dot(dnr_row_bf16(w + 3), u.x3) + dot(dnr_row_bf16(w + 4), u.x4) + dot(dnr_row_bf16(w + 5), u.x5)
             + dot(dnr_row_bf16(w + 6), u.x6) + dot(dnr_row_bf16(w + 7), u.x7);
    }
};

template <typename Format>
[[kernel]] void matmul_rows(device const uchar *weights [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant uint &inputs [[buffer(3)]],
                            constant uint &row_bytes [[buffer(4)]],
                            uint output [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint simdgroup [[simdgroup_index_in_threadgroup]],
                            uint thread_index [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[16];
    const uint units = inputs / 32;
    device const uchar *row = weights + ulong(output) * row_bytes;
    float sum = 0;
    for (uint unit = thread_index; unit < units; unit += threads) {
        typename Format::Unit u = Format::load(x, unit);
        sum += Format::part(row, unit, u);
    }
    // Only BF16 has rows that are not whole units.
    for (uint i = 32 * units + thread_index; i < inputs; i += threads) sum += dnr_bf16(((device const ushort *)row)[i]) * x[i];
    const float mine = simd_sum(sum);
    if (lane == 0) partial[simdgroup] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index != 0) return;
    float total = 0;
    for (uint i = 0; i < threads / 32; i++) total += partial[i];
    y[output] = total;
}

#define DNR_ROWS(format) \
    template [[host_name("matmul_rows_" #format)]] [[kernel]] \
    decltype(matmul_rows<rows_##format>) matmul_rows<rows_##format>;
DNR_ROWS(q4) DNR_ROWS(q8) DNR_ROWS(bf16)
