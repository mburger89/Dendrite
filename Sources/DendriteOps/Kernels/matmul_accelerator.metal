// Kernels of the accelerator path, for many rows. Compiled after unpack.h.metal and large_inputs.h.metal.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct accel_shape {
    uint inputs, outputs, rows;
};

// The type of the weights as its number in GGUF. MatMulAccelerator.swift refuses any other than these; BF16 has a
// kernel of its own below, which unpacks nothing.
constant int accel_type [[function_constant(0)]];
constant int ACCEL_F32 = 0, ACCEL_Q8_0 = 8, ACCEL_Q4_K = 12, ACCEL_Q5_K = 13, ACCEL_Q6_K = 14, ACCEL_IQ4_XS = 23;

// 32 consecutive weights of one output row, from input `first` (a multiple of 32). Of F32, `count` may be fewer.
static inline void accel_unpack(device const uchar *row, uint first, uint count, threadgroup half *out) {
    uint block = first / 256, part = (first % 256) / 32;
    threadgroup half4 *o = (threadgroup half4 *)out;
    if (accel_type == ACCEL_F32) {
        device const float *f = (device const float *)row;
        for (uint i = 0; i < count; i++) out[i] = half(f[first + i]);
    }
    if (accel_type == ACCEL_Q8_0) {  // a block of 34 bytes, which may start on any even byte
        device const dnr_q8_block &b = ((device const dnr_q8_block *)row)[first / 32];
        float d = dnr_half(b.d);
        device const packed_char4 *q = (device const packed_char4 *)b.qs;
        for (uint j = 0; j < 8; j++) o[j] = half4(d * float4(char4(q[j])));
    }
    if (accel_type == ACCEL_IQ4_XS) {
        device const dnr_iq4_block &b = ((device const dnr_iq4_block *)row)[block];
        float s = dnr_iq4_scale(b, part);
        device const packed_uchar4 *q = (device const packed_uchar4 *)(b.qs + 16 * part);
        for (uint j = 0; j < 4; j++) {
            uchar4 v = q[j], l = v & uchar4(15), h = v >> 4;
            o[j] = half4(s * float4(dnr_iq4_table[l.x], dnr_iq4_table[l.y], dnr_iq4_table[l.z], dnr_iq4_table[l.w]));
            o[4 + j] = half4(s * float4(dnr_iq4_table[h.x], dnr_iq4_table[h.y], dnr_iq4_table[h.z], dnr_iq4_table[h.w]));
        }
    }
    if (accel_type == ACCEL_Q4_K) {
        device const dnr_q4_block &b = ((device const dnr_q4_block *)row)[block];
        uint2 sm = dnr_q4_scale_min(b, part);
        float scale = dnr_half(b.d) * float(sm.x), least = dnr_half(b.dmin) * float(sm.y);
        uint group = part / 2, high = part & 1;
        device const packed_uchar4 *q = (device const packed_uchar4 *)(b.qs + 32 * group);
        for (uint j = 0; j < 8; j++) o[j] = half4(scale * float4((uchar4(q[j]) >> (4 * high)) & uchar4(15)) - least);
    }
    if (accel_type == ACCEL_Q5_K) {
        device const dnr_q5_block &b = ((device const dnr_q5_block *)row)[block];
        uint2 sm = dnr_q5_scale_min(b, part);
        float scale = dnr_half(b.d) * float(sm.x), least = dnr_half(b.dmin) * float(sm.y);
        uint group = part / 2, high = part & 1;
        device const packed_uchar4 *ql = (device const packed_uchar4 *)(b.ql + 32 * group);
        device const packed_uchar4 *qh = (device const packed_uchar4 *)b.qh;
        for (uint j = 0; j < 8; j++) {
            uchar4 low = (uchar4(ql[j]) >> (4 * high)) & uchar4(15);
            uchar4 top = (uchar4(qh[j]) >> (2 * group + high)) & uchar4(1);
            o[j] = half4(scale * float4(low | (top << 4)) - least);
        }
    }
    if (accel_type == ACCEL_Q6_K) {
        device const dnr_q6_block &b = ((device const dnr_q6_block *)row)[block];
        float d = dnr_half(b.d);
        uint h = part / 4, quarter = part % 4;
        device const packed_uchar4 *ql = (device const packed_uchar4 *)(b.ql + 64 * h + 32 * (quarter & 1));
        device const packed_uchar4 *qh = (device const packed_uchar4 *)(b.qh + 32 * h);
        float2 scales = d * float2(b.scales[2 * part], b.scales[2 * part + 1]);
        for (uint j = 0; j < 8; j++) {
            uchar4 low = (uchar4(ql[j]) >> (4 * (quarter >> 1))) & uchar4(15);
            uchar4 top = (uchar4(qh[j]) >> (2 * quarter)) & uchar4(3);
            o[j] = half4(scales[j / 4] * float4(int4(low | (top << 4)) - 32));
        }
    }
}

// The activations as half. The accelerators take a float left operand at a quarter of their speed.
kernel void accel_half(device const float *x [[buffer(0)]], device half *out [[buffer(1)]],
                       uint at [[thread_position_in_grid]]) {
    out[at] = half(x[at]);
}

// `accel_half` for large inputs (see large_inputs.h.metal): one threadgroup per row. It converts the row while it looks
// for the largest value, so that a row that needs no scaling, which is nearly every row, is read once. A row that does
// is converted again.
kernel void accel_half_large(device const float *x [[buffer(0)]], device half *out [[buffer(1)]],
                             device uint *exponents [[buffer(2)]], constant uint &inputs [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *from = x + size_t(row) * inputs;
    device half *to = out + size_t(row) * inputs;
    uint seen = 0;
    for (uint i = me; i < inputs; i += threads) {
        float value = from[i];
        seen = max(seen, dnr_size(value));
        to[i] = half(value);
    }
    threadgroup uint parts[8];
    uint exponent = dnr_row_exponent(seen, parts, sg, sgs, lane);
    if (me == 0) exponents[row] = exponent;
    if (exponent == 0) return;
    float scale = dnr_scale_down(exponent);
    for (uint i = me; i < inputs; i += threads) to[i] = half(from[i] * scale);
}

// The results of the scaled rows back, one threadgroup per row.
kernel void accel_scale_back(device float *y [[buffer(0)]], device const uint *exponents [[buffer(1)]],
                             constant uint &outputs [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                             uint me [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    dnr_scale_back(y + size_t(row) * outputs, outputs, exponents[row], me, threads);
}

// Y[rows][outputs] = X[rows][inputs] · W[outputs][inputs]ᵀ, a tile of MT × NT per threadgroup. The threadgroups
// are numbered along the token rows first, so that those running together read the same weights.
//
// MT token rows × NT output columns per threadgroup, the weights of KT inputs at a time unpacked into threadgroup
// memory, NSG simdgroups sharing one matrix operation.
template <int MT, int NT, int KT, int NSG>
[[kernel]] void matmul_accel(constant accel_shape &shape [[buffer(0)]],
                         constant uint &rowBytes [[buffer(2)]], device const uchar *weights [[buffer(3)]],
                         device const half *x [[buffer(4)]], device float *y [[buffer(5)]],
                         threadgroup half *tile [[threadgroup(0)]], uint2 at [[threadgroup_position_in_grid]],
                         uint me [[thread_index_in_threadgroup]]) {
    uint m0 = at.x * MT, n0 = at.y * NT;
    int nn = min(uint(NT), shape.outputs - n0), mm = min(uint(MT), shape.rows - m0);

    constexpr auto descriptor = matmul2d_descriptor(MT, NT, KT, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, metal::execution_simdgroups<NSG>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> xs((device half *)x,
                                                                dextents<int32_t, 2>(shape.inputs, mm));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> wt(tile, dextents<int32_t, 2>(KT, nn));
    auto sum = op.template get_destination_cooperative_tensor<decltype(xs), decltype(wt), float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) sum[i] = 0;
    }

    for (uint k0 = 0; k0 < shape.inputs; k0 += KT) {
        uint ks = min(uint(KT), shape.inputs - k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = me; c < NT * ((KT + 31) / 32); c += NSG * 32) {
            uint row = c / ((KT + 31) / 32), k = 32 * (c % ((KT + 31) / 32));
            if (int(row) >= nn || k >= ks) continue;
            accel_unpack(weights + size_t(n0 + row) * rowBytes, k0 + k, min(32u, ks - k), tile + row * KT + k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> xk(
            (device half *)x + size_t(m0) * shape.inputs + k0, dextents<int32_t, 2>(ks, mm),
            array<int, 2>({1, int(shape.inputs)}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> wk(tile, dextents<int32_t, 2>(ks, nn),
                                                                        array<int, 2>({1, KT}));
        op.run(xk, wk, sum);
    }

    // The four simdgroups computed the sums together. Without this barrier a simdgroup can store its part before
    // the others are done with it, and some values are then wrong, differently from run to run.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> out(y + size_t(m0) * shape.outputs + n0,
                                                                 dextents<int32_t, 2>(nn, mm),
                                                                 array<int, 2>({1, int(shape.outputs)}));
    sum.store(out);
}

// BF16 weights go into the matrix unit as they are in the file: it takes them beside half activations, and a half
// could not hold all of them. So there is nothing to unpack and no threadgroup memory.
template <int MT, int NT, int KT, int NSG>
[[kernel]] void matmul_accel_bfloat(constant accel_shape &shape [[buffer(0)]], device const bfloat *weights [[buffer(3)]],
                                    device const half *x [[buffer(4)]], device float *y [[buffer(5)]],
                                    uint2 at [[threadgroup_position_in_grid]]) {
    uint m0 = at.x * MT, n0 = at.y * NT;
    int nn = min(uint(NT), shape.outputs - n0), mm = min(uint(MT), shape.rows - m0);

    constexpr auto descriptor = matmul2d_descriptor(MT, NT, KT, false, true, false,
                                                    matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, metal::execution_simdgroups<NSG>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> xs((device half *)x,
                                                                dextents<int32_t, 2>(shape.inputs, mm));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ws((device bfloat *)weights,
                                                                  dextents<int32_t, 2>(shape.inputs, nn));
    auto sum = op.template get_destination_cooperative_tensor<decltype(xs), decltype(ws), float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) sum[i] = 0;
    }

    for (uint k0 = 0; k0 < shape.inputs; k0 += KT) {
        uint ks = min(uint(KT), shape.inputs - k0);
        // The specification asks for no barrier between two `run` calls into one cooperative tensor, and
        // `attention_accelerator.metal` has none. This one stays for speed: the product was faster with it (M6,
        // `dendrite-proof matmul --rows 512` on a BF16 output table: 56 to 60 ms against 77 to 79); why is not known.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> xk(
            (device half *)x + size_t(m0) * shape.inputs + k0, dextents<int32_t, 2>(ks, mm),
            array<int, 2>({1, int(shape.inputs)}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> wk(
            (device bfloat *)weights + size_t(n0) * shape.inputs + k0, dextents<int32_t, 2>(ks, nn),
            array<int, 2>({1, int(shape.inputs)}));
        op.run(xk, wk, sum);
    }

    // As above: the simdgroups computed the sums together.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> out(y + size_t(m0) * shape.outputs + n0,
                                                                 dextents<int32_t, 2>(nn, mm),
                                                                 array<int, 2>({1, int(shape.outputs)}));
    sum.store(out);
}

// The tiles by row count; MatMulAccelerator.swift picks one.
#define DNR_ACCEL_TILE(MT, NT, KT, NSG) \
    template [[host_name("matmul_accel_" #MT)]] [[kernel]] decltype(matmul_accel<MT, NT, KT, NSG>) matmul_accel<MT, NT, KT, NSG>; \
    template [[host_name("matmul_accel_bf16_" #MT)]] [[kernel]] \
    decltype(matmul_accel_bfloat<MT, NT, KT, NSG>) matmul_accel_bfloat<MT, NT, KT, NSG>;
DNR_ACCEL_TILE(32, 64, 64, 2)
DNR_ACCEL_TILE(64, 64, 64, 2)
DNR_ACCEL_TILE(128, 32, 128, 4)
DNR_ACCEL_TILE(256, 32, 128, 4)
