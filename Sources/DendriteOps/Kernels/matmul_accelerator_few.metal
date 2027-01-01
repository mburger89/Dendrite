// The accelerator path for few rows (1 to 16). Compiled after unpack.h.metal and large_inputs.h.metal.
//
// A first pass writes the activations once as halves, in the order the threads hold their weights in. Then one
// threadgroup makes a tile of 16 outputs for all rows. Its simdgroups take the inputs in turn, 128 at a time. A thread
// reads 32 weights of each of 2 output rows, unpacks them in registers and hands them to the matrix unit as a
// cooperative tensor: every weight is read and unpacked once, and nothing goes through threadgroup memory until the
// simdgroups' parts are added at the end.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace mpp::tensor_ops;

#define FEW_UNROLL _Pragma("clang loop unroll(full)")

// The inputs of one step, and the 32-weight steps each thread takes of one output row in it.
constant constexpr int few_k = 128;
constant constexpr int few_n = 16;
constant constexpr int few_steps = few_k / 16;

struct few_args {
    uint inputs;
    uint outputs;
    uint rows;
    uint row_bytes;
};

// Every thread holds, for each of its output rows, 32 weights of each step of `few_k` inputs. Which 32 is free, as long
// as it holds the same activations: a product does not care in which order its inputs are added. `f` is the thread's
// column group (0 to 3); `value(j, e)` is the input of the step's weight that sits at (j, e), j < 8, e < 4. Each format
// picks the arrangement that reads its bytes once.
struct few_iq4 {
    typedef half element;
    typedef dnr_iq4_block block;
    // Half `chunk & 1` of a block is four sub-blocks, one per column group: 16 bytes, low nibbles then high ones.
    static uint input(uint chunk, uint f, uint j, uint e) {
        return (chunk >> 1) * 256 + 32 * (4 * (chunk & 1) + f) + 4 * j + e;
    }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        device const block &bl = *reinterpret_cast<device const block *>(row + (chunk >> 1) * sizeof(block));
        uint sb = 4 * (chunk & 1) + f;
        float scale = dnr_iq4_scale(bl, sb);
        uint4 words = uint4(*reinterpret_cast<device const packed_uint4 *>(bl.qs + 16 * sb));
        FEW_UNROLL for (uint j = 0; j < 8; j++) {
            uint4 q = (uint4(as_type<uchar4>(words[j & 3])) >> (j < 4 ? 0 : 4)) & 15;
            float4 v = scale * float4(dnr_iq4_table[q.x], dnr_iq4_table[q.y], dnr_iq4_table[q.z], dnr_iq4_table[q.w]);
            FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = half(v[e]);
        }
    }
};

struct few_q4 {
    typedef half element;
    typedef dnr_q4_block block;
    // As Q5_K below: a column group takes 16 bytes and both their nibbles.
    static uint input(uint chunk, uint f, uint j, uint e) {
        uint g = 2 * (chunk & 1) + f / 2, l = 16 * (f & 1) + 4 * (j & 3) + e;
        return (chunk >> 1) * 256 + 64 * g + 32 * (j >> 2) + l;
    }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        device const block &bl = *reinterpret_cast<device const block *>(row + (chunk >> 1) * sizeof(block));
        uint g = 2 * (chunk & 1) + f / 2, first = 16 * (f & 1);
        float d = dnr_half(bl.d), dmin = dnr_half(bl.dmin);
        uint2 sm0 = dnr_q4_scale_min(bl, 2 * g), sm1 = dnr_q4_scale_min(bl, 2 * g + 1);
        float2 scales = d * float2(sm0.x, sm1.x), mins = dmin * float2(sm0.y, sm1.y);
        uint4 words = uint4(*reinterpret_cast<device const packed_uint4 *>(bl.qs + 32 * g + first));
        FEW_UNROLL for (uint j = 0; j < 8; j++) {
            uint half_ = j >> 2;
            uint4 q = (uint4(as_type<uchar4>(words[j & 3])) >> (4 * half_)) & 15;
            float4 v = scales[half_] * float4(q) - mins[half_];
            FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = half(v[e]);
        }
    }
};

struct few_q8 {
    typedef half element;
    typedef dnr_q8_block block;
    // A chunk is four blocks, one for each column group, and a thread takes all 32 weights of its block.
    static uint input(uint chunk, uint f, uint j, uint e) { return chunk * few_k + 32 * f + 4 * j + e; }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        uint at = 4 * chunk + f;
        // A row need not fill the last chunk. There are no weights there, and the activations are zeros.
        if (32 * at >= inputs) {
            FEW_UNROLL for (uint j = 0; j < 8; j++) {
                FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = 0.0h;
            }
            return;
        }
        // Blocks of 34 bytes start on any even byte, so nothing wider than 2 bytes is asked for.
        device const block &bl = *reinterpret_cast<device const block *>(row + at * sizeof(block));
        float d = dnr_half(bl.d);
        device const packed_char4 *q = reinterpret_cast<device const packed_char4 *>(bl.qs);
        FEW_UNROLL for (uint j = 0; j < 8; j++) {
            float4 v = d * float4(char4(q[j]));
            FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = half(v[e]);
        }
    }
};

struct few_q5 {
    typedef half element;
    typedef dnr_q5_block block;
    // A column group takes 16 low-nibble bytes and both their nibbles: 16 weights of sub-block 2g and 16 of 2g + 1.
    static uint input(uint chunk, uint f, uint j, uint e) {
        uint g = 2 * (chunk & 1) + f / 2, l = 16 * (f & 1) + 4 * (j & 3) + e;
        return (chunk >> 1) * 256 + 64 * g + 32 * (j >> 2) + l;
    }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        device const block &bl = *reinterpret_cast<device const block *>(row + (chunk >> 1) * sizeof(block));
        uint g = 2 * (chunk & 1) + f / 2, first = 16 * (f & 1);
        float d = dnr_half(bl.d), dmin = dnr_half(bl.dmin);
        // One scale and minimum for each of the group's two sub-blocks, read once.
        uint2 sm0 = dnr_q5_scale_min(bl, 2 * g), sm1 = dnr_q5_scale_min(bl, 2 * g + 1);
        float2 scales = d * float2(sm0.x, sm1.x), mins = dmin * float2(sm0.y, sm1.y);
        uint4 low = uint4(*reinterpret_cast<device const packed_uint4 *>(bl.ql + 32 * g + first));
        uint4 high = uint4(*reinterpret_cast<device const packed_uint4 *>(bl.qh + first));
        FEW_UNROLL for (uint j = 0; j < 8; j++) {
            uint half_ = j >> 2;
            uint4 q = ((uint4(as_type<uchar4>(low[j & 3])) >> (4 * half_)) & 15)
                | (((uint4(as_type<uchar4>(high[j & 3])) >> (2 * g + half_)) & 1) << 4);
            float4 v = scales[half_] * float4(q) - mins[half_];
            FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = half(v[e]);
        }
    }
};

struct few_q6 {
    typedef half element;
    typedef dnr_q6_block block;
    // A chunk is half `chunk & 1` of a block; a column group takes 8 of its 32 l, with all four weights of each l.
    static uint input(uint chunk, uint f, uint j, uint e) {
        return (chunk >> 1) * 256 + 128 * (chunk & 1) + 32 * (j >> 1) + 8 * f + 4 * (j & 1) + e;
    }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        device const block &bl = *reinterpret_cast<device const block *>(row + (chunk >> 1) * sizeof(block));
        uint h = chunk & 1;
        float d = dnr_half(bl.d);
        uint2 a, c, high;
        FEW_UNROLL for (uint t = 0; t < 2; t++) {
            a[t] = as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4 *>(bl.ql + 64 * h + 8 * f + 4 * t)));
            c[t] = as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4 *>(bl.ql + 64 * h + 32 + 8 * f + 4 * t)));
            high[t] = as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4 *>(bl.qh + 32 * h + 8 * f + 4 * t)));
        }
        FEW_UNROLL for (uint j = 0; j < 8; j++) {
            uint quarter = j >> 1, t = j & 1;
            uint4 q = ((uint4(as_type<uchar4>((quarter & 1) ? c[t] : a[t])) >> (4 * (quarter >> 1))) & 15)
                | (((uint4(as_type<uchar4>(high[t])) >> (2 * quarter)) & 3) << 4);
            float scale = d * float(bl.scales[8 * h + 2 * quarter + f / 2]);
            float4 v = scale * float4(int4(q) - 32);
            FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = half(v[e]);
        }
    }
};

// Plain floats, for completeness. Their inputs need not be a multiple of anything.
struct few_f32 {
    typedef half element;
    static uint input(uint chunk, uint f, uint j, uint e) { return chunk * few_k + 32 * f + 4 * j + e; }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        device const float *w = reinterpret_cast<device const float *>(row);
        FEW_UNROLL for (uint j = 0; j < few_steps; j++) {
            uint first = input(chunk, f, j, 0);
            FEW_UNROLL for (uint e = 0; e < 4; e++) {
                b[(few_n / 2) * j + 4 * nq + e] = first + e < inputs ? half(w[first + e]) : 0.0h;
            }
        }
    }
};

// BF16 weights are not unpacked: the matrix unit takes them as they are beside half activations, and a half could not
// hold all of them.
struct few_bf16 {
    typedef bfloat element;
    static uint input(uint chunk, uint f, uint j, uint e) { return few_f32::input(chunk, f, j, e); }
    template <typename Tensor>
    static inline void weights(device const uchar *row, uint inputs, uint chunk, uint f, uint nq, thread Tensor &b) {
        device const ushort *w = reinterpret_cast<device const ushort *>(row);
        FEW_UNROLL for (uint j = 0; j < few_steps; j++) {
            uint first = input(chunk, f, j, 0);
            // All four together where the row has them, which is everywhere but at the end of an unusual width.
            ushort4 bits = 0;
            if (first + 4 <= inputs) {
                bits = ushort4(*reinterpret_cast<device const packed_ushort4 *>(w + first));
            } else {
                for (uint e = 0; e < 4; e++) bits[e] = first + e < inputs ? w[first + e] : 0;
            }
            FEW_UNROLL for (uint e = 0; e < 4; e++) b[(few_n / 2) * j + 4 * nq + e] = as_type<bfloat>(bits[e]);
        }
    }
};

// Activations go in as halves, and that rounding alone costs about as much accuracy as the half weights. So with 8
// token rows or fewer each row goes in twice, as half(x) and as what that rounding took away, and the two results are
// added in float. A tile costs the same for 8 rows as for 16. With 9 to 16 rows each goes in once, which is what the
// many-row path does at every row count, and the results are as accurate as that path's.
//
// The activations of one step are a `few_k x M` block of halves, `M` rows rounded up to 8 or 16 with zeros. A thread
// holds its weights in the order b[8j + 4nq + e]: they are the step's inputs 16j + c + e, c being its column group's
// first column (0, 4, 8 or 12). So the activation at (column 16j + c + e) is the one of the weight at (j, e).
//
// `Large` rows are scaled on the way, by the powers of two that `matmul_few_exponents` wrote down.
template <typename Format, int M, bool Large>
__attribute__((always_inline))
static inline void few_order(device const float *x, device half *ordered, constant few_args &args,
                             device const uint *exponents, uint3 at) {
    uint quad = at.x, m = at.y, chunk = at.z;
    uint j = quad / 4, f = quad % 4;
    // With 8 rows or fewer, rows 8 to 15 carry what rounding rows 0 to 7 took away.
    bool low = args.rows <= 8 && m >= 8;
    uint row = low ? m - 8 : m;
    half4 v = 0;
    if (row < args.rows) {
        float scale = 1;
        if constexpr (Large) scale = dnr_scale_down(exponents[row]);
        for (uint e = 0; e < 4; e++) {
            uint from = Format::input(chunk, f, j, e);
            if (from >= args.inputs) continue;
            float exact = x[row * args.inputs + from];
            if constexpr (Large) exact *= scale;
            v[e] = half(exact);
            if (low) v[e] = half(exact - float(v[e]));
        }
    }
    *reinterpret_cast<device packed_half4 *>(ordered + (chunk * M + m) * few_k + 4 * quad) = v;
}

template <typename Format, int M>
[[kernel]] void matmul_few_order(device const float *x [[buffer(0)]], device half *ordered [[buffer(1)]],
                                 constant few_args &args [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    few_order<Format, M, false>(x, ordered, args, nullptr, at);
}

template <typename Format, int M>
[[kernel]] void matmul_few_order_large(device const float *x [[buffer(0)]], device half *ordered [[buffer(1)]],
                                       constant few_args &args [[buffer(2)]], device const uint *exponents [[buffer(3)]],
                                       uint3 at [[thread_position_in_grid]]) {
    few_order<Format, M, true>(x, ordered, args, exponents, at);
}

// The exponent of each row (see large_inputs.h.metal), one threadgroup per row.
kernel void matmul_few_exponents(device const float *x [[buffer(0)]], device uint *exponents [[buffer(1)]],
                                 constant few_args &args [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                                 uint me [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    device const float *from = x + size_t(row) * args.inputs;
    uint seen = 0;
    for (uint i = me; i < args.inputs; i += threads) seen = max(seen, dnr_size(from[i]));
    threadgroup uint parts[8];
    uint exponent = dnr_row_exponent(seen, parts, sg, sgs, lane);
    if (me == 0) exponents[row] = exponent;
}

// The results of the scaled rows back, one threadgroup per row.
kernel void matmul_few_scale_back(device float *y [[buffer(0)]], device const uint *exponents [[buffer(1)]],
                                  constant few_args &args [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                                  uint me [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    dnr_scale_back(y + size_t(row) * args.outputs, args.outputs, exponents[row], me, threads);
}

// The matrix operation of one step: `M` rows of activations by `few_k` inputs by `few_n` outputs.
template <int M>
constexpr matmul2d_descriptor few_descriptor() {
    return matmul2d_descriptor(M, few_n, few_k, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
}

// How the right operand's cooperative tensor, which holds the weights, is spread over a simdgroup is implementation
// defined. This writes down what it is on this GPU: for every lane and each of its `slots` elements whether it is valid,
// its input and its output, and the tensor's capacity. MatMulAcceleratorFew compares it with what `matmul_few` assumes.
template <typename Element>
[[kernel]] void matmul_few_layout(device uint4 *table [[buffer(0)]], constant uint &slots [[buffer(1)]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto descriptor = few_descriptor<16>();
    matmul2d<descriptor, execution_simdgroup> op;
    auto b = op.template get_right_input_cooperative_tensor<half, Element, float>();
    for (ushort i = 0; i < slots; i++) {
        uint4 element = uint4(0, 0, 0, b.get_capacity());
        if (i < b.get_capacity() && b.is_valid_element(i)) {
            auto at = b.get_multidimensional_index(i);
            element = uint4(1, at[0], at[1], b.get_capacity());
        }
        table[lane * slots + i] = element;
    }
}
template [[host_name("matmul_few_layout")]] [[kernel]] void matmul_few_layout<half>(device uint4 *, constant uint &, uint);
template [[host_name("matmul_few_layout_bf16")]] [[kernel]] void matmul_few_layout<bfloat>(device uint4 *, constant uint &,
                                                                                         uint);

// The end of both kernels below: adds the simdgroups' parts and writes the tile's results.
// Inlined by force: left to itself the compiler makes it a function of its own, which it was not before.
template <int M, typename Sums>
__attribute__((always_inline))
static inline void few_add(thread Sums &c, device float *y, constant few_args &args, threadgroup float *parts,
                           uint tile, uint sg, uint sgs, uint tid, uint threads) {
    FEW_UNROLL for (ushort i = 0; i < c.get_capacity(); i++) {
        if (c.is_valid_element(i)) {
            uint n = c.get_multidimensional_index(i)[0], m = c.get_multidimensional_index(i)[1];
            parts[(sg * M + m) * few_n + n] = c[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint at = tid; at < args.rows * few_n; at += threads) {
        uint n = tile * few_n + at % few_n;
        if (n >= args.outputs) continue;
        float sum = 0;
        for (uint s = 0; s < sgs; s++) sum += parts[s * M * few_n + at];
        // The second copies' results.
        for (uint s = 0; s < sgs && args.rows <= 8; s++) sum += parts[s * M * few_n + at + 8 * few_n];
        y[(at / few_n) * args.outputs + n] = sum;
    }
}

template <typename Format, int M>
[[kernel]] void matmul_few(device const uchar *weights [[buffer(0)]], const device half *ordered [[buffer(1)]],
                           device float *y [[buffer(2)]], constant few_args &args [[buffer(3)]],
                           threadgroup float *parts [[threadgroup(0)]],
                           uint tile [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                           uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    constexpr auto descriptor = few_descriptor<M>();
    matmul2d<descriptor, execution_simdgroup> op;
    typedef tensor<device half, extents<int, few_k, M>, tensor_inline> activations;
    auto b = op.template get_right_input_cooperative_tensor<half, typename Format::element, float>();
    auto c = op.template get_destination_cooperative_tensor<activations, decltype(b), float>();
    FEW_UNROLL for (ushort i = 0; i < c.get_capacity(); i++) c[i] = 0;

    // Which column group and which first row of the tile this thread holds. Its other weights follow at fixed steps:
    // b[8j + 4nq + e] is (input 16j + 4f + e, output lane_row + 8nq).
    uint f = b.get_multidimensional_index(ushort(0))[0] / 4;
    uint lane_row = b.get_multidimensional_index(ushort(0))[1];

    for (uint chunk = sg; chunk * few_k < args.inputs; chunk += sgs) {
        FEW_UNROLL for (uint nq = 0; nq < few_n / 8; nq++) {
            uint n = min(tile * few_n + lane_row + 8 * nq, args.outputs - 1);
            device const uchar *row = weights + size_t(n) * args.row_bytes;
            Format::weights(row, args.inputs, chunk, f, nq, b);
        }
        activations a(const_cast<device half *>(ordered) + size_t(chunk) * M * few_k, extents<int, few_k, M>());
        op.run(a, b, c);
    }

    few_add<M>(c, y, args, parts, tile, sg, sgs, tid, threads);
}

// The activations are always 16 rows: up to 16 token rows, or up to 8 sent twice.
#define FEW_KERNEL(format) \
    template [[host_name("matmul_few_order_" #format)]] [[kernel]] void matmul_few_order<few_##format, 16>( \
        device const float *, device half *, constant few_args &, uint3); \
    template [[host_name("matmul_few_order_large_" #format)]] [[kernel]] void matmul_few_order_large<few_##format, 16>( \
        device const float *, device half *, constant few_args &, device const uint *, uint3); \
    template [[host_name("matmul_few_" #format)]] [[kernel]] void matmul_few<few_##format, 16>( \
        device const uchar *, const device half *, device float *, constant few_args &, threadgroup float *, \
        uint, uint, uint, uint, uint);
FEW_KERNEL(iq4) FEW_KERNEL(q4) FEW_KERNEL(q5) FEW_KERNEL(q6) FEW_KERNEL(q8) FEW_KERNEL(f32) FEW_KERNEL(bf16)
