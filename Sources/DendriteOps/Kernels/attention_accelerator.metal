// Causal attention for many query rows, with the matrix products on the neural accelerators of an M5 or newer.
// Compiled for a model's `AttentionShape`: DNR_QUERY_HEADS query heads over DNR_KV_HEADS key/value heads, each of
// DNR_HEAD_WIDTH values, and a gate or none (DNR_GATE).
//
// One threadgroup takes one key/value head and a tile of queries (they lie as [kv head][row][PER_KV heads][WIDTH], so any
// run of them is one matrix). It goes through the keys in steps: scores = queries x keys into threadgroup memory, turned
// there into weights against the largest score so far; the sums it already has are rescaled, and weights x values is
// added to them. The sums stay in a cooperative tensor, so keys and values are read once per tile of queries and
// there is nothing to join afterwards.
//
// The keys and values are halves, and the accelerators take a float left operand at a quarter of their speed. So the
// queries and the weights each go in twice, as their halves and as what that rounding took away, and the products add
// up in float.
//
// Two products run one after another into one cooperative tensor, for the scores and for the sums, with no barrier
// between them. The Metal Shading Language specification, 7.2, asks for a barrier before reading a result written to a
// tensor in threadgroup or device memory, and says none is needed for a cooperative tensor. `givesTheSameBitsEveryTime`
// holds the kernel to that: 200 runs of a step gave the same bits (M6). The barriers that are here come before each
// read of threadgroup memory, and before the cooperative tensors are stored or read element by element.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct accel_attention_shape {
    uint rows;
    uint position;
    uint capacity;
};

// The queries as halves, and behind them what that rounding took away.
kernel void attend_accel_queries(const device float *queries [[buffer(0)]], device half *halves [[buffer(1)]],
                                 constant uint &count [[buffer(2)]], uint at [[thread_position_in_grid]]) {
    const float exact = queries[at];
    const half high = half(exact);
    halves[at] = high;
    halves[count + at] = half(exact - float(high));
}

constant constexpr uint QUERY_HEADS = DNR_QUERY_HEADS;
constant constexpr uint PER_KV = QUERY_HEADS / DNR_KV_HEADS;    // query heads that read each key/value head
constant constexpr uint WIDTH = DNR_HEAD_WIDTH;

// One threadgroup's share: queries, keys a step, simdgroups. Attention.swift dispatches the same numbers. They were the
// fastest at depth on an M6 (docs/proof-results.md).
constant constexpr uint MT = 32;
constant constexpr uint KS = 192;
constant constexpr uint NSG = 8;
// The softmax of one query's step is shared by `SHARE` threads, a run of `RUN` times 4 keys each.
constant constexpr uint SHARE = NSG * 32 / MT;
constant constexpr uint RUN = KS / SHARE / 4;

constant float ACCEL_NO_SCORE = -1e30f;
#if DNR_HEAD_WIDTH == 256
constant float ACCEL_SCORE_SCALE = 1.0f / 16.0f;  // 1 / sqrt(256)
#elif DNR_HEAD_WIDTH == 128
constant float ACCEL_SCORE_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
#else
#error "no score scale for this head width"
#endif
// The weights are kept this much larger than exp(score - largest), so that small ones stay clear of a half's lowest
// numbers. It cancels when the sums are divided by the sum of the weights.
constant float WEIGHT_SCALE = 256.0f;

kernel void attend_accel(const device half *halves [[buffer(0)]],
                         const device half *keys [[buffer(1)]],
                         const device half *values [[buffer(2)]],
#if DNR_GATE
                         const device float *qg [[buffer(3)]],
#endif
                         device float *output [[buffer(4)]],
                         constant accel_attention_shape &p [[buffer(5)]],
                         uint2 at [[threadgroup_position_in_grid]],
                         uint me [[thread_index_in_threadgroup]]) {
    // A step's scores, and afterwards, in the same place, its weights.
    threadgroup float scores[MT * KS];
    threadgroup float partial[MT * SHARE];
    threadgroup float rescale[MT];
    threadgroup float totals[MT];

    const uint kv = at.y;
    const uint first_query = at.x * MT;
    const uint count = min(MT, p.rows * PER_KV - first_query);
    const uint last_key = p.position + (first_query + count - 1) / PER_KV + 1;

    constexpr auto score_descriptor = matmul2d_descriptor(MT, KS, WIDTH, false, true, false,
                                                          matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_descriptor, metal::execution_simdgroups<NSG>> score;
    constexpr auto sum_descriptor = matmul2d_descriptor(MT, WIDTH, static_cast<int>(metal::dynamic_extent), false, false,
                                                        false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<sum_descriptor, metal::execution_simdgroups<NSG>> gather;

    typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> stored;
    typedef tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> weighed;
    auto sum = gather.template get_destination_cooperative_tensor<weighed, stored, float>();
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (sum.is_valid_element(i)) sum[i] = 0;
    }

    // This thread's query, if the tile has one there, and its run of keys: how many keys the query may see, its largest
    // score so far and the sum of its weights. All threads of a query hold the same figures.
    const uint mine = me % MT, part = me / MT;
    const bool working = mine < count;
    const uint visible = p.position + (first_query + mine) / PER_KV + 1;
    const uint4 index = uint4(0, 1, 2, 3) + part * RUN * 4;
    float largest = ACCEL_NO_SCORE;
    float total = 0;

    const size_t q_at = (size_t(kv) * p.rows * PER_KV + first_query) * WIDTH;
    const size_t q_low = size_t(p.rows) * QUERY_HEADS * WIDTH;
    stored q_high((device half *)halves + q_at, dextents<int32_t, 2>(WIDTH, count));
    stored q_rest((device half *)halves + q_low + q_at, dextents<int32_t, 2>(WIDTH, count));
    const device half *key_head = keys + size_t(kv) * p.capacity * WIDTH;
    const device half *value_head = values + size_t(kv) * p.capacity * WIDTH;

    for (uint start = 0; start < last_key; start += KS) {
        const uint here = min(KS, last_key - start);
        stored k((device half *)key_head + size_t(start) * WIDTH, dextents<int32_t, 2>(WIDTH, here));
        auto s = score.template get_destination_cooperative_tensor<stored, stored, float>();
#pragma clang loop unroll(full)
        for (ushort i = 0; i < s.get_capacity(); ++i) {
            if (s.is_valid_element(i)) s[i] = 0;
        }
        score.run(q_high, k, s);
        score.run(q_rest, k, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> table(scores, dextents<int32_t, 2>(here, count),
                                                                             array<int, 2>({1, int(KS)}));
        s.store(table);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keys from `seen` on are later than the query's row, or past the last key: no score, no weight.
        const uint seen = visible > start ? min(here, visible - start) : 0;
        threadgroup float4 *row = reinterpret_cast<threadgroup float4 *>(scores + mine * KS) + part * RUN;
        float4 kept[RUN];
        if (working) {
            float4 best = ACCEL_NO_SCORE;
            for (uint i = 0; i < RUN; i++) {
                kept[i] = select(float4(ACCEL_NO_SCORE), row[i] * ACCEL_SCORE_SCALE, index + i * 4 < seen);
                best = max(best, kept[i]);
            }
            partial[part * MT + mine] = max(max(best.x, best.y), max(best.z, best.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float now = largest;
        if (working) {
            for (uint s = 0; s < SHARE; s++) now = max(now, partial[s * MT + mine]);
        }
        const float scale = exp(largest - now);
        largest = now;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Every score has been read, so the weights take the scores' place: their halves as one matrix of
        // [query][key], then what that rounding took away as a second one.
        threadgroup half4 *high = reinterpret_cast<threadgroup half4 *>(scores) + mine * KS / 4 + part * RUN;
        threadgroup half4 *rest = high + MT * KS / 4;
        if (working) {
            float4 added = 0;
            for (uint i = 0; i < RUN; i++) {
                const float4 weight = select(float4(0), WEIGHT_SCALE * exp(kept[i] - now), index + i * 4 < seen);
                const half4 h = half4(weight);
                const half4 l = half4(weight - float4(h));
                high[i] = h;
                rest[i] = l;
                added += float4(h) + float4(l);
            }
            partial[part * MT + mine] = added.x + added.y + added.z + added.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (working) {
            float added = 0;
            for (uint s = 0; s < SHARE; s++) added += partial[s * MT + mine];
            total = total * scale + added;
            if (part == 0) {
                rescale[mine] = scale;
                totals[mine] = total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) {
            if (!sum.is_valid_element(i)) continue;
            const uint m = sum.get_multidimensional_index(i)[1];
            if (m < count) sum[i] *= rescale[m];
        }
        stored v((device half *)value_head + size_t(start) * WIDTH, dextents<int32_t, 2>(WIDTH, here));
        for (uint half_of = 0; half_of < 2; half_of++) {
            weighed w(reinterpret_cast<threadgroup half *>(scores) + half_of * MT * KS,
                      dextents<int32_t, 2>(here, count), array<int, 2>({1, int(KS)}));
            gather.run(w, v, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Divide by the sum of the weights and apply the gate where there is one. Query i of this head is head PER_KV kv + i % PER_KV of row
    // i / PER_KV.
#pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        if (!sum.is_valid_element(i)) continue;
        const uint n = sum.get_multidimensional_index(i)[0], m = sum.get_multidimensional_index(i)[1];
        if (m >= count) continue;
        const uint q = first_query + m;
        const size_t head = size_t(q / PER_KV) * QUERY_HEADS + kv * PER_KV + q % PER_KV;
#if DNR_GATE
        output[head * WIDTH + n] = sum[i] / totals[m] / (1.0f + exp(-qg[head * 2 * WIDTH + WIDTH + n]));
#else
        output[head * WIDTH + n] = sum[i] / totals[m];
#endif
    }
}
