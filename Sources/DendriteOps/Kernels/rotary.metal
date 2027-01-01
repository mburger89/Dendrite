// Biases, norm, rotary positions and storing, one head per threadgroup. A threadgroup is one simdgroup of 32 threads,
// each with HEAD_WIDTH / 32 values of a head; both values of a rotated pair are in one thread.
// The heads of a row are numbered: DNR_QUERY_HEADS of queries, then DNR_KV_HEADS of keys and as many of values.
//
// Compiled for a model's `AttentionShape`, and for whether it has biases (DNR_BIASES) and scales queries by position
// (DNR_QUERY_SCALE).
#include <metal_stdlib>
using namespace metal;

struct PrepareParameters {
    uint position;
    uint capacity;
    float epsilon;
    uint rows;
    uint first_head;
};

constant constexpr uint QUERY_HEADS = DNR_QUERY_HEADS;
constant constexpr uint KV_HEADS = DNR_KV_HEADS;
constant constexpr uint PER_KV = QUERY_HEADS / KV_HEADS;    // query heads that read each key/value head
constant constexpr uint WIDTH = DNR_HEAD_WIDTH;
constant constexpr uint ROTATED = DNR_ROTATED;
constant constexpr uint EACH = WIDTH / 32;    // values of a head in each thread
// A gated model's query multiply also gives the gates: per head the query, then the gate.
constant constexpr uint QUERY_STRIDE = DNR_GATE ? 2 * WIDTH : WIDTH;

// Which value of the head is the thread's j-th. Pairs of neighbours come in twos, so that both are in one thread.
static inline uint element(uint lane, uint j) {
#if DNR_NEIGHBOUR_PAIRS
    return 2 * lane + (j & 1) + 64 * (j >> 1);
#else
    return lane + 32 * j;
#endif
}

// The thread's k-th pair, pair lane + 32 k, turns by its angle. A macro, written out once or twice: as a loop or a
// function Qwen3.5's one pair compiles differently from before the other shapes.
#if DNR_NEIGHBOUR_PAIRS
#define FIRST_OF_PAIR(k) (2 * (k))
#define SECOND_OF_PAIR(k) (2 * (k) + 1)
#else
#define FIRST_OF_PAIR(k) (k)
#define SECOND_OF_PAIR(k) ((k) + ROTATED / 64)
#endif
#define TURN_PAIR(k)                                                                \
    {                                                                               \
        const float2 turn = angles[token * (ROTATED / 2) + lane + 32 * (k)];        \
        const float first = x[FIRST_OF_PAIR(k)];                                    \
        x[FIRST_OF_PAIR(k)] = first * turn.x - x[SECOND_OF_PAIR(k)] * turn.y;       \
        x[SECOND_OF_PAIR(k)] = first * turn.y + x[SECOND_OF_PAIR(k)] * turn.x;      \
    }

kernel void prepare_qkv(const device float* qg [[buffer(0)]],
                        const device float* k [[buffer(1)]],
                        const device float* v [[buffer(2)]],
#if DNR_NORMS
                        const device float* query_weight [[buffer(3)]],
                        const device float* key_weight [[buffer(4)]],
#endif
                        const device float2* angles [[buffer(5)]],
                        device float* queries [[buffer(6)]],
                        device half* key_cache [[buffer(7)]],
                        device half* value_cache [[buffer(8)]],
                        constant PrepareParameters& p [[buffer(9)]],
#if DNR_BIASES
                        const device float* query_bias [[buffer(10)]],
                        const device float* key_bias [[buffer(11)]],
                        const device float* value_bias [[buffer(12)]],
#endif
#if DNR_QUERY_SCALE
                        const device float* query_scale [[buffer(13)]],
#endif
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]])
{
    const uint head = p.first_head + group.x;
    const uint row = group.y;
    const uint token = p.position + row;

    if (head >= QUERY_HEADS + KV_HEADS) {  // Values are only stored.
        const uint kv = head - (QUERY_HEADS + KV_HEADS);
        const device float* from = v + row * KV_HEADS * WIDTH + kv * WIDTH;
        device half* to = value_cache + (kv * p.capacity + token) * WIDTH;
#if DNR_BIASES
        const device float* bias = value_bias + kv * WIDTH;
        for (uint j = 0; j < EACH; j++) to[lane + 32 * j] = half(from[lane + 32 * j] + bias[lane + 32 * j]);
#else
        for (uint j = 0; j < EACH; j++) to[lane + 32 * j] = half(from[lane + 32 * j]);
#endif
        return;
    }

    const bool is_query = head < QUERY_HEADS;
    const device float* from = is_query ? qg + row * QUERY_HEADS * QUERY_STRIDE + head * QUERY_STRIDE
                                        : k + row * KV_HEADS * WIDTH + (head - QUERY_HEADS) * WIDTH;
#if DNR_NORMS
    const device float* weight = is_query ? query_weight : key_weight;
    float squares = 0;
#endif
    float x[EACH];
#if DNR_BIASES
    const device float* bias = is_query ? query_bias + head * WIDTH : key_bias + (head - QUERY_HEADS) * WIDTH;
#endif
    for (uint j = 0; j < EACH; j++) {
        x[j] = from[element(lane, j)];
#if DNR_BIASES
        x[j] += bias[element(lane, j)];
#endif
#if DNR_NORMS
        squares += x[j] * x[j];
#endif
    }
#if DNR_NORMS
    const float scale = rsqrt(simd_sum(squares) / float(WIDTH) + p.epsilon);
    for (uint j = 0; j < EACH; j++) x[j] *= scale * weight[element(lane, j)];
#endif

    TURN_PAIR(0)    // (cos, sin) of the pair's angle
#if DNR_ROTATED == 128
    TURN_PAIR(1)
#endif

    if (is_query) {
#if DNR_QUERY_SCALE
        for (uint j = 0; j < EACH; j++) x[j] *= query_scale[token];
#endif
        // [kv head][row][PER_KV heads]: the order attention reads them in.
        device float* to = queries + ((head / PER_KV * p.rows + row) * PER_KV + head % PER_KV) * WIDTH;
        for (uint j = 0; j < EACH; j++) to[element(lane, j)] = x[j];
    } else {
        device half* to = key_cache + ((head - QUERY_HEADS) * p.capacity + token) * WIDTH;
        for (uint j = 0; j < EACH; j++) to[element(lane, j)] = half(x[j]);
    }
}
