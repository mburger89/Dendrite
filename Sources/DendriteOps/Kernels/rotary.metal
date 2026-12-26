// Norm, rotary positions and storing, one head per threadgroup. A threadgroup is one simdgroup of 32 threads; thread
// `lane` holds elements lane, lane + 32, ... so both halves of a rotated pair (i and i + 32) are in one thread.
// The heads of a row are numbered: DNR_QUERY_HEADS of queries, then 4 of keys and 4 of values.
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
constant constexpr uint PER_KV = QUERY_HEADS / 4;    // query heads that read each key/value head

kernel void prepare_qkv(const device float* qg [[buffer(0)]],
                        const device float* k [[buffer(1)]],
                        const device float* v [[buffer(2)]],
                        const device float* query_weight [[buffer(3)]],
                        const device float* key_weight [[buffer(4)]],
                        const device float2* angles [[buffer(5)]],
                        device float* queries [[buffer(6)]],
                        device half* key_cache [[buffer(7)]],
                        device half* value_cache [[buffer(8)]],
                        constant PrepareParameters& p [[buffer(9)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]])
{
    const uint head = p.first_head + group.x;
    const uint row = group.y;
    const uint token = p.position + row;

    if (head >= QUERY_HEADS + 4) {  // Values are only stored.
        const uint kv = head - (QUERY_HEADS + 4);
        const device float* from = v + row * 1024 + kv * 256;
        device half* to = value_cache + (kv * p.capacity + token) * 256;
        for (uint j = 0; j < 8; j++) to[lane + 32 * j] = half(from[lane + 32 * j]);
        return;
    }

    const bool is_query = head < QUERY_HEADS;
    const device float* from = is_query ? qg + row * QUERY_HEADS * 512 + head * 512
                                        : k + row * 1024 + (head - QUERY_HEADS) * 256;
    const device float* weight = is_query ? query_weight : key_weight;
    float x[8];
    float squares = 0;
    for (uint j = 0; j < 8; j++) {
        x[j] = from[lane + 32 * j];
        squares += x[j] * x[j];
    }
    const float scale = rsqrt(simd_sum(squares) / 256.0f + p.epsilon);
    for (uint j = 0; j < 8; j++) x[j] *= scale * weight[lane + 32 * j];

    const float2 turn = angles[token * 32 + lane];  // (cos, sin)
    const float first = x[0];
    x[0] = first * turn.x - x[1] * turn.y;
    x[1] = first * turn.y + x[1] * turn.x;

    if (is_query) {
        // [kv head][row][PER_KV heads]: the order attention reads them in.
        device float* to = queries + ((head / PER_KV * p.rows + row) * PER_KV + head % PER_KV) * 256;
        for (uint j = 0; j < 8; j++) to[lane + 32 * j] = x[j];
    } else {
        device half* to = key_cache + ((head - QUERY_HEADS) * p.capacity + token) * 256;
        for (uint j = 0; j < 8; j++) to[lane + 32 * j] = half(x[j]);
    }
}
