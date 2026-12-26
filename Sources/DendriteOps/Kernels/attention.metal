// Causal attention with an online softmax.
//
// Compiled for a model's head counts (`HeadCounts`): DNR_QUERY_HEADS query heads over 4 key/value heads.
//
// One `attend` threadgroup takes one key/value head, a block of query rows (PER_KV query heads each) and a chunk of the
// stored keys. The queries lie as [kv head][row][PER_KV heads][256], so a block's queries are neighbours and its tiles
// of 8 load straight from them, in float. Rounded to half, as llama.cpp does it, the result moves by up to 4e-4.
// It goes through the keys in steps: score a step with 8x8 simdgroup matrices (queries x keys), turn the
// scores into weights against the largest score so far (threadgroup memory), rescale the sums it already has, and add
// weights x values. Every simdgroup keeps its own 8x8 tiles of the sums in registers from start to end.
// `attend_merge` joins the chunks and applies the gate.
#include <metal_stdlib>
using namespace metal;

struct AttentionParameters {
    uint rows;
    uint position;
    uint capacity;
    uint rows_per_block;
    uint blocks;
    uint chunks;
    uint keys_per_chunk;
    uint keys_per_step;
    uint queries_per_unit;
};

constant constexpr uint QUERY_HEADS = DNR_QUERY_HEADS;
constant constexpr uint PER_KV = QUERY_HEADS / 4;    // query heads that read each key/value head
constant float NO_SCORE = -1e30f;
constant float SCORE_SCALE = 1.0f / 16.0f;  // 1 / sqrt(256)

kernel void attend(const device float* queries [[buffer(0)]],
                   const device half* keys [[buffer(1)]],
                   const device half* values [[buffer(2)]],
                   device float* sums [[buffer(3)]],
                   device float2* statistics [[buffer(4)]],
                   constant AttentionParameters& p [[buffer(5)]],
                   uint3 unit_position [[threadgroup_position_in_grid]],
                   uint thread_index [[thread_index_in_threadgroup]],
                   uint3 group_size [[threads_per_threadgroup]],
                   uint group [[simdgroup_index_in_threadgroup]],
                   uint groups [[simdgroups_per_threadgroup]])
{
    threadgroup float scores[32 * 64];
    threadgroup float rescale[4 * 64];
    const uint threads = group_size.x;

    const uint chunk = unit_position.x;
    const uint block = unit_position.y;
    const uint kv = unit_position.z;
    const uint first_row = block * p.rows_per_block;
    const uint block_rows = min(p.rows_per_block, p.rows - first_row);
    const uint count = block_rows * PER_KV;     // Queries that exist: row by row, PER_KV heads each.
    const uint tiles = (count + 7) / 8;         // Tiles of 8 queries.
    const uint padded = tiles * 8;             // The last tile may read a few queries past the block; unused.
    const uint step = p.keys_per_step;

    const device float* q = queries + (kv * p.rows + first_row) * PER_KV * 256;
    for (uint i = thread_index; i < tiles * 64; i += threads) rescale[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // This thread's query, if it has one: the keys it may see, its largest score and the sum of its weights.
    const uint visible = p.position + first_row + thread_index / PER_KV + 1;
    float largest = NO_SCORE;
    float total = 0;

    simdgroup_float8x8 part[64];
    const uint all_parts = tiles * 32;
    for (uint t = group, i = 0; t < all_parts; t += groups, i++) part[i] = make_filled_simdgroup_matrix<float, 8, 8>(0);

    const device half* key_head = keys + kv * p.capacity * 256;
    const device half* value_head = values + kv * p.capacity * 256;
    const uint first_key = chunk * p.keys_per_chunk;
    const uint last_key = min(first_key + p.keys_per_chunk, p.position + first_row + block_rows);

    for (uint start = first_key; start < last_key; start += step) {
        const uint here = min(step, last_key - start);
        const uint key_tiles = (here + 7) / 8;

        for (uint t = group; t < tiles * key_tiles; t += groups) {
            const uint qt = t / key_tiles;
            const uint kt = t % key_tiles;
            simdgroup_float8x8 score = make_filled_simdgroup_matrix<float, 8, 8>(0);
            for (uint d = 0; d < 256; d += 8) {
                simdgroup_float8x8 a;
                simdgroup_half8x8 b;
                simdgroup_load(a, q + qt * 8 * 256 + d, 256);
                simdgroup_load(b, key_head + (start + kt * 8) * 256 + d, 256, ulong2(0), true);
                simdgroup_multiply_accumulate(score, a, b, score);
            }
            simdgroup_store(score, scores + qt * 8 * step + kt * 8, step);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (thread_index < padded) {
            threadgroup float* row = scores + thread_index * step;
            const uint seen = thread_index < count && visible > start ? min(here, visible - start) : 0;
            float now = largest;
            for (uint k = 0; k < seen; k++) {
                row[k] *= SCORE_SCALE;
                now = max(now, row[k]);
            }
            const float scale = exp(largest - now);
            float added = 0;
            for (uint k = 0; k < key_tiles * 8; k++) {
                const float weight = k < seen ? exp(row[k] - now) : 0.0f;
                row[k] = weight;
                added += weight;
            }
            largest = now;
            total = total * scale + added;
            rescale[(thread_index / 8) * 64 + (thread_index % 8) * 9] = scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = group, i = 0; t < all_parts; t += groups, i++) {
            const uint qt = t / 32;
            const uint d = (t % 32) * 8;
            simdgroup_float8x8 diagonal, sum;
            simdgroup_load(diagonal, rescale + qt * 64, 8);
            simdgroup_multiply(sum, diagonal, part[i]);
            for (uint kt = 0; kt < key_tiles; kt++) {
                simdgroup_float8x8 weights;
                simdgroup_half8x8 value;
                simdgroup_load(weights, scores + qt * 8 * step + kt * 8, step);
                simdgroup_load(value, value_head + (start + kt * 8) * 256 + d, 256);
                simdgroup_multiply_accumulate(sum, weights, value, sum);
            }
            part[i] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint unit = (kv * p.blocks + block) * p.chunks + chunk;
    device float* out = sums + unit * p.queries_per_unit * 256;
    for (uint t = group, i = 0; t < all_parts; t += groups, i++) {
        simdgroup_store(part[i], out + (t / 32) * 8 * 256 + (t % 32) * 8, 256);
    }
    if (thread_index < count) statistics[unit * p.queries_per_unit + thread_index] = float2(largest, total);
}

kernel void attend_merge(const device float4* sums [[buffer(0)]],
                         const device float2* statistics [[buffer(1)]],
                         const device float4* qg [[buffer(2)]],
                         device float4* output [[buffer(3)]],
                         constant AttentionParameters& p [[buffer(4)]],
                         uint2 position [[threadgroup_position_in_grid]],
                         uint i [[thread_index_in_threadgroup]])
{
    const uint head = position.x;
    const uint row = position.y;
    const uint block = row / p.rows_per_block;
    const uint query = (row % p.rows_per_block) * PER_KV + head % PER_KV;
    const uint first_unit = (head / PER_KV * p.blocks + block) * p.chunks;

    float largest = NO_SCORE;
    for (uint c = 0; c < p.chunks; c++) {
        largest = max(largest, statistics[(first_unit + c) * p.queries_per_unit + query].x);
    }
    float4 sum = 0;
    float total = 0;
    for (uint c = 0; c < p.chunks; c++) {
        const uint at = (first_unit + c) * p.queries_per_unit + query;
        const float2 stat = statistics[at];
        const float share = exp(stat.x - largest);
        sum += share * sums[at * 64 + i];
        total += share * stat.y;
    }
    const float4 gate = qg[(row * QUERY_HEADS + head) * 128 + 64 + i];
    output[(row * QUERY_HEADS + head) * 64 + i] = sum / total / (1.0f + exp(-gate));
}
