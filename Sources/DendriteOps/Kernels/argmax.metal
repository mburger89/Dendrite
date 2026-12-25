// The place of the largest value of each row. Of equal values the first wins. A row with a value that is not a
// number has no largest one and gets the place -1, so that the caller can tell without reading the row.
//
// Two passes: a threadgroup finds the best of one chunk of a row, and a second dispatch the best of the chunks.
#include <metal_stdlib>
using namespace metal;

struct argmax_shape {
    uint columns;
    uint chunks;
};

struct argmax_best {
    float value;
    uint place;
};

// Matches the chunk size of the code that dispatches these kernels.
constant constexpr uint argmax_chunk = 4096;

// In a `place`: a value that is not a number was seen. It is above every column.
constant constexpr uint argmax_nan = 0xfffffffeu;

// By the bits, because the fast maths these are compiled with may take `isnan` to be false.
static inline bool argmax_is_nan(float value) {
    return (as_type<uint>(value) & 0x7fffffffu) > 0x7f800000u;
}

static inline argmax_best argmax_better(argmax_best a, argmax_best b) {
    if (a.place == argmax_nan) return a;
    if (b.place == argmax_nan) return b;
    return b.value > a.value || (b.value == a.value && b.place < a.place) ? b : a;
}

// One threadgroup for each chunk of each row, row after row.
kernel void argmax_chunks(device const float *values [[buffer(0)]],
                          device argmax_best *best [[buffer(1)]],
                          constant argmax_shape &shape [[buffer(2)]],
                          threadgroup argmax_best *found [[threadgroup(0)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint thread_index [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]])
{
    const uint first = group % shape.chunks * argmax_chunk, end = min(first + argmax_chunk, shape.columns);
    device const float *row = values + ulong(group / shape.chunks) * shape.columns;
    argmax_best mine = {-INFINITY, 0xffffffffu};
    for (uint i = first + thread_index; i < end; i += threads) {
        mine = argmax_better(mine, {row[i], argmax_is_nan(row[i]) ? argmax_nan : i});
    }
    found[thread_index] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index != 0) return;
    for (uint t = 1; t < threads; t++) mine = argmax_better(mine, found[t]);
    best[group] = mine;
}

// Grid: one thread per row.
kernel void argmax_rows(device const argmax_best *best [[buffer(0)]],
                        device int *places [[buffer(1)]],
                        constant argmax_shape &shape [[buffer(2)]],
                        uint row [[thread_position_in_grid]])
{
    argmax_best mine = best[ulong(row) * shape.chunks];
    for (uint c = 1; c < shape.chunks; c++) mine = argmax_better(mine, best[ulong(row) * shape.chunks + c]);
    places[row] = mine.place < shape.columns ? int(mine.place) : -1;
}
