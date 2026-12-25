// Reads a buffer as fast as it can, to find the memory speed that everything else is limited by.
// Every word read goes into a sum that is written out and checked, so no read can be left out. Every pass of a command
// buffer writes the same sums to the same place, so what is checked is the last pass's.
#include <metal_stdlib>
using namespace metal;

constant int probe_width [[function_constant(0)]];  // words per load: 1, 2 or 4
constant int probe_loads [[function_constant(1)]];  // loads per turn of the loop

struct ProbeShape {
    uint turns;    // loop turns of each thread
    uint pattern;  // 0: threads step over the whole grid; 1: each threadgroup has its own stretch; 2: each thread
};

template <typename V>
static uint probe_sum(device const V *data, uint first, uint step, uint turns) {
    V sum = V(0);
    uint at = first;
    for (uint turn = 0; turn < turns; turn++) {
        for (int load = 0; load < probe_loads; load++) {
            sum += data[at + uint(load) * step];
        }
        at += uint(probe_loads) * step;
    }
    uint total = 0;
    for (int part = 0; part < probe_width; part++) {
        total += reinterpret_cast<thread uint *>(&sum)[part];
    }
    return total;
}

kernel void probe_read(device const void *data [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       constant ProbeShape &shape [[buffer(2)]],
                       uint id [[thread_position_in_grid]],
                       uint threads [[threads_per_grid]],
                       uint group [[threadgroup_position_in_grid]],
                       uint lane [[thread_position_in_threadgroup]],
                       uint group_size [[threads_per_threadgroup]]) {
    uint per_thread = shape.turns * uint(probe_loads);
    uint first = id;
    uint step = threads;
    if (shape.pattern == 1) {
        first = group * group_size * per_thread + lane;
        step = group_size;
    } else if (shape.pattern == 2) {
        first = id * per_thread;
        step = 1;
    }
    if (probe_width == 4) {
        out[id] = probe_sum((device const uint4 *)data, first, step, shape.turns);
    } else if (probe_width == 2) {
        out[id] = probe_sum((device const uint2 *)data, first, step, shape.turns);
    } else {
        out[id] = probe_sum((device const uint *)data, first, step, shape.turns);
    }
}
