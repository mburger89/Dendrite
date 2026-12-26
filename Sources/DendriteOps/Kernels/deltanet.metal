// The delta-net step of one layer, between its projections (qkv, z, alpha, beta) and its output matrix.
//
// Three kernels, in this order, one dispatch each:
//   dn_carry    keeps the few raw qkv rows the next step's convolution may need
//   dn_prepare  convolution, SiLU, L2 norm of q and k, and the per-head decay and beta: one "record" per row
//   dn_state    the recurrence over the state, then the head's RMS norm and the gate
//
// Compiled for a model's head counts (`HeadCounts`): 16 key heads and DNR_DELTA_VALUE_HEADS value heads of 128.
//
// Value row j of a head's 128×128 state depends on no other row, so a SIMD-group takes a few rows through every
// token of the step in registers: the state is read once, and written at most once.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kHead = 128;
constant constexpr uint kKeyHeads = 16;
constant constexpr uint kValueHeads = DNR_DELTA_VALUE_HEADS;
constant constexpr uint kKeyStart = kKeyHeads * kHead;
constant constexpr uint kValueStart = 2 * kKeyHeads * kHead;
constant constexpr uint kChannels = kValueStart + kValueHeads * kHead;   // q, k and v side by side
constant constexpr uint kDecayStart = kChannels;                  // in a record: exp(decay) for each value head
constant constexpr uint kBetaStart = kDecayStart + kValueHeads;   // in a record: sigmoid(beta) for each value head
constant constexpr uint kRecord = kBetaStart + kValueHeads;
constant constexpr uint kChunk = 16;           // tokens whose outputs are normed together

constant int kDeltaSetting [[function_constant(0)]];
constant bool kWritesDelta = kDeltaSetting != 0;    // tests compare the delta-net's own output too

struct Step {
    uint rows;        // new rows of this step
    uint base;        // the first new row that stays unwritten, so that it can still be rejected
    uint pending;     // rows kept from the last step, not yet in the state; also where the conv history starts
};

// MARK: - Conv history

// The step's conv input is E = [3 rows of history | the new rows]. The next step starts somewhere in
// E[base ...], depending on how many rows are kept, so that part is saved.
kernel void dn_carry(constant Step &step [[buffer(0)]],
                     device const float4 *history [[buffer(1)]],
                     device const float4 *qkv [[buffer(2)]],
                     device float4 *next [[buffer(3)]],
                     uint2 at [[thread_position_in_grid]]) {
    const uint width = kChannels / 4;
    const uint row = step.base + at.y;
    next[at.y * width + at.x] = row < 3 ? history[(step.pending + row) * width + at.x]
                                        : qkv[(row - 3) * width + at.x];
}

// MARK: - Everything before the state

// One SIMD-group for each row and each of the heads of q, k and v: 32 lanes × 4 channels.
kernel void dn_prepare(constant Step &step [[buffer(0)]],
                       device const float4 *history [[buffer(1)]],
                       device const float4 *qkv [[buffer(2)]],
                       device const float4 *weights [[buffer(3)]],   // [4][channels], the oldest column first
                       device const float *alpha [[buffer(4)]],
                       device const float *betaRaw [[buffer(5)]],
                       device const float *dt [[buffer(6)]],
                       device const float *a [[buffer(7)]],
                       device float *records [[buffer(8)]],
                       device float *pending [[buffer(9)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    const uint head = group.x, t = group.y;
    const uint width = kChannels / 4;
    const uint c = head * (kHead / 4) + lane;    // in float4

    float4 sum = 0;
    for (uint j = 0; j < 4; j++) {
        const uint row = t + j;
        const float4 x = row < 3 ? history[(step.pending + row) * width + c] : qkv[(row - 3) * width + c];
        sum += x * weights[j * width + c];
    }
    float4 out = sum / (1.0f + exp(-sum));       // SiLU
    if (head < 2 * kKeyHeads) {
        out *= rsqrt(simd_sum(dot(out, out)) + 1e-6f);
    }
    ((device float4 *)(records + t * kRecord))[c] = out;
    if (t >= step.base) {
        ((device float4 *)(pending + (t - step.base) * kRecord))[c] = out;
    }

    if (head >= 2 * kKeyHeads && lane == 0) {
        const uint h = head - 2 * kKeyHeads;
        const float x = alpha[t * kValueHeads + h] + dt[h];
        const float softplus = x > 20.0f ? x : log(1.0f + exp(x));
        const float decay = exp(softplus * a[h]);
        const float beta = 1.0f / (1.0f + exp(-betaRaw[t * kValueHeads + h]));
        records[t * kRecord + kDecayStart + h] = decay;
        records[t * kRecord + kBetaStart + h] = beta;
        if (t >= step.base) {
            pending[(t - step.base) * kRecord + kDecayStart + h] = decay;
            pending[(t - step.base) * kRecord + kBetaStart + h] = beta;
        }
    }
}

// MARK: - The state

// One token for R rows: S = S·decay; d = (v − S·k)·beta; S += d ⊗ k. Gives y = S·q when `wantsOutput`.
template <uint R, bool wantsOutput>
static inline void advance(thread float4 (&s)[R], device const float *record, uint head, uint keyHead,
                           uint firstRow, uint lane, thread float4 (&y)[R / 4]) {
    const float decay = record[kDecayStart + head];
    const float beta = record[kBetaStart + head];
    const float4 k = ((device const float4 *)(record + kKeyStart + keyHead * kHead))[lane];
    device const float4 *v = (device const float4 *)(record + kValueStart + head * kHead + firstRow);

    float4 d[R / 4];
    for (uint i = 0; i < R / 4; i++) {
        float4 part;
        for (uint j = 0; j < 4; j++) {
            s[4 * i + j] *= decay;
            part[j] = dot(s[4 * i + j], k);
        }
        d[i] = (v[i] - simd_sum(part)) * beta;
    }
    for (uint i = 0; i < R / 4; i++) {
        for (uint j = 0; j < 4; j++) {
            s[4 * i + j] += d[i][j] * k;
        }
    }
    if (wantsOutput) {
        const float4 q = ((device const float4 *)(record + keyHead * kHead))[lane];
        for (uint i = 0; i < R / 4; i++) {
            float4 part;
            for (uint j = 0; j < 4; j++) part[j] = dot(s[4 * i + j], q);
            y[i] = simd_sum(part);
        }
    }
}

// One threadgroup for each value head; each SIMD-group has R of its 128 rows, each lane 4 columns of them.
template <uint R>
kernel void dn_state(constant Step &step [[buffer(0)]],
                     device float4 *state [[buffer(1)]],             // [head][value row][key], committed
                     device const float *pending [[buffer(2)]],
                     device const float *records [[buffer(3)]],
                     device const float *z [[buffer(4)]],            // [row][value heads × 128]
                     device const float *norm [[buffer(5)]],         // the head norm's 128 weights
                     device float *output [[buffer(6)]],             // [row][value heads × 128]
                     device float *delta [[buffer(7), function_constant(kWritesDelta)]],
                     threadgroup float *shared [[threadgroup(0)]],   // [kChunk][128]
                     uint head [[threadgroup_position_in_grid]],
                     uint group [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint keyHead = head % kKeyHeads;
    const uint firstRow = group * R;
    const float scale = rsqrt(float(kHead));

    device float4 *rows = state + (head * kHead + firstRow) * (kHead / 4) + lane;
    float4 s[R];
    for (uint r = 0; r < R; r++) s[r] = rows[r * (kHead / 4)];
    float4 y[R / 4];

    for (uint t = 0; t < step.pending; t++) {
        advance<R, false>(s, pending + t * kRecord, head, keyHead, firstRow, lane, y);
    }

    // The committed state is the one before row `base`: from that row on, nothing is final yet.
    const bool writes = step.pending + step.base > 0;
    for (uint start = 0; start < step.rows; start += kChunk) {
        const uint count = min(kChunk, step.rows - start);
        for (uint i = 0; i < count; i++) {
            const uint t = start + i;
            if (writes && t == step.base) {
                for (uint r = 0; r < R; r++) rows[r * (kHead / 4)] = s[r];
            }
            advance<R, true>(s, records + t * kRecord, head, keyHead, firstRow, lane, y);
            if (lane < R) shared[i * kHead + firstRow + lane] = y[lane / 4][lane % 4] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < count; i++) {
            const float4 all = ((threadgroup const float4 *)(shared + i * kHead))[lane];
            const float inverse = rsqrt(simd_sum(dot(all, all)) / float(kHead) + 1e-6f);
            if (lane < R) {
                const uint row = firstRow + lane;
                const uint at = (start + i) * kValueHeads * kHead + head * kHead + row;
                const float value = shared[i * kHead + row];
                const float gate = z[at];
                output[at] = value * inverse * norm[row] * (gate / (1.0f + exp(-gate)));
                if (kWritesDelta) delta[at] = value;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (writes && step.base == step.rows) {
        for (uint r = 0; r < R; r++) rows[r * (kHead / 4)] = s[r];
    }
}

template [[host_name("dn_state_4")]] kernel decltype(dn_state<4>) dn_state<4>;
template [[host_name("dn_state_8")]] kernel decltype(dn_state<8>) dn_state<8>;
template [[host_name("dn_state_16")]] kernel decltype(dn_state<16>) dn_state<16>;
