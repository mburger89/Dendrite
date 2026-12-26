import Foundation
import llama

/// llama.cpp b13468's graphs for qwen35 (src/models/qwen35.cpp, delta-net-base.cpp, llama-graph.cpp), rebuilt with ggml's
/// public functions, one layer at a time. llama.cpp is MIT; see THIRD_PARTY.md.

let rmsEpsilon: Float = 1e-6
let headSize = 256

/// The tensors of one delta-net layer, one attention layer, the MTP layer and the output table.
enum LayerTensors {
    private static func common(_ i: Int) -> [String] {
        ["attn_norm", "post_attention_norm", "ffn_up", "ffn_gate", "ffn_down"].map { "blk.\(i).\($0).weight" }
    }

    static func deltaNet(_ i: Int = 0) -> [String] {
        common(i) + ["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out", "ssm_conv1d", "ssm_norm"].map { "blk.\(i).\($0).weight" }
            + ["blk.\(i).ssm_a", "blk.\(i).ssm_dt.bias"]
    }

    static func attention(_ i: Int = 3) -> [String] {
        common(i) + ["attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm"].map { "blk.\(i).\($0).weight" }
    }

    static func mtp(_ i: Int) -> [String] {
        attention(i) + ["eh_proj", "enorm", "hnorm", "shared_head_norm"].map { "blk.\(i).nextn.\($0).weight" }
    }

    /// A file without an output table of its own scores with the word table.
    static func output(_ has: (String) -> Bool) -> [String] {
        ["output_norm.weight", has("output.weight") ? "output.weight" : "token_embd.weight"]
    }
}

// MARK: - Pieces every layer has

private func normed(_ g: Graph, _ x: Tensor, _ weight: Tensor) -> Tensor {
    ggml_mul(g.context, ggml_rms_norm(g.context, x, rmsEpsilon), weight)
}

/// The end of every layer: residual, norm, gated feed-forward, residual.
private func finishLayer(_ g: Graph, _ w: Weights, _ i: Int, sequence: Tensor, input: Tensor, steps: inout [String: Tensor]) -> Tensor {
    let c = g.context
    let residual: Tensor = ggml_add(c, sequence, input)
    let post = normed(g, residual, w["blk.\(i).post_attention_norm.weight"])
    let up: Tensor = ggml_mul_mat(c, w["blk.\(i).ffn_up.weight"], post)
    let gate: Tensor = ggml_mul_mat(c, w["blk.\(i).ffn_gate.weight"], post)
    let swiglu: Tensor = ggml_swiglu_split(c, gate, up)
    let ffn: Tensor = ggml_mul_mat(c, w["blk.\(i).ffn_down.weight"], swiglu)
    let out: Tensor = ggml_add(c, ffn, residual)
    steps["attn_out"] = sequence
    steps["post_norm"] = post
    steps["ffn_out"] = ffn
    steps["output"] = out
    return out
}

// MARK: - Delta-net

/// The cache llama.cpp keeps for one delta-net layer and one sequence when the context can roll back by replaying:
/// the conv history (window, then pending columns), the recurrent state and the inputs of up to 5 pending tokens.
struct DeltaCache {
    static let slots = 5
    let channels: Int
    let valueHeads: Int
    let conv: Tensor
    let state: Tensor
    let k: Tensor
    let v: Tensor
    let decayBeta: Tensor

    init(_ store: Store, _ shape: ModelShape) throws {
        channels = shape.channels
        valueHeads = shape.valueHeads
        conv = try store.tensor(GGML_TYPE_F32, [shape.channels * (3 + Self.slots), 1])
        state = try store.tensor(GGML_TYPE_F32, [128 * 128 * shape.valueHeads, 1])
        k = try store.tensor(GGML_TYPE_F32, [2048 * Self.slots, 1])
        v = try store.tensor(GGML_TYPE_F32, [shape.valueWidth * Self.slots, 1])
        decayBeta = try store.tensor(GGML_TYPE_F32, [shape.valueHeads * 2 * Self.slots, 1])
    }
}

/// `x` is [width, rows]; `replay` pending tokens of the cache are run first, as after a rollback that kept them.
func deltaNetLayer(_ g: Graph, _ w: Weights, _ x: Tensor, _ cache: DeltaCache, replay: Int, index i: Int = 0,
                   steps: inout [String: Tensor]) throws -> Tensor {
    let c = g.context
    let rows = x.ne[1]
    let slots = DeltaCache.slots, channels = cache.channels, heads = cache.valueHeads
    let valueWidth = heads * ModelShape.deltaHeadSize
    precondition(replay >= 0 && replay <= slots)
    // llama.cpp keeps a batch pending only when it is short enough to be rolled back.
    let keep = rows >= 2 && rows <= slots
    func t(_ name: String) -> Tensor { w["blk.\(i).\(name)"] }

    let window = try g.input(GGML_TYPE_I32, [3, 1], (0..<3).map { Int32(replay + $0) })
    let replayed = try g.input(GGML_TYPE_I32, [1], [Int32(replay)])
    let cell = try g.input(GGML_TYPE_I32, [1], [Int32(0)])

    let norm = normed(g, x, t("attn_norm.weight"))
    let qkv2d: Tensor = ggml_mul_mat(c, t("attn_qkv.weight"), norm)
    let qkv: Tensor = ggml_reshape_3d(c, qkv2d, Int64(channels), Int64(rows), 1)
    let z: Tensor = ggml_mul_mat(c, t("attn_gate.weight"), norm)
    var beta: Tensor = ggml_reshape_4d(c, ggml_mul_mat(c, t("ssm_beta.weight"), norm), 1, Int64(heads), Int64(rows), 1)
    let alpha: Tensor = ggml_reshape_3d(c, ggml_mul_mat(c, t("ssm_alpha.weight"), norm), Int64(heads), Int64(rows), 1)
    steps["qkv"] = qkv2d
    steps["z"] = z
    steps["beta_raw"] = beta
    steps["alpha"] = alpha
    beta = ggml_sigmoid(c, beta)
    let softplus: Tensor = ggml_softplus(c, ggml_add(c, alpha, t("ssm_dt.bias")))
    let decay2d: Tensor = ggml_mul(c, softplus, t("ssm_a"))
    let decay: Tensor = ggml_reshape_4d(c, decay2d, 1, Int64(heads), Int64(rows), 1)
    steps["beta"] = beta
    steps["decay"] = decay2d

    // Conv history: [window | pending]; the window after the replayed tokens goes in front of the new rows.
    let histRows: Tensor = ggml_view_2d(c, cache.conv, cache.conv.ne64(0), 1, cache.conv.nb[1], 0)
    let history: Tensor = ggml_reshape_3d(c, histRows, Int64(channels), Int64(3 + slots), 1)
    let columns: Tensor = ggml_concat(c, ggml_get_rows(c, history, window), qkv, 1)
    let convInput: Tensor = ggml_cont(c, ggml_transpose(c, columns))
    let stored = keep ? 3 + rows : 3
    let tail: Tensor = ggml_view_3d(c, columns, Int64(channels), Int64(stored), 1, columns.nb[1], columns.nb[2], (3 + rows - stored) * columns.nb[1])
    let historyAll: Tensor = ggml_reshape_3d(c, cache.conv, Int64(channels), Int64(3 + slots), 1)
    let historyOut: Tensor = ggml_view_3d(c, historyAll, Int64(channels), Int64(stored), 1, historyAll.nb[1], historyAll.nb[2], 0)
    g.run(ggml_cpy(c, tail, historyOut))

    let stateView: Tensor = ggml_view_2d(c, cache.state, cache.state.ne64(0), 1, cache.state.nb[1], 0)
    let state: Tensor = ggml_reshape_4d(c, stateView, 128, 128, Int64(heads), 1)
    let convRaw: Tensor = ggml_ssm_conv(c, convInput, t("ssm_conv1d.weight"))
    let conv: Tensor = ggml_silu(c, convRaw)
    steps["conv_input"] = convInput
    steps["conv_raw"] = convRaw
    steps["conv_out"] = conv

    let row = ggml_row_size(conv.pointee.type, Int64(channels))
    func part(_ heads: Int, _ offset: Int) -> Tensor {
        ggml_view_4d(c, conv, 128, Int64(heads), Int64(rows), 1, ggml_row_size(conv.pointee.type, 128), row, row * rows,
                     offset * ggml_element_size(conv))
    }
    func l2Norm(_ x: Tensor) -> Tensor {
        let n = Float(x.ne[0])
        return ggml_scale(c, ggml_rms_norm(c, x, rmsEpsilon / n), 1 / n.squareRoot())
    }
    let q = l2Norm(part(16, 0))
    let k = l2Norm(part(16, 2048))
    let v = part(heads, 4096)
    steps["q"] = q
    steps["k"] = k
    steps["v"] = v

    // The pending inputs of this sequence's cell, gathered so the node may overwrite the cache while replaying them.
    func pending(_ source: Tensor, _ a: Int, _ b: Int, _ n: Int) -> Tensor {
        let states: Tensor = ggml_reshape_2d(c, source, source.ne64(0), source.ne64(1))
        let gathered: Tensor = ggml_get_rows(c, states, cell)
        let view: Tensor = ggml_view_2d(c, gathered, gathered.ne64(0), 1, gathered.nb[1], 0)
        return ggml_reshape_4d(c, view, Int64(a), Int64(b), Int64(n), 1)
    }
    let ck: Tensor = ggml_reshape_4d(c, cache.k, 128, 16, Int64(slots), 1)
    let cv: Tensor = ggml_reshape_4d(c, cache.v, 128, Int64(heads), Int64(slots), 1)
    let cgb: Tensor = ggml_reshape_4d(c, cache.decayBeta, 1, Int64(heads), Int64(2 * slots), 1)
    let pk = pending(cache.k, 128, 16, slots)
    let pv = pending(cache.v, 128, heads, slots)
    let pgb = pending(cache.decayBeta, 1, heads, 2 * slots)

    let result: Tensor = ggml_gated_delta_net_ext(c, q, k, v, decay, beta, state, pk, pv, pgb, replayed, keep)
    let out: Tensor = ggml_view_4d(c, result, 128, Int64(heads), Int64(rows), 1, ggml_row_size(result.pointee.type, Int64(128)),
                                   ggml_row_size(result.pointee.type, Int64(valueWidth)), ggml_row_size(result.pointee.type, Int64(valueWidth * rows)), 0)
    steps["gdn_out"] = out
    let size = 128 * 128 * heads
    let newState: Tensor = ggml_view_2d(c, result, Int64(size), 1, ggml_row_size(result.pointee.type, Int64(size)),
                                        ggml_row_size(result.pointee.type, Int64(valueWidth * rows)))
    let stateOut: Tensor = ggml_view_2d(c, cache.state, Int64(size), 1, cache.state.nb[1], 0)
    steps["state_out"] = newState
    g.run(ggml_cpy(c, newState, stateOut))

    let store = min(rows, slots)
    func keepInput(_ x: Tensor, _ into: Tensor, _ first: Int) {
        let source: Tensor = ggml_view_4d(c, x, x.ne64(0), x.ne64(1), Int64(store), 1, x.nb[1], x.nb[2], x.nb[3], 0)
        let destination: Tensor = ggml_view_4d(c, into, x.ne64(0), x.ne64(1), Int64(store), 1, into.nb[1], into.nb[2], into.nb[3],
                                               first * into.nb[2])
        g.run(ggml_cpy(c, source, destination))
    }
    keepInput(k, ck, 0)
    keepInput(v, cv, 0)
    keepInput(decay, cgb, 0)
    keepInput(beta, cgb, slots)

    let z2d: Tensor = ggml_view_4d(c, z, 128, Int64(heads), Int64(rows), 1, ggml_row_size(z.pointee.type, 128), z.nb[1], z.nb[1] * rows, 0)
    let gated: Tensor = ggml_mul(c, normed(g, out, t("ssm_norm.weight")), ggml_silu(c, z2d))
    let flat: Tensor = ggml_reshape_2d(c, gated, Int64(valueWidth), Int64(rows))
    steps["norm_gated"] = flat
    let projected: Tensor = ggml_mul_mat(c, t("ssm_out.weight"), flat)
    return finishLayer(g, w, i, sequence: projected, input: x, steps: &steps)
}

extension UnsafeMutablePointer where Pointee == ggml_tensor {
    func ne64(_ i: Int) -> Int64 { Int64(ne[i]) }
}

// MARK: - Attention

/// The f16 key and value cache llama.cpp keeps for one attention layer and one sequence.
struct AttentionCache {
    let k: Tensor
    let v: Tensor
    let cells: Int

    init(_ store: Store, cells: Int) throws {
        self.cells = cells
        k = try store.tensor(GGML_TYPE_F16, [1024, cells])
        v = try store.tensor(GGML_TYPE_F16, [1024, cells])
    }
}

struct Rope {
    var dimensions: Int
    var sections: [Int32]
    var base: Float
    var trainedContext: Int

    init(_ file: ModelFile) throws {
        dimensions = try file.uint("qwen35.rope.dimension_count")
        sections = try file.ints("qwen35.rope.dimension_sections")
        while sections.count < 4 { sections.append(0) }
        base = try file.float("qwen35.rope.freq_base")
        trainedContext = try file.uint("qwen35.context_length")
    }
}

/// What the graph of one attention step needs beside its input: where the rows go in the cache and what they may see.
struct AttentionStep {
    let positions: Tensor
    let cellsOfRows: Tensor
    let mask: Tensor
    /// Which cells each mask entry stands for; -1 is padding.
    let rowsSeen: Tensor
    /// Cells attention reads: those in use, rounded up to 256 as llama.cpp pads them.
    let seen: Int

    init(_ g: Graph, _ cache: AttentionCache, rows: Int, depth: Int) throws {
        precondition(depth + rows <= cache.cells)
        seen = min(cache.cells, max(256, (depth + rows + 255) / 256 * 256))
        var pos = [Int32](repeating: 0, count: 4 * rows)
        for row in 0..<rows {
            // Text tokens share one position between the time, height and width sections.
            for section in 0..<3 { pos[section * rows + row] = Int32(depth + row) }
        }
        positions = try g.input(GGML_TYPE_I32, [4 * rows], pos)
        cellsOfRows = try g.input(GGML_TYPE_I64, [rows], (0..<rows).map { Int64(depth + $0) })
        var mask = [Float16](repeating: -.infinity, count: seen * rows)
        for row in 0..<rows {
            for cell in 0...(depth + row) { mask[row * seen + cell] = 0 }
        }
        self.mask = try g.input(GGML_TYPE_F16, [seen, rows, 1, 1], mask)
        rowsSeen = try g.input(GGML_TYPE_I32, [seen, 1], (0..<seen).map { $0 < depth + rows ? Int32($0) : -1 })
    }
}

/// Self-attention from the normed rows to the output matrix: the part the MTP layer and a trunk layer share.
private func attentionBody(_ g: Graph, _ w: Weights, _ i: Int, _ normedRows: Tensor, _ cache: AttentionCache, _ step: AttentionStep,
                           _ rope: Rope, steps: inout [String: Tensor]) -> Tensor {
    let c = g.context
    let rows = normedRows.ne[1]
    let d = headSize
    func t(_ name: String) -> Tensor { w["blk.\(i).\(name).weight"] }

    let qg: Tensor = ggml_mul_mat(c, t("attn_q"), normedRows)
    var k: Tensor = ggml_mul_mat(c, t("attn_k"), normedRows)
    var v: Tensor = ggml_mul_mat(c, t("attn_v"), normedRows)
    steps["qg"] = qg
    let element = ggml_element_size(qg)
    let heads = qg.ne[0] / (2 * d)
    var q: Tensor = ggml_view_3d(c, qg, Int64(d), Int64(heads), Int64(rows), element * d * 2, element * d * 2 * heads, 0)
    q = normed(g, q, t("attn_q_norm"))
    k = ggml_reshape_3d(c, k, Int64(d), 4, Int64(rows))
    k = normed(g, k, t("attn_k_norm"))
    let gateView: Tensor = ggml_view_3d(c, qg, Int64(d), Int64(heads), Int64(rows), element * d * 2, element * d * 2 * heads, element * d)
    let gate: Tensor = ggml_cont_2d(c, gateView, Int64(d * heads), Int64(rows))
    v = ggml_reshape_3d(c, v, Int64(d), 4, Int64(rows))
    steps["gate"] = gate
    steps["q_norm"] = q
    steps["k_norm"] = k
    steps["v"] = v

    var sections = rope.sections
    func rotated(_ x: Tensor) -> Tensor {
        sections.withUnsafeMutableBufferPointer {
            ggml_rope_multi(c, x, step.positions, nil, Int32(rope.dimensions), $0.baseAddress!, GGML_ROPE_TYPE_IMROPE,
                            Int32(rope.trainedContext), rope.base, 1, 0, 1, 32, 1)
        }
    }
    q = rotated(q)
    k = rotated(k)
    steps["q"] = q
    steps["k"] = k

    g.run(q)
    g.run(v)
    g.run(k)
    let width = d * 4
    let kFlat: Tensor = ggml_view_2d(c, k, Int64(width), Int64(rows), k.nb[2], 0)
    g.run(ggml_set_rows(c, cache.k, kFlat, step.cellsOfRows))
    let vFlat: Tensor = ggml_view_2d(c, v, Int64(width), Int64(rows), v.nb[2], 0)
    g.run(ggml_set_rows(c, cache.v, vFlat, step.cellsOfRows))

    func stored(_ t: Tensor) -> Tensor {
        ggml_view_4d(c, t, Int64(d), 4, Int64(step.seen), 1, ggml_row_size(t.pointee.type, Int64(d)), ggml_row_size(t.pointee.type, Int64(width)),
                     ggml_row_size(t.pointee.type, Int64(width * cache.cells)), 0)
    }
    let qp: Tensor = ggml_permute(c, q, 0, 2, 1, 3)
    let kp: Tensor = ggml_permute(c, stored(cache.k), 0, 2, 1, 3)
    let vp: Tensor = ggml_permute(c, stored(cache.v), 0, 2, 1, 3)
    // With a unified cache llama.cpp hands the node the list of the sequence's cells (LLM_FUSED_OP_FLASH_ATTN_KV_ROWS).
    let attended: Tensor = ggml_flash_attn_ext_rows(c, qp, kp, vp, step.mask, step.rowsSeen, 1 / Float(d).squareRoot(), 0, 0)
    ggml_prec_set_acc(attended, GGML_PREC_F32)
    g.run(attended)
    let pregate: Tensor = ggml_reshape_2d(c, attended, attended.ne64(0) * attended.ne64(1), attended.ne64(2) * attended.ne64(3))
    let gated: Tensor = ggml_mul(c, pregate, ggml_sigmoid(c, gate))
    steps["attn_pregate"] = pregate
    steps["gated"] = gated
    return ggml_mul_mat(c, t("attn_output"), gated)
}

/// `x` is [width, rows].
func attentionLayer(_ g: Graph, _ w: Weights, _ x: Tensor, _ cache: AttentionCache, depth: Int, _ rope: Rope, index i: Int = 3,
                    steps: inout [String: Tensor]) throws -> Tensor {
    let step = try AttentionStep(g, cache, rows: x.ne[1], depth: depth)
    let norm = normed(g, x, w["blk.\(i).attn_norm.weight"])
    steps["attn_norm"] = norm
    let attended = attentionBody(g, w, i, norm, cache, step, rope, steps: &steps)
    return finishLayer(g, w, i, sequence: attended, input: x, steps: &steps)
}

// MARK: - MTP layer and output table

/// `h` is the model's hidden state before each row's token; `embeddings` is the token table. Gives the normed hidden
/// states the output table reads.
func mtpLayer(_ g: Graph, _ w: Weights, embeddings: Tensor, tokens: [Int32], h: Tensor, _ cache: AttentionCache, depth: Int,
              _ rope: Rope, index i: Int, steps: inout [String: Tensor]) throws -> Tensor {
    let c = g.context
    let step = try AttentionStep(g, cache, rows: tokens.count, depth: depth)
    let ids = try g.input(GGML_TYPE_I32, [tokens.count], tokens)
    let embedded: Tensor = ggml_get_rows(c, embeddings, ids)
    let hn = normed(g, h, w["blk.\(i).nextn.hnorm.weight"])
    let en = normed(g, embedded, w["blk.\(i).nextn.enorm.weight"])
    let both: Tensor = ggml_concat(c, en, hn, 0)
    let input: Tensor = ggml_mul_mat(c, w["blk.\(i).nextn.eh_proj.weight"], both)
    steps["tok_embd"] = embedded
    steps["hnorm"] = hn
    steps["enorm"] = en
    steps["input"] = input
    let norm = normed(g, input, w["blk.\(i).attn_norm.weight"])
    steps["attn_norm"] = norm
    let attended = attentionBody(g, w, i, norm, cache, step, rope, steps: &steps)
    let out = finishLayer(g, w, i, sequence: attended, input: input, steps: &steps)
    let head = normed(g, out, w["blk.\(i).nextn.shared_head_norm.weight"])
    steps["head_norm"] = head
    return head
}

/// The last norm and the output table: [vocabulary, rows] scores.
func outputTable(_ g: Graph, _ w: Weights, _ x: Tensor, steps: inout [String: Tensor]) -> Tensor {
    let norm = normed(g, x, w["output_norm.weight"])
    steps["norm"] = norm
    let logits: Tensor = ggml_mul_mat(g.context, w.tensors["output.weight"] ?? w["token_embd.weight"], norm)
    steps["logits"] = logits
    return logits
}
