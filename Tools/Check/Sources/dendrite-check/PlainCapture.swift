import Foundation
import llama

/// Captures of the files with one kind of layer: what goes through layers 0, 1 and the last, and the output, with llama.cpp
/// taking every token by itself (CAPTURES.md). The names on the left are those of llama.cpp b13468's graphs.

/// The layers that are captured.
func plainLayers(_ shape: ModelShape) -> [Int] { [0, 1, shape.layers - 1] }

/// Which files a node of llama.cpp's graph gives. `op`, `name` and the first input's name and op tell nodes apart, since a
/// bias, a norm and a reshape reuse the name of what they follow. A layer's output is also the next one's input, and the
/// last one's the output table's, so one node can give two.
func plainCaptureNames(_ shape: ModelShape, op: ggml_op, name: String, source: String) -> [String] {
    let layers = plainLayers(shape)
    // The attention output's product has no name of its own; its matrix tells it.
    if op == GGML_OP_MUL_MAT, let layer = layers.first(where: { source == "blk.\($0).attn_output.weight" }) {
        return ["\(layer).attn_out"]
    }
    if name == "result_norm" { return ["output.norm"] }
    if name == "embd" { return ["0.input"] }
    guard let dash = name.lastIndex(of: "-"), let layer = Int(name[name.index(after: dash)...]) else { return [] }
    let base = String(name[..<dash])
    if base == "l_out", op == GGML_OP_ADD {
        var files = layers.contains(layer) ? ["\(layer).output"] : []
        if layer == shape.layers - 1 { files.insert("output.input", at: 0) }
        if layers.contains(layer + 1) { files.append("\(layer + 1).input") }
        return files
    }
    guard layers.contains(layer) else { return [] }
    let product = op == GGML_OP_MUL_MAT || op == GGML_OP_ADD
    let part: String? = switch base {
    case "attn_norm" where op == GGML_OP_MUL: "attn_norm"
    // Queries and keys as the rope gets them, taken before it runs: it writes over them.
    case "Qcur" where op == GGML_OP_RESHAPE && shape.architecture != .qwen3: "q_norm"
    case "Kcur" where op == GGML_OP_RESHAPE && shape.architecture != .qwen3: "k_norm"
    case "Qcur_normed" where op == GGML_OP_MUL && shape.architecture == .qwen3: "q_norm"
    case "Kcur_normed" where op == GGML_OP_MUL && shape.architecture == .qwen3: "k_norm"
    // With a bias the sum follows the product under the same name and takes its place.
    case "Vcur" where product: "v"
    case "kqv_out" where op == GGML_OP_RESHAPE: "attn_pregate"
    case "ffn_inp" where op == GGML_OP_ADD: "attn_residual"
    case "ffn_norm" where op == GGML_OP_MUL: "post_norm"
    case "ffn_gate" where op == GGML_OP_MUL_MAT: "ffn_gate"
    case "ffn_up" where op == GGML_OP_MUL_MAT: "ffn_up"
    case "ffn_swiglu": "ffn_swiglu"
    case "ffn_out" where op == GGML_OP_MUL_MAT: "ffn_out"
    default: nil
    }
    return part.map { ["\(layer).\($0)"] } ?? []
}

extension Recorder {
    /// The files a node of a plain layer gives. A layer's output is also the next layer's input, so one node can give two.
    func plainCaptures(_ t: Tensor) -> [(String, () throws -> ([Int], [Float]))] {
        var result: [(String, () throws -> ([Int], [Float]))] = []
        let rows = index.rows, width = shape.headWidth
        func flat(_ t: Tensor) throws -> ([Int], [Float]) {
            let values = try floats(t)
            return ([rows, values.count / max(rows, 1)], values)
        }
        func heads(_ t: Tensor) throws -> ([Int], [Float]) {
            let values = try floats(t)
            return ([rows, values.count / max(rows * width, 1), width], values)
        }
        let name = t.name
        for file in plainCaptureNames(shape, op: t.op, name: name, source: t.src(0)?.name ?? "") {
            let byHead = [".v", ".q_norm", ".k_norm"].contains { file.hasSuffix($0) }
            result.append((file, { try byHead ? heads(t) : flat(t) }))
        }
        // Queries and keys after they are turned.
        if t.op == GGML_OP_ROPE {
            for layer in plainLayers(shape) {
                for (part, turned) in [("q", "Qcur-\(layer)"), ("k", "Kcur-\(layer)")] where name == turned {
                    result.append(("\(layer).\(part)", { try heads(t) }))
                }
            }
        }
        // What attention reads: the queries as they reach it, after anything llama.cpp does to them once they are turned,
        // and of the cache the cells stored before this step.
        if t.op == GGML_OP_FLASH_ATTN_EXT, let q = t.src(0), let k = t.src(1), let v = t.src(2),
           let cache = k.pointee.view_src?.name {
            for layer in plainLayers(shape) where cache == "cache_k_l\(layer)" {
                // [head width, rows, heads] as attention takes them.
                result.append(("\(layer).q_attn", {
                    let (length, count, heads) = (q.ne[0], q.ne[1], q.ne[2])
                    return ([count, heads, length], rowsFirst(try floats(q), length: length, rows: count, heads: heads))
                }))
                if index.depth > 0 {
                    result.append(("\(layer).state_k", { try self.stored(k) }))
                    result.append(("\(layer).state_v", { try self.stored(v) }))
                }
            }
        }
        return result
    }
}

/// Values laid out head after head, each with all rows, as rows of all heads.
func rowsFirst(_ values: [Float], length: Int, rows: Int, heads: Int) -> [Float] {
    var out: [Float] = []
    out.reserveCapacity(values.count)
    for row in 0..<rows {
        for head in 0..<heads {
            let start = (head * rows + row) * length
            out += values[start..<start + length]
        }
    }
    return out
}

/// Refuses queries or keys saved as the rope's input that are its output: it turns every position but 0. `name` says
/// whose they are.
func requireUnturned(_ before: [Float], turned: [Float], positions: [Int32], _ name: String) throws {
    guard before.count == turned.count, !positions.isEmpty else { throw CheckError("\(name): the shapes do not fit") }
    let width = before.count / positions.count
    for (row, position) in positions.enumerated() where position > 0 {
        let values = row * width..<(row + 1) * width
        guard before[values] != turned[values] else {
            throw CheckError("\(name): at position \(position) it holds the turned values")
        }
    }
}

/// `requireUnturned` for the queries and keys of `layers` in a saved case.
func requireUnturnedNorms(_ saved: CapturedCase, layers: [Int]) throws {
    for layer in layers {
        for part in ["q", "k"] {
            try requireUnturned(try saved.values("\(layer).\(part)_norm"), turned: try saved.values("\(layer).\(part)"),
                                positions: saved.index.positions, "\(saved.index.case) \(layer).\(part)_norm")
        }
    }
}

/// The state saved with a case is what the steps before it must have left behind.
func checkPlainState(_ saved: CapturedCase, after before: [CapturedCase], layers: [Int]) throws {
    guard !before.isEmpty else { return }
    for layer in layers {
        for part in ["k", "v"] {
            // The cache holds f16.
            let rows = try before.flatMap { try $0.values("\(layer).\(part)") }.map { Float(Float16($0)) }
            guard try saved.values("\(layer).state_\(part)") == rows else {
                throw CheckError("\(saved.index.case): \(layer).state_\(part) is not what the steps before it left")
            }
        }
    }
}

/// The files every case of a plain capture holds; a capture without one of them says nothing about that step.
func requirePlainFiles(_ saved: CapturedCase, layers: [Int]) throws {
    let each = ["input", "attn_norm", "q_norm", "k_norm", "q", "k", "v", "q_attn", "attn_pregate", "attn_out", "attn_residual",
                "post_norm", "ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out", "output"]
    let state = saved.index.depth > 0 ? ["state_k", "state_v"] : []
    let wanted = layers.flatMap { layer in (each + state).map { "\(layer).\($0)" } }
        + ["output.input", "output.norm", "output.top", "output.logits"]
    let missing = wanted.filter { !saved.has($0) }
    guard missing.isEmpty else {
        throw CheckError("\(saved.index.case) has no \(missing.joined(separator: ", "))")
    }
}

/// Layer 0's queries, keys and values at positions `from` to `to` of the long text in `directory`. They depend on the
/// token and its position only, so the tokens before are read in decodes of 512 and these one at a time.
func captureLongPositions(modelPath: String, directory: URL, out: URL, from: Int, to last: Int) throws {
    let shape = try ModelShape(path: modelPath)
    guard shape.architecture != .qwen35 else { throw CheckError("--long is for the files with one kind of layer") }
    let url = try fixtureInput("tokens.json", in: directory, for: shape)
    let file = try JSONDecoder().decode(TokensFile.self, from: Data(contentsOf: url))
    let tokens = try require(file.texts[longName], "tokens.json has no text \(longName)")
    guard from >= 0, from <= last, last < tokens.count else {
        throw CheckError("--from and --to take positions of the text, 0 to \(tokens.count - 1)")
    }
    let recorder = Recorder(isDrafter: false, shape: shape)
    let model = try FullModel(path: modelPath, microBatch: 512, hostStates: false, guessing: false,
                              contextTokens: UInt32(longContextTokens), callback: onNode,
                              targetData: Unmanaged.passUnretained(recorder).toOpaque())
    try requireStart(tokens, model.startToken, longName)
    for start in stride(from: 0, to: from, by: 512) {
        try watched("a decode", limit: 120) {
            try model.decode(Array(tokens[start..<min(start + 512, from)]), at: start, allLogits: false)
        }
    }
    let scratch = out.appendingPathComponent(".row")
    defer { try? FileManager.default.removeItem(at: scratch) }
    let wanted: Set = ["0.q_norm", "0.k_norm", "0.q", "0.k", "0.v", "0.q_attn"]
    var builder = CaseBuilder()
    for position in from...last {
        try? FileManager.default.removeItem(at: scratch)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let index = CaseIndex(case: "row", rows: 1, depth: position, tokens: [tokens[position]], positions: [Int32(position)],
                              logitRows: [], tensors: [:], atOnce: 1)
        recorder.begin(scratch, index)
        try watched("a decode", limit: 60) { try model.decode([tokens[position]], at: position, allLogits: true) }
        recorder.trace = []
        try recorder.end()
        let saved = try CapturedCase(scratch)
        try builder.add(try Dictionary(uniqueKeysWithValues: wanted.map {
            ($0, RowTensor(shape: try saved.shape($0), values: try saved.values($0)))
        }))
    }
    let name = "c\(from)"
    let folder = out.appendingPathComponent(name)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    var index = CaseIndex(case: name, rows: last - from + 1, depth: from, tokens: Array(tokens[from...last]),
                          positions: (from...last).map(Int32.init), logitRows: [], tensors: [:], atOnce: 1)
    for (tensor, values) in try builder.finished(keepsPending: false) {
        try values.values.withUnsafeBytes { try Data($0).write(to: folder.appendingPathComponent("\(tensor).f32")) }
        index.tensors[tensor] = .init(shape: values.shape)
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(index).write(to: folder.appendingPathComponent("index.json"))
    try requireUnturnedNorms(try CapturedCase(folder), layers: [0])
    print("\(name): \(index.rows) rows at depth \(from), \(index.tensors.count) tensors")
}
