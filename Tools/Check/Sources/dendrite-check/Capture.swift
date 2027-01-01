import Foundation
import llama

/// Which of llama.cpp's graph tensors are saved, and under which name (CAPTURES.md).
struct CaptureNames {
    private let targetNames, drafterNames: [String: String]

    init(_ shape: ModelShape) {
        targetNames = Self.trunk(last: shape.layers - 1)
        drafterNames = shape.guessingLayer.map(Self.guessing) ?? [:]
    }

    func target(_ name: String) -> String? { targetNames[name] }
    func drafter(_ name: String) -> String? { drafterNames[name] }

    private static let end: [(String, String)] = [
        ("ffn_gate", "ffn_gate"), ("ffn_up", "ffn_up"), ("ffn_swiglu", "ffn_swiglu"),
    ]

    private static func trunk(last: Int) -> [String: String] {
        var names = [
            "model.input_embed": "0.input", "l_out-2": "3.input",
            "attn_norm-0": "0.attn_norm", "linear_attn_qkv_mixed-0": "0.qkv", "z-0": "0.z", "beta-0": "0.beta_raw",
            "alpha-0": "0.alpha", "beta_sigmoid-0": "0.beta", "a_softplus-0": "0.softplus", "gate-0": "0.decay",
            "conv_input-0": "0.conv_input", "conv_output_raw-0": "0.conv_raw", "conv_output_silu-0": "0.conv_out",
            "q_conv_predelta-0": "0.q", "k_conv_predelta-0": "0.k", "v_conv_predelta-0": "0.v",
            "attn_output-0": "0.gdn_out", "final_output-0": "0.norm_gated", "linear_attn_out-0": "0.attn_out",
            "conv_hist-0": "hist", "state_predelta-0": "0.state_recurrent",
            "attn_norm-3": "3.attn_norm", "Qcur_full-3": "3.qg", "gate_reshaped-3": "3.gate", "Qcur_normed-3": "3.q_norm",
            "Kcur_normed-3": "3.k_norm", "Qcur-3": "3.q", "Kcur-3": "3.k", "Vcur-3": "3.v", "attn_pregate-3": "3.attn_pregate",
            "attn_gated-3": "3.gated", "attn_output-3": "3.attn_out",
            "l_out-\(last)": "output.input", "result_norm": "output.norm",
        ]
        for layer in [0, 3] {
            names["attn_residual-\(layer)"] = "\(layer).attn_residual"
            names["attn_post_norm-\(layer)"] = "\(layer).post_norm"
            for (from, to) in end { names["\(from)-\(layer)"] = "\(layer).\(to)" }
            names["ffn_out-\(layer)"] = "\(layer).ffn_out"
            names["l_out-\(layer)"] = "\(layer).output"
        }
        return names
    }

    private static func guessing(_ i: Int) -> [String: String] {
        let own = [
            "tok_embd": "tok_embd", "hnorm": "hnorm", "enorm": "enorm", "eh_proj": "input", "attn_norm": "attn_norm",
            "Qcur_full": "qg", "gate": "gate", "Qcur_normed": "q_norm", "Kcur_normed": "k_norm", "Vcur": "v",
            "attn_pregate": "attn_pregate", "attn_out": "attn_out", "attn_residual": "attn_residual",
            "attn_post_norm": "post_norm", "ffn_out": "ffn_out", "post_ffn": "output",
        ]
        var names = ["h_nextn": "\(i).head_norm"]
        for (from, to) in own { names["mtp_\(from)-\(i)"] = "\(i).\(to)" }
        for (from, to) in end { names["\(from)-\(i)"] = "\(i).\(to)" }
        return names
    }
}

/// Receives ggml's per-node callback and writes the wanted tensors of one case.
final class Recorder {
    let isDrafter: Bool
    let shape: ModelShape
    private let names: CaptureNames
    var active = false
    var directory = URL(fileURLWithPath: "/")
    var index = CaseIndex(case: "", rows: 0, depth: 0, tokens: [], positions: [], logitRows: [], tensors: [:])
    var failure: Error?
    /// Every node seen while recording, one line each, to check the rebuilt graphs against.
    var trace: [String] = []

    init(isDrafter: Bool, shape: ModelShape) {
        self.isDrafter = isDrafter
        self.shape = shape
        names = CaptureNames(shape)
    }

    func begin(_ directory: URL, _ index: CaseIndex) {
        self.directory = directory
        self.index = index
        trace = []
        active = true
    }

    /// True when the node is one to save; ggml then computes the graph up to it and calls again.
    func wants(_ t: Tensor) -> Bool {
        guard active else { return false }
        trace.append(describe(t))
        return !captures(t).isEmpty
    }

    private func describe(_ t: Tensor) -> String {
        func one(_ t: Tensor) -> String {
            "\(String(cString: ggml_op_name(t.op))):\(t.name)[\(t.ne.map(String.init).joined(separator: ","))]\(String(cString: ggml_type_name(t.pointee.type)))"
        }
        return one(t) + " <- " + (0..<10).compactMap { t.src($0) }.map(one).joined(separator: " ")
    }

    /// The files a node gives: usually one, none for most nodes, several for attention and the delta-net.
    private func captures(_ t: Tensor) -> [(String, () throws -> ([Int], [Float]))] {
        guard shape.architecture == .qwen35 else { return plainCaptures(t) }
        var result: [(String, () throws -> ([Int], [Float]))] = []
        let name = t.name
        if let file = isDrafter ? names.drafter(name) : names.target(name) {
            result.append((file, { try (self.dimensions(file, t), floats(t)) }))
        }
        // llama.cpp leaves these unnamed in the MTP graph.
        let guessing = shape.guessingLayer
        if isDrafter, let i = guessing, t.op == GGML_OP_ROPE, let input = t.src(0)?.name {
            for part in ["q", "k"] where input == "mtp_\(part.uppercased())cur_normed-\(i)" {
                result.append(("\(i).\(part)", { try (self.dimensions("\(i).\(part)", t), floats(t)) }))
            }
        }
        if isDrafter, let i = guessing, t.op == GGML_OP_MUL, t.src(0)?.name == "mtp_attn_pregate-\(i)" {
            result.append(("\(i).gated", { try (self.dimensions("\(i).gated", t), floats(t)) }))
        }
        // What attention reads of the cache: the cells stored before this step.
        if t.op == GGML_OP_FLASH_ATTN_EXT, index.depth > 0, let k = t.src(1), let v = t.src(2),
           let cache = k.pointee.view_src?.name {
            // The whole name: "cache_k_l3" also starts the names of layers 31, 35 and 39.
            for layer in [3] + (guessing.map { [$0] } ?? []) where cache == "cache_k_l\(layer)" {
                result.append(("\(layer).state_k", { try self.stored(k) }))
                result.append(("\(layer).state_v", { try self.stored(v) }))
            }
        }
        if t.op == GGML_OP_GATED_DELTA_NET, t.src(5)?.name == "state_predelta-0" {
            result.append(("0.state_out", { try self.stateOut(t) }))
            for (i, file) in [(6, "0.pend_k"), (7, "0.pend_v"), (8, "0.pend_gb")] {
                if let pending = t.src(i), let count = t.src(9) { result.append((file, { try self.pending(pending, count, file) })) }
            }
        }
        return result
    }

    /// Rows of the cache view a flash attention node reads, [cells, heads, 256] for the cells before this step.
    func stored(_ t: Tensor) throws -> ([Int], [Float]) {
        // The node's source is the cache view permuted to [256, cells, heads].
        let (width, cells, heads) = (t.ne[0], t.ne[1], t.ne[2])
        guard cells >= index.depth else { throw CheckError("cache view of \(cells) cells for depth \(index.depth)") }
        let all = try floats(t)
        var out = [Float]()
        out.reserveCapacity(index.depth * heads * width)
        for cell in 0..<index.depth {
            for head in 0..<heads {
                let start = (head * cells + cell) * width
                out.append(contentsOf: all[start..<start + width])
            }
        }
        return ([index.depth, heads, width], out)
    }

    /// The state part of the delta-net node's result, which follows its output rows.
    private func stateOut(_ t: Tensor) throws -> ([Int], [Float]) {
        let size = 128 * 128 * shape.valueHeads
        var out = [Float](repeating: 0, count: size)
        out.withUnsafeMutableBytes { ggml_backend_tensor_get(t, $0.baseAddress, shape.valueWidth * index.rows * 4, $0.count) }
        return ([shape.valueHeads, 128, 128], out)
    }

    private func pending(_ t: Tensor, _ count: Tensor, _ file: String) throws -> ([Int], [Float]) {
        var rep: Int32 = 0
        ggml_backend_tensor_get(count, &rep, 0, 4)
        let n = Int(rep), all = try floats(t)
        let rowWidth = t.ne[0] * t.ne[1]
        if file == "0.pend_gb" {
            // [1, value heads, 2·slots]: the decays of the slots, then their betas.
            let slots = t.ne[2] / 2
            return ([2, n, shape.valueHeads], Array(all[0..<n * rowWidth]) + Array(all[slots * rowWidth..<(slots + n) * rowWidth]))
        }
        return ([n, t.ne[1], t.ne[0]], Array(all[0..<n * rowWidth]))
    }

    private func dimensions(_ file: String, _ t: Tensor) -> [Int] {
        let rows = index.rows, values = shape.valueHeads, heads = shape.queryHeads
        let suffix = String(file.split(separator: ".").last ?? "")
        switch suffix {
        case "conv_input": return [shape.channels, t.ne[0]]
        case "state_recurrent": return [values, 128, 128]
        case "q", "q_norm": return file.hasPrefix("0.") ? [rows, 16, 128] : [rows, heads, 256]
        case "k", "k_norm": return file.hasPrefix("0.") ? [rows, 16, 128] : [rows, 4, 256]
        case "v": return file.hasPrefix("0.") ? [rows, values, 128] : [rows, 4, 256]
        case "gdn_out": return [rows, values, 128]
        default:
            if file == "hist" { return [t.ne[1], t.ne[0]] }
            return [rows, t.ne.reduce(1, *) / max(rows, 1)]
        }
    }

    func receive(_ t: Tensor) {
        guard active, failure == nil else { return }
        do {
            for (file, read) in captures(t) {
                let (dimensions, values) = try read()
                try write(file, dimensions, values)
            }
        } catch {
            failure = error
        }
    }

    func write(_ file: String, _ shape: [Int], _ values: [Float]) throws {
        // Nothing pending, nothing to save.
        if values.isEmpty { return }
        guard shape.reduce(1, *) == values.count else { throw CheckError("\(file): shape \(shape) for \(values.count) values") }
        try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("\(file).f32")) }
        index.tensors[file] = .init(shape: shape)
    }

    /// Turns what was saved under another name into its documented form, and writes the index.
    func end() throws {
        active = false
        if let failure { throw failure }
        if index.tensors["hist"] != nil {
            let captured = CapturedCase.raw(directory, index)
            let history = try captured.values("hist")
            // The committed window starts after the pending columns that are replayed.
            let replayed = index.tensors["0.pend_k"]?.shape.first ?? 0
            let channels = shape.channels
            try write("0.state_conv", [3, channels], Array(history[replayed * channels..<(replayed + 3) * channels]))
            try FileManager.default.removeItem(at: directory.appendingPathComponent("hist.f32"))
            index.tensors["hist"] = nil
        }
        for (from, to) in [("0.pend_gb", ["0.pend_decay", "0.pend_beta"])] {
            guard let n = index.tensors[from]?.shape[1] else { continue }
            let values = try CapturedCase.raw(directory, index).values(from)
            let heads = shape.valueHeads
            try write(to[0], [n, heads], Array(values[0..<n * heads]))
            try write(to[1], [n, heads], Array(values[n * heads..<2 * n * heads]))
            try FileManager.default.removeItem(at: directory.appendingPathComponent("\(from).f32"))
            index.tensors[from] = nil
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(index).write(to: directory.appendingPathComponent("index.json"))
    }
}

let onNode: @convention(c) (UnsafeMutablePointer<ggml_tensor>?, Bool, UnsafeMutableRawPointer?) -> Bool = { t, ask, data in
    guard let t, let data else { return !ask }
    let recorder = Unmanaged<Recorder>.fromOpaque(data).takeUnretainedValue()
    if ask { return recorder.wants(t) }
    recorder.receive(t)
    return true
}

/// The four steps of CAPTURES.md.
func capture(modelPath: String, out: URL) throws {
    let shape = try ModelShape(path: modelPath)
    let target = Recorder(isDrafter: false, shape: shape), drafter = Recorder(isDrafter: true, shape: shape)
    let model = try FullModel(path: modelPath, microBatch: 512, hostStates: true, callback: onNode,
                              targetData: Unmanaged.passUnretained(target).toOpaque(),
                              drafterData: Unmanaged.passUnretained(drafter).toOpaque())
    let guessing = shape.guessingLayer
    let tokens = try model.tokenize(captureText)
    guard tokens.count >= 522 else { throw CheckError("the text has only \(tokens.count) tokens") }

    /// The states that go with `range`: of each row, the hidden state of the token before it.
    var states: [Int: [Float]] = [:]
    let zeros = [Float](repeating: 0, count: model.width)

    func state(before position: Int) throws -> [Float] {
        position == 0 ? zeros : try require(states[position - 1], "no hidden state of position \(position - 1)")
    }

    func step(_ range: Range<Int>) throws {
        try model.decode(Array(tokens[range]), at: range.lowerBound, allLogits: true)
        guard guessing != nil else { return }
        for (i, position) in range.enumerated() { states[position] = try model.hiddenState(row: i) }
    }
    func follow(_ range: Range<Int>) throws {
        guard guessing != nil else { return }
        try model.draft(Array(tokens[range]), states: try range.map(state(before:)), at: range.lowerBound)
    }

    let cases: [(name: String, before: [Range<Int>], step: Range<Int>)] = [
        ("c512", [], 0..<512),
        ("c5", [0..<512], 512..<517),
        ("c1", [0..<512], 512..<513),
        ("r5", [0..<512, 512..<517], 517..<522),
    ]
    for item in cases {
        model.clear()
        states = [:]
        for range in item.before {
            try step(range)
            try follow(range)
        }
        let directory = out.appendingPathComponent(item.name)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let rows = item.step.count
        let logitRows = rows > 16 ? stride(from: 15, to: rows, by: 16).map { $0 } : Array(0..<rows)
        let index = CaseIndex(case: item.name, rows: rows, depth: item.step.lowerBound, tokens: Array(tokens[item.step]),
                              positions: item.step.map(Int32.init), logitRows: logitRows, tensors: [:])

        // The output table's files and the MTP's go into the same case; one index holds both.
        target.begin(directory, index)
        try step(item.step)
        target.active = false
        try writeScores(model, model.target, "output", rows: rows, logitRows: logitRows, into: target)
        try target.trace.joined(separator: "\n").write(to: out.appendingPathComponent("\(item.name)-model.graph.txt"), atomically: true, encoding: .utf8)
        try target.end()
        var count = target.index.tensors.count

        if let guessing {
            drafter.begin(directory, target.index)
            try follow(item.step)
            drafter.active = false
            let h = try item.step.map(state(before:)).flatMap { $0 }
            try drafter.write("\(guessing).h", [rows, model.width], h)
            try writeScores(model, try model.drafter(), "\(guessing)", rows: rows, logitRows: logitRows, into: drafter)
            try drafter.trace.joined(separator: "\n").write(to: out.appendingPathComponent("\(item.name)-mtp.graph.txt"), atomically: true, encoding: .utf8)
            try drafter.end()
            count = drafter.index.tensors.count
        }
        let before = ["c512", "c5"].prefix(item.before.count)
        try checkState(CapturedCase(directory), after: try before.map { try CapturedCase(out.appendingPathComponent($0)) },
                       guessingLayer: guessing)
        print("\(item.name): \(rows) rows at depth \(item.step.lowerBound), \(count) tensors")
    }
}

/// `<prefix>.logits` for the chosen rows and `<prefix>.top` for every row.
func writeScores(_ model: FullModel, _ context: OpaquePointer, _ prefix: String, rows: Int, logitRows: [Int],
                         into recorder: Recorder) throws {
    var top = [Float](), kept = [Float]()
    for row in 0..<rows {
        let scores = UnsafeBufferPointer(start: try model.logits(context, row: row), count: model.vocabSize)
        var first = (id: 0, score: -Float.infinity), second = (id: 0, score: -Float.infinity)
        for (id, score) in scores.enumerated() {
            if score > first.score {
                second = first
                first = (id, score)
            } else if score > second.score {
                second = (id, score)
            }
        }
        top += [Float(first.id), first.score, Float(second.id), second.score]
        if logitRows.contains(row) { kept += scores }
    }
    try recorder.write("\(prefix).top", [rows, 4], top)
    try recorder.write("\(prefix).logits", [logitRows.count, model.vocabSize], kept)
}
