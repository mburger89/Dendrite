import Foundation
import llama

/// The largest absolute input of every matrix in every layer, as llama.cpp computes it over a file's reference texts and
/// chat prompts. Our accelerator paths take these as halves, which end at 65,504, and nothing there checks it.

/// Over this a matrix gets the float path.
let largestInputLimit: Float = 30_000

struct LargestInput: Equatable {
    var value: Float
    var sequence: String
    var position: Int
}

/// Receives ggml's per-node callback and keeps, for each weight matrix, the largest value that went into it.
final class LargestInputs {
    private(set) var largest: [String: LargestInput] = [:]
    /// The sequence that is being read, and the position of the first row of the decode.
    var sequence = ""
    var firstPosition = 0
    /// One line for every node of the graphs seen while `tracing`.
    var tracing = false
    private(set) var trace: [String] = []
    private(set) var failure: Error?

    /// True for the nodes to be looked at: products whose left side is a matrix of the file.
    func wants(_ t: Tensor) -> Bool {
        if tracing {
            func one(_ t: Tensor) -> String {
                "\(String(cString: ggml_op_name(t.op))):\(t.name)[\(t.ne.map(String.init).joined(separator: ","))]"
            }
            trace.append(one(t) + " <- " + (0..<3).compactMap { t.src($0) }.map(one).joined(separator: " "))
        }
        return t.op == GGML_OP_MUL_MAT && t.src(0)?.name.hasSuffix(".weight") == true
    }

    func receive(_ t: Tensor) {
        // The one token that is read for the trace is not one of the sequences.
        guard !tracing, failure == nil, let weight = t.src(0)?.name, let input = t.src(1) else { return }
        do {
            let values = try floats(input)
            add(weight, values, rowWidth: input.ne[0])
        } catch {
            failure = error
        }
    }

    /// The rows of `values` stand for the positions from `firstPosition` on.
    func add(_ weight: String, _ values: [Float], rowWidth: Int) {
        var top: Float = -1, at = 0
        for (i, value) in values.enumerated() {
            // Not a number is as far past any limit as infinity is.
            let size = value.isNaN ? .infinity : abs(value)
            if size > top { (top, at) = (size, i) }
        }
        if top > largest[weight]?.value ?? -1 {
            largest[weight] = LargestInput(value: top, sequence: sequence, position: firstPosition + at / max(1, rowWidth))
        }
    }

    /// A Markdown table, a row to a layer and a column to each matrix of a layer, and what stands over the limit.
    func table(layers: Int) -> String {
        let kinds = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
        func cell(_ name: String) -> String {
            largest[name].map { String(format: "%.1f", $0.value) } ?? "-"
        }
        var lines = ["| layer | " + kinds.joined(separator: " | ") + " |",
                     "|" + String(repeating: " --: |", count: kinds.count + 1)]
        for layer in 0..<layers {
            lines.append("| \(layer) | " + kinds.map { cell("blk.\(layer).\($0).weight") }.joined(separator: " | ") + " |")
        }
        func place(_ name: String, _ found: LargestInput) -> String {
            "\(name) \(String(format: "%.1f", found.value)) (\(found.sequence), position \(found.position))"
        }
        lines.append("")
        lines.append("Output table: " + (largest["output.weight"].map { place("output.weight", $0) }
            ?? largest["token_embd.weight"].map { place("token_embd.weight", $0) } ?? "not seen"))
        let top = largest.sorted { ($0.value.value, $1.key) > ($1.value.value, $0.key) }.prefix(8)
        lines.append("Largest: " + top.map { place($0.key, $0.value) }.joined(separator: "; "))
        let over = largest.filter { $0.value.value > largestInputLimit }.sorted { $0.key < $1.key }
        lines.append("Over \(Int(largestInputLimit)): " + (over.isEmpty ? "none" : over.map { place($0.key, $0.value) }.joined(separator: "; ")))
        return lines.joined(separator: "\n")
    }

    /// How many of a file's `layers` have all seven matrices; a table with a hole says nothing about that matrix.
    func requireAll(layers: Int) throws {
        for layer in 0..<layers {
            for kind in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
            where largest["blk.\(layer).\(kind).weight"] == nil {
                throw CheckError("no input was seen for blk.\(layer).\(kind).weight")
            }
        }
    }
}

private let onMatrix: @convention(c) (UnsafeMutablePointer<ggml_tensor>?, Bool, UnsafeMutableRawPointer?) -> Bool = { t, ask, data in
    guard let t, let data else { return !ask }
    let found = Unmanaged<LargestInputs>.fromOpaque(data).takeUnretainedValue()
    if ask { return found.wants(t) }
    found.receive(t)
    return true
}

/// Reads every text and chat prompt of `directory`'s tokens.json, in decodes of 512 with every row scored, since the
/// last layer is otherwise computed for the scored rows only. `trace` gets the nodes of the graph of one token.
func largestInputs(modelPath: String, directory: URL, trace: URL?) throws {
    let shape = try ModelShape(path: modelPath)
    let url = try fixtureInput("tokens.json", in: directory, for: shape)
    let tokens = try JSONDecoder().decode(TokensFile.self, from: Data(contentsOf: url))
    let found = LargestInputs()
    let model = try FullModel(path: modelPath, microBatch: 512, hostStates: false, guessing: false, callback: onMatrix,
                              targetData: Unmanaged.passUnretained(found).toOpaque())
    let sequences = textNames.compactMap { name in tokens.texts[name].map { (name, $0) } }
        + tokens.prompts.sorted { $0.key < $1.key }.map { ("chat \($0.key)", $0.value) }
    guard sequences.count > textNames.count else { throw CheckError("tokens.json lacks a text or a chat prompt") }
    for (name, ids) in sequences { try requireStart(ids, model.startToken, name) }
    if let trace {
        found.tracing = true
        found.sequence = "trace"
        model.clear()
        try watched("a decode", limit: 120) { try model.decode([sequences[0].1[0]], at: 0, allLogits: true) }
        try model.decode([sequences[0].1[1]], at: 1, allLogits: true)
        found.tracing = false
        try found.trace.joined(separator: "\n").write(to: trace, atomically: true, encoding: .utf8)
    }
    for (name, ids) in sequences {
        model.clear()
        found.sequence = name
        for start in stride(from: 0, to: ids.count, by: 512) {
            found.firstPosition = start
            try watched("a decode", limit: 120) {
                try model.decode(Array(ids[start..<min(start + 512, ids.count)]), at: start, allLogits: true)
            }
        }
        if let failure = found.failure { throw failure }
        print("\(name): \(ids.count) tokens read")
        fflush(stdout)
    }
    try found.requireAll(layers: shape.layers)
    print(found.table(layers: shape.layers))
}
