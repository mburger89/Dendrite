import Accelerate
import DendriteTestSupport
import Foundation
import DendriteGGUF
import DendriteOps

/// A GGUF file with one attention layer of a model's head sizes but a narrow width, filled with random Float32, and
/// the same layer computed in plain Swift.
struct SmallModel {
    static let width = 64, feedForward = 96, index = 3

    /// Name to (shape as GGUF stores it, values). A matrix is [outputs][inputs] in memory.
    private(set) var tensors: [String: (shape: [Int], values: [Float])] = [:]

    let heads: HeadCounts

    /// The attention layer of the made-up model's guessing layer, for the plain computation of a guess.
    init(guessingLayerOf tiny: TinyModel) {
        var tensors: [String: (shape: [Int], values: [Float])] = [:]
        for (name, tensor) in tiny.tensors where name.hasPrefix("blk.3.") && !name.contains("nextn") {
            let short = String(name.dropFirst("blk.3.".count).dropLast(".weight".count))
            tensors[short] = (tensor.shape, tiny.values(name))
        }
        self.tensors = tensors
        heads = tiny.heads
    }

    /// Written into the file's metadata when set.
    var rotaryBase: Float?

    init(seed: UInt64, heads: HeadCounts = .qwen27B) {
        self.heads = heads
        let queries = heads.query * 256
        var state = seed
        func add(_ name: String, _ shape: [Int], scale: Float) {
            let values = (0..<shape.reduce(1, *)).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return (Float(state >> 40) / Float(1 << 24) * 2 - 1) * scale
            }
            tensors[name] = (shape, values)
        }
        let w = Self.width, ff = Self.feedForward
        for name in ["attn_norm", "post_attention_norm"] { add(name, [w], scale: 2) }
        for name in ["attn_q_norm", "attn_k_norm"] { add(name, [256], scale: 2) }
        add("attn_q", [w, 2 * queries], scale: 0.6)
        add("attn_k", [w, 1024], scale: 0.6)
        add("attn_v", [w, 1024], scale: 0.3)
        add("attn_output", [queries, w], scale: 0.05)
        add("ffn_gate", [w, ff], scale: 0.3)
        add("ffn_up", [w, ff], scale: 0.3)
        add("ffn_down", [ff, w], scale: 0.2)
    }

    func open() throws -> GGUFFile {
        var header = Data(), data = Data()
        func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { header.append(contentsOf: $0) } }
        func put(_ text: String) {
            put(UInt64(text.utf8.count))
            header.append(contentsOf: text.utf8)
        }
        header.append(contentsOf: "GGUF".utf8)
        put(UInt32(3))
        put(UInt64(tensors.count))
        put(UInt64(rotaryBase == nil ? 0 : 1))
        if let rotaryBase {
            put("qwen35.rope.freq_base")
            put(UInt32(6))  // f32
            put(rotaryBase.bitPattern)
        }
        for (name, tensor) in tensors.sorted(by: { $0.key < $1.key }) {
            put("blk.\(Self.index).\(name).weight")
            put(UInt32(tensor.shape.count))
            for size in tensor.shape { put(UInt64(size)) }
            put(UInt32(0))  // f32
            put(UInt64(data.count))
            tensor.values.withUnsafeBytes { data.append(contentsOf: $0) }
            while data.count % 32 != 0 { data.append(0) }
        }
        while header.count % 32 != 0 { header.append(0) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
        try (header + data).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try GGUFFile(url: url)  // The mapping outlives the name.
    }

    private func values(_ name: String) -> [Float] { tensors[name]?.values ?? [] }

    private func multiply(_ name: String, _ row: [Float]) -> [Float] {
        let weights = values(name)
        return weights.withUnsafeBufferPointer { w in
            (0..<weights.count / row.count).map { o in
                var sum: Float = 0
                vDSP_dotpr(row, 1, w.baseAddress! + o * row.count, 1, &sum, vDSP_Length(row.count))
                return sum
            }
        }
    }

    /// Stored keys and values as the reference keeps them: one array per key/value head, grown token by token.
    struct State {
        var keys: [[Float]] = Array(repeating: [], count: 4)
        var values: [[Float]] = Array(repeating: [], count: 4)
    }

    /// One token at `position`, which must be the number of tokens in `state`.
    func step(_ input: [Float], position: Int, state: inout State) -> [Float] {
        let n = Reference.norm(input, values("attn_norm"))
        let qg = multiply("attn_q", n), k = multiply("attn_k", n), v = multiply("attn_v", n)
        for h in 0..<4 {
            let normed = Reference.norm(Array(k[h * 256..<(h + 1) * 256]), values("attn_k_norm"))
            state.keys[h] += Reference.rotate(normed, position: position).map { Float(Float16($0)) }
            state.values[h] += v[h * 256..<(h + 1) * 256].map { Float(Float16($0)) }
        }
        var gated: [Float] = []
        for h in 0..<heads.query {
            let normed = Reference.norm(Array(qg[h * 512..<h * 512 + 256]), values("attn_q_norm"))
            let out = Reference.attention(query: Reference.rotate(normed, position: position),
                                          keys: state.keys[h / (heads.query / 4)], values: state.values[h / (heads.query / 4)],
                                          capacity: position + 1, kvHead: 0, visible: position + 1)
            gated += (0..<256).map { out[$0] / (1 + exp(-qg[h * 512 + 256 + $0])) }
        }
        let residual = vDSP.add(input, multiply("attn_output", gated))
        let m = Reference.norm(residual, values("post_attention_norm"))
        let gate = multiply("ffn_gate", m), up = multiply("ffn_up", m)
        let swiglu = gate.indices.map { gate[$0] / (1 + exp(-gate[$0])) * up[$0] }
        return vDSP.add(residual, multiply("ffn_down", swiglu))
    }
}
