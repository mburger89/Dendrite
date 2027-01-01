import DendriteGGUF
import Foundation

/// A GGUF file of a made-up model of one of the four kinds `LlamaModel` runs: the head counts of the file it stands
/// for, but narrow rows, few layers and a small vocabulary, filled with random values: the matrices with ones that a half holds exactly (see `add`), the rest with any Float32.
/// The vocabulary is over 4096, so
/// that the search for the best token takes more than one chunk.
public struct TinyLlama: Sendable {
    public enum Kind: String, CaseIterable, Sendable { case llama, mistral3, qwen2, qwen3 }

    public enum Value: Sendable {
        case int(Int), float(Float), string(String), strings([String]), ints([Int32])
    }

    public struct Tensor: Sendable {
        public var shape: [Int]
        public var type: TensorType
        public var data: Data
        /// A type number written in place of `type`'s, for a type that `TensorType` does not list.
        public var rawType: UInt32?

        public init(shape: [Int], type: TensorType = .f32, data: Data, rawType: UInt32? = nil) {
            (self.shape, self.type, self.data, self.rawType) = (shape, type, data, rawType)
        }
    }

    public let kind: Kind
    public let layers, width, feedForward, vocabulary, queryHeads, kvHeads: Int
    public var headWidth: Int { 128 }
    public var tensors: [String: Tensor] = [:]
    /// By full key.
    public var metadata: [String: Value] = [:]
    private var random: UInt64

    public init(_ kind: Kind, seed: UInt64 = 11, layers: Int = 2, width: Int = 64, feedForward: Int = 96,
                vocabulary: Int = 9000) {
        self.kind = kind
        (self.layers, self.width, self.feedForward, self.vocabulary) = (layers, width, feedForward, vocabulary)
        (queryHeads, kvHeads) = kind == .qwen2 ? (28, 4) : (32, 8)
        random = seed
        set("block_count", .int(layers))
        set("context_length", .int(4096))
        set("embedding_length", .int(width))
        set("feed_forward_length", .int(feedForward))
        set("attention.head_count", .int(queryHeads))
        set("attention.head_count_kv", .int(kvHeads))
        set("attention.key_length", .int(headWidth))
        set("attention.value_length", .int(headWidth))
        set("attention.layer_norm_rms_epsilon", .float(1e-5))
        set("rope.freq_base", .float(kind == .llama ? 5e5 : kind == .mistral3 ? 1e8 : 1e6))
        metadata["general.architecture"] = .string(kind.rawValue)
        if kind == .mistral3 {
            // A short context of the training, so that a test's tokens pass the steps of the query scale.
            set("rope.scaling.type", .string("yarn"))
            set("rope.scaling.factor", .float(48))
            set("rope.scaling.yarn_beta_fast", .float(32))
            set("rope.scaling.yarn_beta_slow", .float(1))
            set("rope.scaling.yarn_log_multiplier", .float(1))
            set("rope.scaling.original_context_length", .int(32))
            set("attention.temperature_scale", .float(0.1))
        }
        fill()
    }

    public mutating func set(_ key: String, _ value: Value?) {
        metadata["\(kind.rawValue).\(key)"] = value
    }

    private mutating func fill() {
        let w = width, queries = queryHeads * headWidth, keys = kvHeads * headWidth
        add("token_embd.weight", [w, vocabulary], -1...1)
        add("output_norm.weight", [w], 0.5...1.5)
        add("output.weight", [w, vocabulary], -1...1)
        if kind == .llama { add("rope_freqs.weight", [headWidth / 2], 0.5...4) }
        for index in 0..<layers {
            let prefix = "blk.\(index)."
            add(prefix + "attn_norm.weight", [w], 0.5...1.5)
            add(prefix + "ffn_norm.weight", [w], 0.5...1.5)
            add(prefix + "attn_q.weight", [w, queries], -0.2...0.2)
            add(prefix + "attn_k.weight", [w, keys], -0.2...0.2)
            add(prefix + "attn_v.weight", [w, keys], -0.3...0.3)
            add(prefix + "attn_output.weight", [queries, w], -0.05...0.05)
            add(prefix + "ffn_gate.weight", [w, feedForward], -0.3...0.3)
            add(prefix + "ffn_up.weight", [w, feedForward], -0.3...0.3)
            add(prefix + "ffn_down.weight", [feedForward, w], -0.2...0.2)
            if kind == .qwen3 {
                add(prefix + "attn_q_norm.weight", [headWidth], 0.5...1.5)
                add(prefix + "attn_k_norm.weight", [headWidth], 0.5...1.5)
            }
            if kind == .qwen2 {
                add(prefix + "attn_q.bias", [queries], -0.5...0.5)
                add(prefix + "attn_k.bias", [keys], -0.5...0.5)
                add(prefix + "attn_v.bias", [keys], -0.5...0.5)
            }
        }
    }

    /// A matrix's values are rounded to halves. The accelerators' paths round Float32 matrices to halves themselves, and
    /// `MatMulTests` judges that on its own; rounding here keeps it out of a test of the model. Vectors stay Float32, as
    /// the files hold them, so that a loader or kernel that cut them short would show.
    public mutating func add(_ name: String, _ shape: [Int], _ range: ClosedRange<Float>) {
        let values = (0..<shape.reduce(1, *)).map { _ -> Float in
            random = random &* 6364136223846793005 &+ 1442695040888963407
            let value = range.lowerBound + Float(random >> 40) / Float(1 << 24) * (range.upperBound - range.lowerBound)
            return shape.count == 2 ? Float(Float16(value)) : value
        }
        store(name, shape, values)
    }

    public mutating func store(_ name: String, _ shape: [Int], _ values: [Float]) {
        tensors[name] = Tensor(shape: shape, data: values.withUnsafeBytes { Data($0) })
    }

    /// With the tokenizer's lists, a token for each the model scores.
    public func withVocabulary() -> TinyLlama {
        var model = self
        model.metadata.merge(TinyVocabulary.header(splitting: "qwen2", count: vocabulary)) { $1 }
        return model
    }

    public func values(_ name: String) -> [Float] {
        tensors[name]?.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } ?? []
    }

    public func open() throws -> GGUFFile {
        let url = try write()
        defer { try? FileManager.default.removeItem(at: url) }
        return try GGUFFile(url: url)  // The mapping outlives the name.
    }

    /// The model as a file in the temporary folder, for the caller to remove.
    public func write() throws -> URL {
        var header = HeaderWriter(), data = Data()
        header.start()
        header.put(UInt64(tensors.count))
        header.put(UInt64(metadata.count))
        for (key, value) in metadata.sorted(by: { $0.key < $1.key }) {
            header.put(key)
            header.put(value)
        }
        for (name, tensor) in tensors.sorted(by: { $0.key < $1.key }) {
            header.put(name)
            header.put(UInt32(tensor.shape.count))
            for size in tensor.shape { header.put(UInt64(size)) }
            header.put(tensor.rawType ?? tensor.type.rawValue)
            header.put(UInt64(data.count))
            data.append(tensor.data)
            while data.count % 32 != 0 { data.append(0) }
        }
        return try header.write(before: data)
    }
}
