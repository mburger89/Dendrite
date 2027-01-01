import DendriteGGUF
import DendriteModel
import DendriteOps

/// What a file of a plain model says, checked whole before anything is made of it: every setting under the
/// architecture's name and every tensor. A setting or a tensor that nothing here reads is refused, as the model would
/// otherwise run without what it is for. Settings a header leaves out are worked out as llama.cpp b13468 does.
public struct LlamaConfiguration: Sendable, Equatable {
    public enum Architecture: String, Sendable, CaseIterable { case llama, mistral3, qwen2, qwen3 }

    public let architecture: Architecture
    public let layers, width, feedForwardWidth, vocabulary: Int
    public let epsilon: Float
    public let shape: AttentionShape
    /// These three are what `PositionTable` takes.
    public let base: Float
    public let stretch: PositionTable.Stretch
    public let queryScale: PositionTable.QueryScale?
    /// Biases on queries, keys and values.
    public let hasBiases: Bool
    /// The table the scores come from: `output.weight`, or the word table in a file that has one table for both.
    public let outputTensor: String
    /// The longest context the model was trained for, where the file says.
    public let trainedContext: Int?

    var outputShape: OutputShape {
        OutputShape(tensor: outputTensor, width: width, vocabulary: vocabulary, epsilon: epsilon)
    }

    public init(file: GGUFFile) throws {
        guard case .string(let name) = file.metadata["general.architecture"] else {
            throw ModelError.missingValue("general.architecture")
        }
        guard let architecture = Architecture(rawValue: name) else {
            throw ModelError.unsupportedSetting(key: "general.architecture", found: name)
        }
        self.architecture = architecture
        let header = Header(file: file, prefix: architecture.rawValue)
        try header.refuseUnknownKeys(of: architecture)
        trainedContext = file.trainedContext(of: architecture.rawValue)

        width = try header.integer("embedding_length")
        feedForwardWidth = try header.integer("feed_forward_length")
        layers = try header.integer("block_count")
        // The norms and the feed-forward kernels take rows four values at a time. The upper ends keep the sizes below
        // from overflowing.
        guard layers > 0, (4...1 << 20).contains(width), width % 4 == 0, (4...1 << 24).contains(feedForwardWidth),
              feedForwardWidth % 4 == 0 else {
            throw ModelError.unusableFile("its layer count or widths are not usable")
        }
        epsilon = try header.number("attention.layer_norm_rms_epsilon")
        shape = try Self.shape(header, architecture: architecture, width: width)
        (base, stretch, queryScale) = try Self.positions(header, file: file, architecture: architecture,
                                                         rotated: shape.rotated)

        let biases = ["attn_q.bias", "attn_k.bias", "attn_v.bias"]
        let allNames = Array(file.tensors.keys) + file.unreadableTensorNames
        hasBiases = allNames.contains { name in biases.contains { name.hasSuffix($0) } }

        let words = try file.tensor("token_embd.weight")
        guard words.shape.count == 2, words.shape[0] == width else {
            throw ModelError.wrongShape(tensor: words.name, expected: [width, 0], found: words.shape)
        }
        // The rows of a word table are picked out by the CPU, and only some formats are unpacked afterwards.
        guard Embedding.types.contains(words.type) else {
            throw ModelError.unsupportedType(tensor: words.name, type: words.type)
        }
        vocabulary = words.shape[1]

        // Only a table that is really missing is stood in for. One of a type we can't read is an error: the word table
        // has the same shape and would give wrong text without a sign.
        do {
            outputTensor = try file.tensor("output.weight").name
        } catch GGUFError.missingTensor {
            outputTensor = words.name
        }

        var read: Set<String> = [words.name, outputTensor, "output_norm.weight"]
        try Self.check(file, outputTensor, [width, vocabulary], types: WeightMatrix.types)
        try Self.check(file, "output_norm.weight", [width])
        if case .factors = stretch { read.insert("rope_freqs.weight") }
        // A file that names more layers than it has stops at the first tensor that is missing.
        for index in 0..<layers {
            for (name, expected, isMatrix) in layerTensors {
                let name = "blk.\(index).\(name)"
                try Self.check(file, name, expected, types: isMatrix ? WeightMatrix.types : [.f32])
                read.insert(name)
            }
        }
        // Fewer blocks than the file holds would be read as a smaller model, without any other sign.
        let highest = allNames.compactMap { name in
            name.hasPrefix("blk.") ? Int(name.dropFirst(4).prefix { $0 != "." }) : nil
        }.max()
        if let highest, highest >= layers {
            throw ModelError.tensorsBeyondBlockCount(index: highest, blockCount: layers)
        }
        // Sorted, so that the same file is always refused with the same name.
        if let unread = allNames.filter({ !read.contains($0) }).min() { throw ModelError.unreadTensor(unread) }
    }

    /// Every tensor of one layer: its name after `blk.N.`, its shape, and whether it is a matrix (the others are
    /// Float32 vectors).
    var layerTensors: [(name: String, shape: [Int], isMatrix: Bool)] {
        let queries = shape.queryHeads * shape.headWidth, keys = shape.kvHeads * shape.headWidth
        var all: [(String, [Int], Bool)] = [
            ("attn_norm.weight", [width], false), ("ffn_norm.weight", [width], false),
            ("attn_q.weight", [width, queries], true), ("attn_k.weight", [width, keys], true),
            ("attn_v.weight", [width, keys], true), ("attn_output.weight", [queries, width], true),
            ("ffn_gate.weight", [width, feedForwardWidth], true), ("ffn_up.weight", [width, feedForwardWidth], true),
            ("ffn_down.weight", [feedForwardWidth, width], true),
        ]
        if shape.hasNorms {
            all += [("attn_q_norm.weight", [shape.headWidth], false), ("attn_k_norm.weight", [shape.headWidth], false)]
        }
        if hasBiases {
            all += [("attn_q.bias", [queries], false), ("attn_k.bias", [keys], false), ("attn_v.bias", [keys], false)]
        }
        return all
    }

    private static func check(_ file: GGUFFile, _ name: String, _ shape: [Int],
                              types: Set<TensorType> = [.f32]) throws {
        let info = try file.tensor(name)
        guard info.shape == shape else {
            throw ModelError.wrongShape(tensor: name, expected: shape, found: info.shape)
        }
        guard types.contains(info.type) else { throw ModelError.unsupportedType(tensor: name, type: info.type) }
    }

    /// Each architecture's one shape that has been tried: what the kernels are compiled for.
    private static func shape(_ header: Header, architecture: Architecture, width: Int) throws -> AttentionShape {
        // llama.cpp's rotation for these: neighbours for the first two, halves of the head for the others.
        let pairs: AttentionShape.Pairs = architecture == .llama || architecture == .mistral3 ? .neighbours : .halves
        let candidates = AttentionShape.tried.filter {
            $0.pairs == pairs && $0.hasNorms == (architecture == .qwen3) && !$0.hasGate
        }
        let queryHeads = try header.integer("attention.head_count")
        let kvHeads = try header.integer("attention.head_count_kv", or: queryHeads)
        guard let first = candidates.first else {
            throw ModelError.unusableFile("no shape of \(architecture.rawValue) has been tried")
        }
        guard let shape = candidates.first(where: { $0.queryHeads == queryHeads }) else {
            throw header.unsupported("attention.head_count", expected: first.queryHeads, found: queryHeads,
                                     tried: candidates.map(\.queryHeads))
        }
        guard kvHeads == shape.kvHeads else {
            throw header.unsupported("attention.head_count_kv", expected: shape.kvHeads, found: kvHeads)
        }
        // Both lengths are the width over the query heads where the header has none, each on its own.
        let keyLength = try header.integer("attention.key_length", or: width / queryHeads)
        guard keyLength == shape.headWidth else {
            throw header.unsupported("attention.key_length", expected: shape.headWidth, found: keyLength)
        }
        let valueLength = try header.integer("attention.value_length", or: width / queryHeads)
        guard valueLength == keyLength else {
            throw header.unsupported("attention.value_length", expected: keyLength, found: valueLength)
        }
        let rotated = try header.integer("rope.dimension_count", or: keyLength)
        guard rotated == shape.rotated else {
            throw header.unsupported("rope.dimension_count", expected: shape.rotated, found: rotated)
        }
        return shape
    }

    private static func positions(
        _ header: Header, file: GGUFFile, architecture: Architecture, rotated: Int
    ) throws -> (Float, PositionTable.Stretch, PositionTable.QueryScale?) {
        let base = try header.number("rope.freq_base", or: 10000)
        guard base > 1, base.isFinite else { throw ModelError.unusableFile("the rotary base \(base) is not usable") }
        // The context the model was trained with, which YaRN and the query scale count in.
        let originalKey = "rope.scaling.original_context_length"
        var original: Int?
        if header.has(originalKey) { original = try header.integer(originalKey) }
        if let original, original <= 0 { throw header.badSetting(originalKey, "\(original)") }

        var stretch = PositionTable.Stretch.none
        let factor = try header.number("rope.scaling.factor", or: 1)
        if header.has("rope.scaling.type") {
            let type = try header.text("rope.scaling.type")
            guard type == "yarn" else { throw header.badSetting("rope.scaling.type", type) }
            guard factor > 0, factor.isFinite else { throw header.badSetting("rope.scaling.factor", "\(factor)") }
            let trained = try original ?? header.integer("context_length")
            guard trained > 0 else { throw header.badSetting("context_length", "\(trained)") }
            // A logarithm is taken of each of these.
            func beta(_ name: String, or missing: Float) throws -> Float {
                let value = try header.number(name, or: missing)
                guard value > 0, value.isFinite else { throw header.badSetting(name, "\(value)") }
                return value
            }
            let logMultiplier = try header.number("rope.scaling.yarn_log_multiplier", or: 0)
            guard logMultiplier >= 0, logMultiplier.isFinite else {
                throw header.badSetting("rope.scaling.yarn_log_multiplier", "\(logMultiplier)")
            }
            stretch = .yarn(factor: factor, original: trained,
                            betaFast: try beta("rope.scaling.yarn_beta_fast", or: 32),
                            betaSlow: try beta("rope.scaling.yarn_beta_slow", or: 1), logMultiplier: logMultiplier)
        } else if factor != 1 {
            // llama.cpp would turn every position slower by it.
            throw header.badSetting("rope.scaling.factor", "\(factor) without a type")
        }

        // A table of factors in the file, which llama.cpp reads for these two only. Elsewhere it is a tensor that no
        // layer reads.
        if architecture == .llama || architecture == .mistral3, let info = file.tensors["rope_freqs.weight"] {
            guard stretch == .none else {
                throw ModelError.unusableFile("it has both rope_freqs.weight and \(header.prefix).rope.scaling")
            }
            try check(file, info.name, [rotated / 2])
            let factors = file.withBytes(of: info) { bytes in
                (0..<rotated / 2).map { bytes.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
            }
            guard factors.allSatisfy({ $0 > 0 && $0.isFinite }) else {
                throw ModelError.unusableFile("rope_freqs.weight has a factor that is not a positive number")
            }
            stretch = .factors(factors)
        }

        var queryScale: PositionTable.QueryScale?
        if header.has("attention.temperature_scale") {
            let scale = try header.number("attention.temperature_scale")
            if scale != 0 {
                guard scale > 0, scale.isFinite else {
                    throw header.badSetting("attention.temperature_scale", "\(scale)")
                }
                guard let original else { throw ModelError.missingValue(header.key(originalKey)) }
                queryScale = PositionTable.QueryScale(scale: scale, length: original)
            }
        }
        return (base, stretch, queryScale)
    }
}

/// The metadata under the architecture's name.
private struct Header {
    /// What llama.cpp reads of these files and we apply, or what changes nothing (the sizes for the tokenizer and the
    /// context, and the note that a model was trained on with YaRN).
    private static let known: Set<String> = [
        "block_count", "context_length", "embedding_length", "feed_forward_length", "vocab_size", "expert_count",
        "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
        "attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.dimension_count", "rope.scaling.type",
        "rope.scaling.factor", "rope.scaling.original_context_length", "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow", "rope.scaling.finetuned",
    ]
    /// llama.cpp reads these for mistral3 only.
    private static let knownOfMistral3: Set<String> = [
        "rope.scaling.yarn_log_multiplier", "attention.temperature_scale",
    ]

    let file: GGUFFile
    let prefix: String

    func key(_ name: String) -> String { "\(prefix).\(name)" }
    func has(_ name: String) -> Bool { file.metadata[key(name)] != nil }

    func refuseUnknownKeys(of architecture: LlamaConfiguration.Architecture) throws {
        let start = prefix + "."
        let allowed = architecture == .mistral3 ? Self.known.union(Self.knownOfMistral3) : Self.known
        let keys = Array(file.metadata.keys) + Array(file.longArrays.keys)
        if let unknown = keys.filter({ $0.hasPrefix(start) && !allowed.contains(String($0.dropFirst(start.count))) })
            .min() {
            let found = file.metadata[unknown].map(Self.describe) ?? "a list"
            throw ModelError.unsupportedSetting(key: unknown, found: found)
        }
        if has("expert_count") {
            let experts = try integer("expert_count")
            guard experts == 0 else { throw unsupported("expert_count", expected: 0, found: experts) }
        }
    }

    private static func describe(_ value: GGUFValue) -> String {
        switch value {
        case .int(let value): "\(value)"
        case .float(let value): "\(value)"
        case .string(let value): value
        case .bool(let value): "\(value)"
        case .array: "a list"
        }
    }

    func integer(_ name: String) throws -> Int {
        guard case .int(let value) = file.metadata[key(name)] else { throw ModelError.missingValue(key(name)) }
        return value
    }

    /// `or` where the header has none; a value of another kind is still an error.
    func integer(_ name: String, or missing: Int) throws -> Int {
        has(name) ? try integer(name) : missing
    }

    func number(_ name: String) throws -> Float {
        guard case .float(let value) = file.metadata[key(name)] else { throw ModelError.missingValue(key(name)) }
        return Float(value)
    }

    func number(_ name: String, or missing: Float) throws -> Float {
        has(name) ? try number(name) : missing
    }

    func text(_ name: String) throws -> String {
        guard case .string(let value) = file.metadata[key(name)] else { throw ModelError.missingValue(key(name)) }
        return value
    }

    func unsupported(_ name: String, expected: Int, found: Int, tried: [Int] = []) -> ModelError {
        .unsupportedValue(key: key(name), expected: expected, found: found, tried: tried.count > 1 ? tried : [])
    }

    func badSetting(_ name: String, _ found: String) -> ModelError {
        .unsupportedSetting(key: key(name), found: found)
    }
}
