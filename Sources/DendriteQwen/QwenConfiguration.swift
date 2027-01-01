import DendriteGGUF
import DendriteOps

/// The sizes of a Qwen model, read from the file's metadata and checked against its tensors, so that a file that does
/// not fit is refused before anything is made of it.
public struct QwenConfiguration: Sendable, Equatable {
    /// The layers of the model itself; the guessing (MTP) layer behind them is not counted.
    public let layers: Int
    public let width: Int
    public let feedForwardWidth: Int
    /// Every this many layers is one of attention; the others are delta-net layers.
    public let attentionInterval: Int
    public let vocabulary: Int
    /// The table the scores come from: `output.weight`, or the word table in a file that has one table for both.
    public let outputTensor: String
    public let rotaryBase: Float
    public let epsilon: Float
    /// What the kernels are compiled for.
    public let heads: HeadCounts
    /// The longest context the model was trained for, where the file says.
    public let trainedContext: Int?
    /// Whether the file holds a guessing (MTP) layer behind its own layers.
    public let hasGuessingLayer: Bool

    var outputShape: OutputShape {
        OutputShape(tensor: outputTensor, width: width, vocabulary: vocabulary, epsilon: epsilon)
    }

    public func isAttention(layer: Int) -> Bool { (layer + 1) % attentionInterval == 0 }

    public init(file: GGUFFile) throws {
        func integer(_ key: String) throws -> Int {
            guard case .int(let value) = file.metadata["qwen35.\(key)"] else {
                throw QwenError.missingValue("qwen35.\(key)")
            }
            return value
        }
        func number(_ key: String) throws -> Float {
            guard case .float(let value) = file.metadata["qwen35.\(key)"] else {
                throw QwenError.missingValue("qwen35.\(key)")
            }
            return Float(value)
        }
        func require(_ key: String, _ expected: Int) throws {
            let found = try integer(key)
            guard found == expected else {
                throw QwenError.unsupportedValue(key: "qwen35.\(key)", expected: expected, found: found)
            }
        }
        // The head counts go into the kernels, in the pairs that have been tried: the query heads say which value
        // heads go with them.
        let queryHeads = try integer("attention.head_count")
        guard let tried = HeadCounts.tried.first(where: { $0.query == queryHeads }) else {
            throw QwenError.unsupportedValue(key: "qwen35.attention.head_count", expected: HeadCounts.qwen27B.query,
                                             found: queryHeads, tried: HeadCounts.tried.map(\.query).sorted())
        }
        heads = tried
        try require("ssm.time_step_rank", tried.deltaValues)
        // The kernels are written for these sizes.
        let shape = DeltaNetShape(tried)
        let attention = tried.attention
        let fixed = [
            ("attention.head_count_kv", attention.kvHeads), ("attention.key_length", attention.headWidth),
            ("attention.value_length", attention.headWidth), ("rope.dimension_count", attention.rotated),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", shape.headSize), ("ssm.group_count", shape.keyHeads), ("ssm.inner_size", shape.outputs),
        ]
        for (key, expected) in fixed { try require(key, expected) }
        let guessing = file.metadata["qwen35.nextn_predict_layers"] == nil ? 0 : try integer("nextn_predict_layers")
        let blockCount = try integer("block_count")
        // Also keeps the difference below from overflowing: the file's numbers are 64 bits.
        guard guessing >= 0, guessing < blockCount else {
            throw QwenError.unusableFile("its layer counts are not usable")
        }
        layers = blockCount - guessing
        // Fewer blocks than the file holds would be read as a smaller model, without any other sign.
        let highest = file.tensors.keys.compactMap { name in
            name.hasPrefix("blk.") ? Int(name.dropFirst(4).prefix { $0 != "." }) : nil
        }.max()
        if let highest, highest >= blockCount {
            throw QwenError.tensorsBeyondBlockCount(index: highest, blockCount: blockCount)
        }
        width = try integer("embedding_length")
        feedForwardWidth = try integer("feed_forward_length")
        attentionInterval = try integer("full_attention_interval")
        rotaryBase = try number("rope.freq_base")
        epsilon = try number("attention.layer_norm_rms_epsilon")
        // The norms and the feed-forward kernels take rows four values at a time.
        guard layers > 0, attentionInterval > 0, width > 0, width % 4 == 0, feedForwardWidth > 0,
              feedForwardWidth % 4 == 0 else {
            throw QwenError.unusableFile("its layer count or widths are not usable")
        }

        let embedding = try file.tensor("token_embd.weight")
        guard embedding.shape.count == 2, embedding.shape[0] == width else {
            throw QwenError.wrongShape(tensor: embedding.name, expected: [width, 0], found: embedding.shape)
        }
        guard Embedding.types.contains(embedding.type) else {
            throw QwenError.unsupportedType(tensor: embedding.name, type: embedding.type)
        }
        vocabulary = embedding.shape[1]
        // Only a table that is really missing is stood in for. One of a type we can't read is an error: the word table
        // has the same shape and would give wrong text without a sign.
        do {
            outputTensor = try file.tensor("output.weight").name
        } catch GGUFError.missingTensor {
            outputTensor = "token_embd.weight"
        }
        try Self.check(file, outputTensor, [width, vocabulary], isMatrix: true)
        try Self.check(file, "output_norm.weight", [width], isMatrix: false)
        trainedContext = file.trainedContext(of: "qwen35")
        // The guessing layer is the block behind the model's own; some files declare one and leave it out.
        let guessingPrefix = "blk.\(layers)."
        hasGuessingLayer = guessing > 0 && file.tensors.keys.contains { $0.hasPrefix(guessingPrefix) }
        for index in 0..<(layers + (hasGuessingLayer ? 1 : 0)) {
            for tensor in layerTensors(index) {
                try Self.check(file, tensor.name, tensor.shape, isMatrix: tensor.isMatrix)
            }
        }
    }

    /// Every tensor of one layer: its name, its shape, and whether it is a matrix (the others are Float32). The layer
    /// behind the model's own is the guessing layer: one of attention with its `nextn` tensors.
    func layerTensors(_ index: Int) -> [(name: String, shape: [Int], isMatrix: Bool)] {
        let prefix = "blk.\(index)."
        var all: [(String, [Int], Bool)] = [
            ("attn_norm.weight", [width], false), ("post_attention_norm.weight", [width], false),
            ("ffn_gate.weight", [width, feedForwardWidth], true), ("ffn_up.weight", [width, feedForwardWidth], true),
            ("ffn_down.weight", [feedForwardWidth, width], true),
        ]
        if index == layers || isAttention(layer: index) {
            let attention = heads.attention
            let queries = attention.queryHeads * attention.headWidth, keys = attention.kvHeads * attention.headWidth
            all += [
                ("attn_q_norm.weight", [attention.headWidth], false), ("attn_k_norm.weight", [attention.headWidth], false),
                // A head's query and its gate.
                ("attn_q.weight", [width, 2 * queries], true), ("attn_k.weight", [width, keys], true),
                ("attn_v.weight", [width, keys], true), ("attn_output.weight", [queries, width], true),
            ]
        } else {
            let delta = DeltaNetShape(heads)
            all += [
                ("attn_qkv.weight", [width, delta.channels], true), ("attn_gate.weight", [width, delta.outputs], true),
                ("ssm_alpha.weight", [width, delta.valueHeads], true), ("ssm_beta.weight", [width, delta.valueHeads], true),
                ("ssm_out.weight", [delta.outputs, width], true), ("ssm_conv1d.weight", [4, delta.channels], false),
                ("ssm_a", [delta.valueHeads], false), ("ssm_dt.bias", [delta.valueHeads], false),
                ("ssm_norm.weight", [delta.headSize], false),
            ]
        }
        if index == layers {
            all += [
                ("nextn.eh_proj.weight", [2 * width, width], true), ("nextn.enorm.weight", [width], false),
                ("nextn.hnorm.weight", [width], false), ("nextn.shared_head_norm.weight", [width], false),
            ]
        }
        return all.map { (prefix + $0.0, $0.1, $0.2) }
    }

    private static func check(_ file: GGUFFile, _ name: String, _ shape: [Int], isMatrix: Bool) throws {
        let info = try file.tensor(name)
        guard info.shape == shape else {
            throw QwenError.wrongShape(tensor: name, expected: shape, found: info.shape)
        }
        guard isMatrix ? WeightMatrix.types.contains(info.type) : info.type == .f32 else {
            throw QwenError.unsupportedType(tensor: name, type: info.type)
        }
    }
}
