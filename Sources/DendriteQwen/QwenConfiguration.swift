import DendriteGGUF
import DendriteOps

public enum QwenError: Error, Equatable, CustomStringConvertible {
    case needsNewerSystem
    case missingValue(String)
    /// The kernels are written for one value of this.
    case unsupportedValue(key: String, expected: Int, found: Int)
    case wrongShape(tensor: String, expected: [Int], found: [Int])
    case unsupportedType(tensor: String, type: TensorType)
    case badSettings(String)
    /// The file has tensors of a layer that `block_count` does not count.
    case tensorsBeyondBlockCount(index: Int, blockCount: Int)
    /// The file and the buffers together are more than the GPU is meant to hold.
    case tooLargeForMemory(bytes: Int, limit: Int)
    /// A score of the step was not a number, or the best one was infinite.
    case unusableScores
    /// An earlier step failed, so what the model remembers cannot be trusted.
    case needsReset
    case fileTooLarge(bytes: Int, limit: Int)
    case emptyStep
    case tooManyTokens(tokens: Int, maxRows: Int)
    case contextFull(tokens: Int, capacity: Int)
    case unknownToken(Int32)
    case cannotKeep(accepted: Int, allowed: ClosedRange<Int>)
    /// `keep` before the first step, or after a failed one.
    case nothingToKeep
    /// Guessing was asked of a file without the layer that does it.
    case noGuessingLayer
    /// The quick head was asked of an output table it cannot reduce.
    case quickHeadUnsupported(type: TensorType, width: Int)

    public var description: String {
        switch self {
        case .needsNewerSystem: "Dendrite needs an M5 or newer and macOS 26"
        case .missingValue(let key): "the file has no usable \(key)"
        case .unsupportedValue(let key, let expected, let found): "\(key) is \(found); only \(expected) is supported"
        case .wrongShape(let tensor, let expected, let found): "\(tensor) has shape \(found), expected \(expected)"
        case .unsupportedType(let tensor, let type): "\(tensor) has the unsupported type \(type)"
        case .badSettings(let why): why
        case .tensorsBeyondBlockCount(let index, let blockCount):
            "the file has tensors of layer \(index), but its block_count is \(blockCount)"
        case .tooLargeForMemory(let bytes, let limit):
            "Metal would hold \(bytes) bytes of tensors and buffers, over the \(limit) recommended for this GPU"
        case .unusableScores: "a score is not a usable number; reset the model"
        case .needsReset: "an earlier step failed; reset the model"
        case .fileTooLarge(let bytes, let limit): "the layers' tensors take \(bytes) bytes, more than one buffer's \(limit)"
        case .emptyStep: "a step needs at least one token"
        case .tooManyTokens(let tokens, let maxRows): "\(tokens) tokens in one step, at most \(maxRows)"
        case .contextFull(let tokens, let capacity): "the context holds \(capacity) tokens, not \(tokens)"
        case .unknownToken(let token): "no token \(token) in the vocabulary"
        case .cannotKeep(let accepted, let allowed): "keep(\(accepted)) where only \(allowed) is possible"
        case .nothingToKeep: "there is no step to keep tokens of"
        case .noGuessingLayer: "the file has no guessing (MTP) layer, so the model cannot be made with guessing"
        case .quickHeadUnsupported(let type, let width):
            "the quick head needs a Q6_K output table with rows of a multiple of 1024 weights; this one is \(type) "
                + "with rows of \(width). Guess with the full table"
        }
    }
}

/// The sizes of a Qwen3.8 model, read from the file's metadata and checked against the tensors that belong to no
/// single layer. Each layer checks its own.
public struct QwenConfiguration: Sendable, Equatable {
    /// The layers of the model itself; the guessing (MTP) layer behind them is not counted.
    public let layers: Int
    public let width: Int
    public let feedForwardWidth: Int
    /// Every this many layers is one of attention; the others are delta-net layers.
    public let attentionInterval: Int
    public let vocabulary: Int
    public let rotaryBase: Float
    public let epsilon: Float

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
        // The kernels are written for these sizes.
        let fixed = [
            ("attention.head_count", AttentionWorkspace.heads), ("attention.head_count_kv", KVCache.kvHeads),
            ("attention.key_length", KVCache.headWidth), ("attention.value_length", KVCache.headWidth),
            ("rope.dimension_count", 64), ("ssm.conv_kernel", 4), ("ssm.state_size", DeltaNetShape.headSize),
            ("ssm.group_count", DeltaNetShape.keyHeads), ("ssm.time_step_rank", DeltaNetShape.valueHeads),
            ("ssm.inner_size", DeltaNetShape.outputs),
        ]
        for (key, expected) in fixed {
            let found = try integer(key)
            guard found == expected else {
                throw QwenError.unsupportedValue(key: "qwen35.\(key)", expected: expected, found: found)
            }
        }
        let guessing = file.metadata["qwen35.nextn_predict_layers"] == nil ? 0 : try integer("nextn_predict_layers")
        let blockCount = try integer("block_count")
        // Also keeps the difference below from overflowing: the file's numbers are 64 bits.
        guard guessing >= 0, guessing < blockCount else {
            throw QwenError.badSettings("the file's layer counts are not usable")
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
            throw QwenError.badSettings("the file's layer count or widths are not usable")
        }

        // Buffers are sized by this before any layer looks at its tensors, so it has to be one that the file really has.
        let gate = try file.tensor("blk.0.ffn_gate.weight")
        guard gate.shape == [width, feedForwardWidth] else {
            throw QwenError.wrongShape(tensor: gate.name, expected: [width, feedForwardWidth], found: gate.shape)
        }

        let embedding = try file.tensor("token_embd.weight")
        guard embedding.shape.count == 2, embedding.shape[0] == width else {
            throw QwenError.wrongShape(tensor: embedding.name, expected: [width, 0], found: embedding.shape)
        }
        guard embedding.type == .f32 || embedding.type == .iq4_XS else {
            throw QwenError.unsupportedType(tensor: embedding.name, type: embedding.type)
        }
        vocabulary = embedding.shape[1]
        for (name, shape) in [("output_norm.weight", [width]), ("output.weight", [width, vocabulary])] {
            let info = try file.tensor(name)
            guard info.shape == shape else {
                throw QwenError.wrongShape(tensor: name, expected: shape, found: info.shape)
            }
        }
        let norm = try file.tensor("output_norm.weight")
        guard norm.type == .f32 else { throw QwenError.unsupportedType(tensor: norm.name, type: norm.type) }
    }
}
