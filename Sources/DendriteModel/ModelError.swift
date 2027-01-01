import DendriteGGUF

public enum ModelError: Error, Equatable, CustomStringConvertible {
    case needsNewerSystem
    case missingValue(String)
    /// The kernels are written for one value of this, or for the few in `tried`; empty where `expected` is the only one.
    case unsupportedValue(key: String, expected: Int, found: Int, tried: [Int] = [])
    /// As `unsupportedValue`, for a setting that is not a number.
    case unsupportedSetting(key: String, found: String)
    case wrongShape(tensor: String, expected: [Int], found: [Int])
    case unsupportedType(tensor: String, type: TensorType)
    /// The caller asked for something that cannot be done, whatever the file.
    case badSettings(String)
    /// Something in the file that this engine cannot run, in words that carry nothing out of the file.
    case unusableFile(String)
    /// The file has a tensor that no part of the model reads, so what it is for would be left out.
    case unreadTensor(String)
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

    public var description: String {
        switch self {
        case .needsNewerSystem: "Dendrite needs an M5 or newer and macOS 26"
        case .missingValue(let key): "the file has no usable \(key)"
        case .unsupportedValue(let key, let expected, let found, let tried):
            "\(key) is \(found); only \((tried.isEmpty ? [expected] : tried).map(String.init).joined(separator: " or ")) is supported"
        case .unsupportedSetting(let key, let found): "\(key) is \(found), which is not supported"
        case .wrongShape(let tensor, let expected, let found): "\(tensor) has shape \(found), expected \(expected)"
        case .unsupportedType(let tensor, let type): "\(tensor) has the unsupported type \(type)"
        case .badSettings(let why), .unusableFile(let why): why
        case .unreadTensor(let name): "the file has \(name), which this kind of model does not read"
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
        }
    }
}
