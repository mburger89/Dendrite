import DendriteGGUF
import DendriteInterface
import DendriteMetal
import DendriteModel
import DendriteOps
import DendriteQwen

/// The interface's problem for any error of the engine: the only place that turns one into one. Its sentence is for the
/// person using the app, so it never carries what an error says about paths, the GPU's messages or text of a chat.
func problem(_ error: any Error) -> DendriteProblem {
    switch error {
    case let problem as DendriteProblem: problem
    case let error as GPUError: problem(error)
    case is GGUFError: DendriteProblem(.file, "The file can't be read, or is damaged or incomplete.")
    case let error as ModelError: problem(error)
    case let error as TokenizerError: problem(error)
    case let error as SamplerError: problem(error)
    case let error as PickError: problem(error)
    case let error as MatMulError: problem(error)
    case let error as DeltaNetError: problem(error)
    case let error as AttentionLayerError: problem(error)
    case let error as DeltaNetLayerError: problem(error)
    default: broken
    }
}

private let mac = DendriteProblem(.mac, "Dendrite needs an M5 or newer and macOS 26.")
private let broken = DendriteProblem(.gpu, "The GPU failed, or part of Dendrite is missing.")

private func file(_ what: String) -> DendriteProblem { DendriteProblem(.file, "Dendrite can't run this file: \(what).") }

private func misuse(_ what: String) -> DendriteProblem { DendriteProblem(.misuse, what) }

private func context(_ tokens: Int, _ capacity: Int) -> DendriteProblem {
    DendriteProblem(.context, "\(tokens) tokens do not fit: the context can hold \(capacity).")
}

private func wrongShape(_ tensor: String, _ expected: [Int], _ found: [Int]) -> DendriteProblem {
    file("tensor \(shown(tensor)) has the shape \(found), not \(expected)")
}

private func wrongType(_ tensor: String, _ type: TensorType) -> DendriteProblem {
    file("tensor \(shown(tensor)) is in the number format \(type), which it can't use there")
}

/// A name or setting out of a file, which may hold anything, a path included: shown only where it looks like a name.
private func shown(_ text: String) -> String {
    let plain = text.utf8.count <= 64 && text.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "._-".contains($0)) }
    return plain && !text.isEmpty ? text : "(unreadable)"
}

/// What a self-test's error says. It reads no file, so a matrix that does not fit is Dendrite's own fault.
func selfTestProblem(_ error: any Error) -> DendriteProblem {
    let found = problem(error)
    return found.kind == .file ? broken : found
}

/// A number of bytes as people read it: in units of 10^9, whole from 10 on, else with one decimal, and below 0.1 GB
/// in units of 10^6, as it would read "0.0 GB".
private func gigabytes(_ bytes: Int) -> String {
    let value = Double(bytes) / 1e9
    if value < 0.1 { return "\(max(1, Int((value * 1000).rounded()))) MB" }
    // From 9.95 on, one decimal would round to "10.0".
    return value < 9.95 ? "\((value * 10).rounded() / 10) GB" : "\(Int(value.rounded())) GB"
}

/// For a model that would fit this Mac's GPU alone. What the app holds need not be models.
func noRoom(for bytes: Int, beside held: Int, limit: Int) -> DendriteProblem {
    DendriteProblem(.memory, "The model needs about \(gigabytes(bytes)) and this app already holds \(gigabytes(held)) "
        + "of GPU memory: together more than the \(gigabytes(limit)) this Mac's GPU may hold.")
}

private func problem(_ error: GPUError) -> DendriteProblem {
    switch error {
    case .noDevice: mac
    case .allocationFailed(let bytes):
        DendriteProblem(.memory, "Dendrite needs about \(gigabytes(bytes)) of GPU memory in one piece and could not get it.")
    case .noCommandQueue, .notPageAligned, .missingSource, .compilation, .missingKernel, .pipeline, .execution: broken
    }
}

private func problem(_ error: ModelError) -> DendriteProblem {
    switch error {
    case .needsNewerSystem: mac
    case .missingValue(let key): file("it has no usable \(shown(key))")
    case .unsupportedValue(let key, let expected, let found, let tried):
        file("\(shown(key)) is \(found), and only "
            + (tried.isEmpty ? [expected] : tried).map(String.init).joined(separator: " or ") + " is supported")
    case .unsupportedSetting(let key, let found): file("\(shown(key)) is \(shown(found)), which is not supported")
    case .wrongShape(let tensor, let expected, let found): wrongShape(tensor, expected, found)
    case .unsupportedType(let tensor, let type): wrongType(tensor, type)
    case .unreadTensor(let name): file("it has tensor \(shown(name)), which this kind of model does not read")
    case .tensorsBeyondBlockCount(let index, let blockCount):
        file("it has tensors of layer \(index), but says it has \(blockCount) layers")
    case .tooLargeForMemory(let bytes, let limit):
        DendriteProblem(.memory, "The model needs about \(gigabytes(bytes)), and this Mac's GPU may hold \(gigabytes(limit)).")
    case .fileTooLarge(let bytes, let limit):
        DendriteProblem(.memory, "The model needs about \(gigabytes(bytes)) in one piece, and the GPU takes at most "
            + "\(gigabytes(limit)).")
    case .contextFull(let tokens, let capacity): context(tokens, capacity)
    case .unusableScores, .needsReset: broken
    case .badSettings(let why): misuse("The settings do not fit: \(why).")
    case .unusableFile(let why): file(why)
    case .emptyStep: misuse("A step needs at least one token.")
    case .tooManyTokens(let tokens, let maxRows): misuse("\(tokens) tokens do not fit one step of at most \(maxRows).")
    case .unknownToken(let token): misuse("There is no token \(token) in the vocabulary.")
    case .cannotKeep: misuse("The tokens to keep do not fit the last step.")
    case .nothingToKeep: misuse("There is no step to keep tokens of.")
    case .noGuessingLayer: misuse("Guessing was asked of a file without a guessing layer.")
    }
}

private func problem(_ error: TokenizerError) -> DendriteProblem {
    switch error {
    case .unsupportedPreTokenizer(let name):
        file("its tokenizer splits text in a way Dendrite does not know, \(shown(name))")
    // What is wrong is in our own words, with the names of the file's lists.
    case .badVocabulary(let what): file("its vocabulary cannot be used: \(what)")
    }
}

private func problem(_ error: PickError) -> DendriteProblem {
    switch error {
    // The one way a pick can fail that the caller's filter is the reason for.
    case .nothingLeft: misuse("The filter left no token.")
    case .badPenalty: misuse("The presence penalty must be a number of 0 or more.")
    }
}

private func problem(_ error: SamplerError) -> DendriteProblem {
    switch error {
    case .badSettings: misuse("The settings do not fit: \(error).")
    case .badScores: broken
    }
}

private func problem(_ error: MatMulError) -> DendriteProblem {
    switch error {
    case .needsNewerChip: mac
    case .unsupportedType(let type): file("a tensor is in the number format \(type), which it can't use there")
    case .notAMatrix(let name): file("tensor \(shown(name)) is not a matrix")
    case .badArguments: file("one of its tensors does not fit the others")
    case .unexpectedLayout: broken
    }
}

private func problem(_ error: DeltaNetError) -> DendriteProblem {
    switch error {
    case .badTensor(let name): file("tensor \(shown(name)) does not have the shape or type it needs")
    case .needsSIMDWidth32, .threadgroupTooSmall, .stateInvalid: broken
    }
}

private func problem(_ error: AttentionLayerError) -> DendriteProblem {
    switch error {
    case .wrongShape(let tensor, let expected, let found): wrongShape(tensor, expected, found)
    case .wrongType(let tensor, let type): wrongType(tensor, type)
    case .wrongRotaryBase: file("its layers turn positions differently from each other")
    case .cacheFull(let tokens, let capacity): context(tokens, capacity)
    case .misalignedOffset: broken
    }
}

private func problem(_ error: DeltaNetLayerError) -> DendriteProblem {
    switch error {
    case .wrongShape(let tensor, let expected, let found): wrongShape(tensor, expected, found)
    case .wrongType(let tensor, let type): wrongType(tensor, type)
    }
}
