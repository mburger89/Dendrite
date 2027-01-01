import DendriteGGUF
import DendriteInterface
import DendriteLlama
import DendriteMetal
import DendriteModel
import DendriteQwen
import Foundation

/// What Dendrite can do with a file and these options, and what it takes. `check` answers with it and `open` begins with
/// it, so both refuse the same files with the same words. Only the header is read, and nothing is made.
struct Support {
    enum Kind {
        /// `guessing` is what the model is to be made with: nil where the file has no guessing layer or guesses are off.
        case qwen(QwenConfiguration, guessing: GuessingHead?)
        case plain(LlamaConfiguration)
    }

    /// The most tokens of one step.
    private static let stepRows = 512

    let kind: Kind
    let maxRows, maxGuesses: Int
    /// The parts of the file that are one buffer each: the layers', and the guessing layer's where it is used.
    let buffers: [Range<Int>]
    /// Whether the file could be written with guesses, whatever the options say.
    let canGuess: Bool
    /// What the GPU will hold, and the checkpoints, which lie outside it.
    let gpuBytes, checkpointBytes: Int
    var memoryBytes: Int { Self.clamped(gpuBytes.addingReportingOverflow(checkpointBytes)) }

    /// `workingSetLimit` nil is what Metal recommends for this GPU.
    init(file: GGUFFile, options: DendriteOptions, gpu: GPU, workingSetLimit: Int? = nil) throws {
        guard gpu.hasAccelerators else { throw ModelError.needsNewerSystem }
        let contextTokens = options.contextTokens, maxRows = Self.stepRows
        self.maxRows = maxRows
        guard options.checkpointSlots >= 0 else { throw ModelError.badSettings("there cannot be fewer than 0 checkpoints") }
        if case .int(let parts) = file.metadata["split.count"], parts > 1 {
            throw ModelError.unusableFile("it is one part of a model that is split over several files")
        }
        guard case .string(let architecture) = file.metadata["general.architecture"] else {
            throw ModelError.missingValue("general.architecture")
        }

        let vocabulary: Int, trainedContext: Int?, fixedStateBytes: Int
        var buffers: [Range<Int>]
        if architecture == "qwen35" {
            let configuration = try QwenConfiguration(file: file)
            let guessing: GuessingHead? = configuration.hasGuessingLayer && options.guesses ? .quick : nil
            kind = .qwen(configuration, guessing: guessing)
            canGuess = configuration.hasGuessingLayer
            maxGuesses = guessing == nil ? 0 : QwenModel.defaultMaxGuesses
            (vocabulary, trainedContext) = (configuration.vocabulary, configuration.trainedContext)
            fixedStateBytes = QwenModel.fixedStateBytes(configuration: configuration, maxGuesses: maxGuesses,
                                                        guessing: guessing != nil)
            buffers = [try ModelMemory.layerRange(file: file, layers: 0..<configuration.layers)]
            if guessing != nil {
                let index = configuration.layers
                buffers.append(try ModelMemory.layerRange(file: file, layers: index..<index + 1))
            }
        } else {
            guard LlamaConfiguration.Architecture(rawValue: architecture) != nil else {
                throw ModelError.unsupportedSetting(key: "general.architecture", found: architecture)
            }
            let configuration = try LlamaConfiguration(file: file)
            kind = .plain(configuration)
            // What they guess is copied from earlier text, which every file can.
            canGuess = true
            maxGuesses = options.guesses ? LlamaModel.defaultMaxGuesses : 0
            (vocabulary, trainedContext) = (configuration.vocabulary, configuration.trainedContext)
            fixedStateBytes = 0
            buffers = [try ModelMemory.layerRange(file: file, layers: 0..<configuration.layers)]
        }
        try Tokenizer.checkKind(file, tokens: vocabulary)
        if let trainedContext, contextTokens > trainedContext {
            throw ModelError.contextFull(tokens: contextTokens, capacity: trainedContext)
        }
        // After the trained length, so that a context over it is called that, however large it is.
        try StepSequence.checkSizes(contextTokens: contextTokens, maxRows: maxRows, maxGuesses: 0)
        for buffer in buffers { try ModelMemory.checkLength(buffer, gpu: gpu) }
        self.buffers = buffers

        gpuBytes = switch kind {
        case .qwen(let configuration, let guessing):
            try QwenModel.gpuBytes(file: file, configuration: configuration, contextTokens: contextTokens,
                                   maxRows: maxRows, maxGuesses: maxGuesses, guessing: guessing)
        case .plain(let configuration):
            try LlamaModel.gpuBytes(file: file, configuration: configuration, contextTokens: contextTokens,
                                    maxRows: maxRows, maxGuesses: maxGuesses)
        }
        checkpointBytes = Self.clamped(options.checkpointSlots.multipliedReportingOverflow(by: fixedStateBytes))
        // More than the Mac has would end the process before `malloc` said no.
        guard checkpointBytes <= ProcessInfo.processInfo.physicalMemory else {
            throw DendriteProblem(.memory, "There is not enough memory for this many checkpoints.")
        }
        let limit = workingSetLimit ?? Int(gpu.device.recommendedMaxWorkingSetSize)
        guard gpuBytes <= limit else { throw ModelError.tooLargeForMemory(bytes: gpuBytes, limit: limit) }
    }

    /// No number of checkpoints that a caller asks for may end the process.
    static func clamped(_ result: (partialValue: Int, overflow: Bool)) -> Int {
        result.overflow ? .max : result.partialValue
    }
}
