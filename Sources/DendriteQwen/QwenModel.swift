import DendriteGGUF
import DendriteMetal
import DendriteModel
import DendriteOps
import Foundation
import Metal

/// The whole of Qwen3.8 over one GGUF file: tokens in, scores of the next token out. One sequence, one step at a
/// time, from one thread. A step is one command buffer.
public final class QwenModel {
    enum Layer {
        case deltaNet(DeltaNetLayer)
        case attention(AttentionLayer)
    }

    public static let defaultMaxGuesses = 7

    public let configuration: QwenConfiguration
    public let contextTokens: Int
    public let maxRows: Int
    public let maxGuesses: Int
    /// How many tokens have been read.
    public var position: Int { sequence.position }

    private let stream: CommandStream
    private let memory: ModelMemory
    /// The one that all layers and the output table multiply with.
    let matmul: MatMul
    private let embedding: Embedding
    private let output: OutputTable
    let guessing: GuessingLayer?
    /// The GPU's own time for the command buffers of the last draft.
    public private(set) var draftGPUSeconds = 0.0
    var layers: [Layer] = []
    var states: [DeltaNetState] = []
    /// The rows that go from layer to layer.
    private let rowsBetween: any MTLBuffer
    let sequence = StepSequence()
    /// For tests: a copy of the rows after layer `key` (-1: after the embedding) is left in the buffer.
    var taps: [Int: any MTLBuffer] = [:]

    /// `keepResidentSeconds` is what the property of that name starts as; it also covers the time after the load.
    /// With `guessing`, the file's guessing layer is loaded as well and `draft` can be asked; without, nothing of it is.
    public convenience init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int = 512,
                            maxGuesses: Int = QwenModel.defaultMaxGuesses, keepResidentSeconds: TimeInterval = 180,
                            guessing: GuessingHead? = nil) throws {
        try self.init(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows, maxGuesses: maxGuesses,
                      stream: CommandStream(gpu: gpu), keepResidentSeconds: keepResidentSeconds, guessing: guessing)
    }

    /// Tests give a stream of their own, to make a command buffer fail, and their own word on memory pressure and
    /// residency.
    package init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int, maxGuesses: Int, stream: CommandStream,
         workingSetLimit: Int? = nil, keepResidentSeconds: TimeInterval = 180,
         underPressure: @escaping @Sendable () -> Bool = { KeepAlive.systemIsUnderPressure() },
         residencyRequests: ((AnyObject) -> any ResidencyRequests)? = nil, guessing: GuessingHead? = nil) throws {
        guard #available(macOS 26, *), gpu.hasAccelerators else { throw QwenError.needsNewerSystem }
        try StepSequence.checkSizes(contextTokens: contextTokens, maxRows: maxRows, maxGuesses: maxGuesses)
        let configuration = try QwenConfiguration(file: file)
        self.configuration = configuration
        self.contextTokens = contextTokens
        self.maxRows = maxRows
        self.maxGuesses = maxGuesses
        self.stream = stream

        // All the buffers made from here on are what the model works with, and are kept resident together.
        gpu.startCollecting()
        defer { _ = gpu.stopCollecting() }  // For an error on the way; after the call below there is nothing left.
        memory = try ModelMemory(gpu: gpu, file: file, layers: 0..<configuration.layers)
        let mapped = memory.mapped

        let workspace = try LayerWorkspace(gpu: gpu, heads: configuration.heads, width: configuration.width,
                                           feedForwardWidth: configuration.feedForwardWidth, maxRows: maxRows)
        matmul = workspace.matmul
        let deltaNet = try DeltaNetWorkspace(shared: workspace)
        let attention = try AttentionWorkspace(shared: workspace, maxTokens: contextTokens,
                                               rotaryBase: configuration.rotaryBase)
        for index in 0..<configuration.layers {
            if configuration.isAttention(layer: index) {
                layers.append(.attention(try AttentionLayer(workspace: attention, file: file, index: index,
                                                            mapped: mapped)))
            } else {
                let layer = try DeltaNetLayer(workspace: deltaNet, file: file, index: index, maxGuesses: maxGuesses,
                                              mapped: mapped)
                layers.append(.deltaNet(layer))
                states.append(layer.state)
            }
        }
        embedding = try Embedding(gpu: gpu, file: file, width: configuration.width, maxRows: maxRows)
        // The table's weights are a buffer of their own: they need not lie next to the layers'.
        output = try OutputTable(gpu: gpu, file: file, workspace: workspace.base,
                                 shape: configuration.outputShape, rows: min(maxGuesses + 1, maxRows))
        if let guessing {
            let index = configuration.layers
            guard configuration.hasGuessingLayer else { throw QwenError.noGuessingLayer }
            // A buffer of its own over the layer's part of the file, so that a model without it does not wire it.
            self.guessing = try GuessingLayer(
                gpu: gpu, file: file, workspace: attention, configuration: configuration,
                mapped: ModelMemory.layerBuffer(gpu: gpu, file: file, layers: index..<index + 1),
                // A table the quick head cannot reduce is scored whole.
                quickOver: guessing == .quick && QuickHead.takes(output.weights) ? output.weights : nil)
        } else {
            self.guessing = nil
        }
        // The multiplies' pipelines and buffers, so that no step waits for them. The output table scores one check of
        // guesses at most, except in a comparison, which may make more then.
        try matmul.prepare(layers.flatMap { layer in
            switch layer {
            case .deltaNet(let layer): layer.matrices
            case .attention(let layer): layer.matrices
            }
        } + (self.guessing?.matrices ?? []), maxRows: maxRows)
        try matmul.prepare([output.weights], maxRows: min(maxGuesses + 1, maxRows))
        rowsBetween = try gpu.buffer(bytes: SharedWorkspace.rowsBytes(maxRows: maxRows, columns: configuration.width))

        // The multiplies' own buffers are not made through `gpu`, so they are added by name.
        try memory.keepResident(gpu: gpu, stream: stream, allocations: gpu.stopCollecting() + matmul.ownBuffers,
                                workingSetLimit: workingSetLimit, keepResidentSeconds: keepResidentSeconds,
                                underPressure: underPressure, requests: residencyRequests)
    }

    /// What a copy of a model's running state takes, the keys and values of its attention layers aside: the position
    /// and the count of carried rows, each delta-net layer's state, and with guessing the guessing layer's last row.
    package static func fixedStateBytes(configuration: QwenConfiguration, maxGuesses: Int, guessing: Bool) -> Int {
        let deltaNets = (0..<configuration.layers).count { !configuration.isAttention(layer: $0) }
        let layer = DeltaNetState.fixedBytes(shape: DeltaNetShape(configuration.heads),
                                             maxRollback: DeltaNetLayer.maxRollback(maxGuesses: maxGuesses))
        return 2 * MemoryLayout<Int64>.stride + deltaNets * layer
            + (guessing ? configuration.width * MemoryLayout<Float>.stride : 0)
    }

    /// The widest matrix of the model, which sizes the multiplies' scratch.
    static func widestInputs(_ configuration: QwenConfiguration) -> Int {
        let layers = configuration.layers + (configuration.hasGuessingLayer ? 1 : 0)
        return (0..<layers).flatMap { configuration.layerTensors($0) }.filter(\.isMatrix).map { $0.shape[0] }.max() ?? 0
    }

    /// What `heldBytes` of a model made with these will be, worked out from the header: nothing is made. `guessing` as
    /// the initialiser takes it.
    package static func gpuBytes(file: GGUFFile, configuration: QwenConfiguration, contextTokens: Int, maxRows: Int,
                                 maxGuesses: Int, guessing: GuessingHead?) throws -> Int {
        let heads = configuration.heads, width = configuration.width
        let layers = (0..<configuration.layers).reduce(0) { sum, index in
            sum + (configuration.isAttention(layer: index)
                ? AttentionLayer.bytes(shape: heads.attention, width: width, maxTokens: contextTokens)
                : DeltaNetLayer.bytes(heads: heads, width: width, maxGuesses: maxGuesses))
        }
        let table = try file.tensor(configuration.outputTensor)
        var bytes = try ModelMemory.layerRange(file: file, layers: 0..<configuration.layers).count
            + layers
            + LayerWorkspace.bytes(heads: heads, width: width, feedForwardWidth: configuration.feedForwardWidth,
                                   maxRows: maxRows)
            + DeltaNet.bytes(heads: heads, maxRows: maxRows)
            + AttentionWorkspace.bytes(heads: heads, maxTokens: contextTokens, maxRows: maxRows)
            + Embedding.bytes(type: file.tensor("token_embd.weight").type, width: width, maxRows: maxRows)
            + OutputTable.bytes(file: file, shape: configuration.outputShape,
                                rows: min(maxGuesses + 1, maxRows), maxRows: maxRows)
            + SharedWorkspace.rowsBytes(maxRows: maxRows, columns: width)
            + MatMul.scratchBytes(inputs: widestInputs(configuration), maxRows: maxRows)
        if let guessing {
            guard configuration.hasGuessingLayer else { throw QwenError.noGuessingLayer }
            let index = configuration.layers
            bytes += try ModelMemory.layerRange(file: file, layers: index..<index + 1).count
                + GuessingLayer.bytes(configuration: configuration, maxTokens: contextTokens, maxRows: maxRows,
                                      quick: guessing == .quick && QuickHead.takes(type: table.type, inputs: width))
        }
        return bytes
    }

    /// The lengths of all the buffers on the residency set.
    package var heldBytes: Int { memory.heldBytes }

    /// How long after the load and after each step the model's memory is kept wired for the GPU, so that the next step
    /// need not wait for it: 180 seconds unless set, 0 for never. Memory pressure ends it sooner.
    public var keepResidentSeconds: TimeInterval {
        get { keepAlive?.limit ?? 0 }
        set { keepAlive?.limit = newValue }
    }

    var keepAlive: KeepAlive? { memory.keepAlive }

    /// How much of the file Metal holds.
    var fileBytesForGPU: Int { memory.mapped.length + output.weights.buffer.length }

    /// Reads tokens, at most `maxRows`. `scores` says for which of them the output table runs. After an error from
    /// the GPU, or a row of scores with one that is not a number or an infinite best one, the model refuses further
    /// steps until `reset()`.
    public func step(_ tokens: [Int32], scores: ScoredRows) throws -> StepResult {
        let rows = tokens.count
        let scored = try sequence.scoredRows(tokens, scores, maxRows: maxRows, contextTokens: contextTokens,
                                             vocabulary: configuration.vocabulary)
        let x = rowsBetween, start = position
        let result = try sequence.run(rows: rows, scored: scored, output: output,
                                      vocabulary: configuration.vocabulary, keepAlive: keepAlive) {
            // The layers set their own barriers and end with one.
            guessing?.beginStep()
            return try stream.run(advancing: states, dispatchType: .concurrent) { e in
                try embedding.encode(e, tokens: tokens, output: x)
                e.orderAfterEarlierDispatches()
                tap(e, -1, rows: rows)
                if let guessing {
                    guessing.encodeEmbeddingHalf(e, embedded: x, rows: rows)
                    e.orderAfterEarlierDispatches()
                }
                for (index, layer) in layers.enumerated() {
                    switch layer {
                    case .deltaNet(let layer): try layer.encode(e, input: x, output: x, rows: rows)
                    case .attention(let layer):
                        try layer.encode(e, input: x, output: x, rows: rows, position: start)
                    }
                    tap(e, index, rows: rows)
                }
                if let guessing {
                    // Every row is normed, as the guessing layer takes all of them, and the table scores from there.
                    let row = configuration.width * MemoryLayout<Float>.stride
                    output.encodeNorm(e, input: x, inputOffset: 0, output: guessing.states, outputOffset: row,
                                      rows: rows)
                    if scored > 0 {
                        try output.score(e, normed: guessing.states, offset: (1 + rows - scored) * row,
                                         count: scored, into: output.scores)
                    }
                    try guessing.encodeFollow(e, x: x, rows: rows, position: start)
                } else if scored > 0 {
                    try output.encode(e, input: x, first: rows - scored, count: scored)
                }
            }
        }
        guessing?.stepped(rows: rows)
        return result
    }

    /// Whether the model was made with guessing.
    public var canGuess: Bool { guessing != nil }

    /// What a guess is scored with, or nil without guessing: `.full` also where `.quick` was asked for and the output
    /// table cannot be reduced.
    public var guessingHead: GuessingHead? { guessing.map { $0.quick == nil ? .full : .quick } }

    /// Up to `count` guesses for what follows `token`, the last picked token, which the model has not read yet: each is
    /// the guessing layer's best for the one before it. Changes nothing a later step or draft can see. Fewer come back
    /// at the end of the context or for unusable scores, and none from a model without guessing.
    public func draft(after token: Int32, count: Int) throws -> [Int32] {
        guard !sequence.failed else { throw QwenError.needsReset }
        guard token >= 0 && Int(token) < configuration.vocabulary else { throw QwenError.unknownToken(token) }
        draftGPUSeconds = 0
        // The guesses have to fit behind `token`, which takes a place itself.
        let count = min(count, contextTokens - position - 1)
        guard let guessing, count > 0 else { return [] }
        let keepAlive = keepAlive
        keepAlive?.stepBegan()
        defer { keepAlive?.stepEnded() }
        // What the guesses store lies behind the tokens read, and is forgotten by the count, also after an error.
        defer { guessing.layer.rewind(to: position) }
        var guesses: [Int32] = [], next = token
        for index in 0..<count {
            // A command buffer each: the next one's embedding row is read by the CPU, which has to know the guess.
            let time = try stream.run(dispatchType: .concurrent) { e in
                try embedding.encode(e, tokens: [next], output: rowsBetween)
                e.orderAfterEarlierDispatches()
                try guessing.encodeGuess(e, x: rowsBetween, position: position + index, first: index == 0,
                                         table: output)
            }
            draftGPUSeconds += time.gpuSeconds
            guard let guess = guessing.guess(table: output) else { break }
            next = guess
            guesses.append(next)
        }
        return guesses
    }

    private func tap(_ e: any MTLComputeCommandEncoder, _ key: Int, rows: Int) {
        guard let buffer = taps[key] else { return }
        embedding.encodeCopy(e, rowsBetween, to: buffer, count: rows * configuration.width)
        e.orderAfterEarlierDispatches()
    }

    /// Keeps the first `accepted` tokens of the last step and forgets the rest, of which there can be at most
    /// `maxGuesses`. A second call can only keep fewer.
    public func keep(_ accepted: Int) throws {
        let position = try sequence.keep(accepted, maxGuesses: maxGuesses)
        for layer in layers {
            switch layer {
            case .deltaNet(let layer): layer.keep(accepted)
            case .attention(let layer): layer.rewind(to: position)
            }
        }
        guessing?.keep(accepted, position: position)
    }

    /// Back to an empty sequence, also after a failed step.
    public func reset() {
        for layer in layers {
            switch layer {
            case .deltaNet(let layer): layer.state.reset()
            case .attention(let layer): layer.rewind(to: 0)
            }
        }
        guessing?.reset()
        sequence.reset()
    }
}

extension QwenModel: LanguageModel {
    public var vocabulary: Int { configuration.vocabulary }
    /// Replies stay as they were before there was copying.
    public var copiesByDefault: Bool { false }
}
