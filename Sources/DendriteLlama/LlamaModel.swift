import DendriteGGUF
import DendriteMetal
@_exported import DendriteModel
import DendriteOps
import Foundation
import Metal

/// The whole of a plain model (Llama, Mistral and Devstral, Qwen2.5, Qwen3) over one GGUF file: tokens in, scores of
/// the next token out. One sequence, one step at a time, from one thread. A step is one command buffer. It never adds
/// a start token; whoever encodes the text does.
public final class LlamaModel {
    /// A round of 64 rows is the last token and 63 guesses, which copying can ask for.
    public static let defaultMaxGuesses = 63

    public let configuration: LlamaConfiguration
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
    var layers: [PlainLayer] = []
    /// The rows that go from layer to layer.
    private let rowsBetween: any MTLBuffer
    let sequence = StepSequence()
    /// For tests: the path of the layers' multiplies; nil is the fastest.
    var matmulPath: MatMulPath? {
        get { layers.first?.matmulPath }
        set { for layer in layers { layer.matmulPath = newValue } }
    }

    /// `keepResidentSeconds` is what the property of that name starts as; it also covers the time after the load.
    public convenience init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int = 512,
                            maxGuesses: Int = LlamaModel.defaultMaxGuesses,
                            keepResidentSeconds: TimeInterval = 180) throws {
        try self.init(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows, maxGuesses: maxGuesses,
                      stream: CommandStream(gpu: gpu), keepResidentSeconds: keepResidentSeconds)
    }

    /// With `withoutQueryScale`, the queries are not scaled by their position, whatever the file says: for a comparison
    /// that shows what the scale does, which has to fail without it.
    package convenience init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int = 512,
                             maxGuesses: Int = LlamaModel.defaultMaxGuesses,
                             keepResidentSeconds: TimeInterval = 180, withoutQueryScale: Bool) throws {
        try self.init(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows, maxGuesses: maxGuesses,
                      stream: CommandStream(gpu: gpu), keepResidentSeconds: keepResidentSeconds,
                      scalesQueries: !withoutQueryScale)
    }

    /// Tests give a stream of their own, a memory limit, and block sizes that keep attention off the accelerators.
    package init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int, maxGuesses: Int, stream: CommandStream,
         workingSetLimit: Int? = nil, keepResidentSeconds: TimeInterval = 180,
         tuning: AttentionTuning? = nil, scalesQueries: Bool = true) throws {
        guard #available(macOS 26, *), gpu.hasAccelerators else { throw ModelError.needsNewerSystem }
        try StepSequence.checkSizes(contextTokens: contextTokens, maxRows: maxRows, maxGuesses: maxGuesses)
        // Everything that can be wrong with the file is found here, before anything is allocated.
        let configuration = try LlamaConfiguration(file: file)
        self.configuration = configuration
        self.contextTokens = contextTokens
        self.maxRows = maxRows
        self.maxGuesses = maxGuesses
        self.stream = stream

        // All the buffers made from here on are what the model works with, and are kept resident together.
        gpu.startCollecting()
        defer { _ = gpu.stopCollecting() }  // For an error on the way; after the call below there is nothing left.
        memory = try ModelMemory(gpu: gpu, file: file, layers: 0..<configuration.layers)
        let workspace = try PlainWorkspace(gpu: gpu, configuration: configuration, maxTokens: contextTokens,
                                           maxRows: maxRows, tuning: tuning, scalesQueries: scalesQueries)
        matmul = workspace.base.matmul
        for index in 0..<configuration.layers {
            layers.append(try PlainLayer(workspace: workspace, file: file, index: index, mapped: memory.mapped))
        }
        embedding = try Embedding(gpu: gpu, file: file, width: configuration.width, maxRows: maxRows)
        let scoredRows = min(maxGuesses + 1, maxRows)
        // The table's weights are a buffer of their own: they need not lie next to the layers'.
        output = try OutputTable(
            gpu: gpu, file: file, workspace: workspace.base,
            shape: configuration.outputShape,
            rows: scoredRows)
        // The multiplies' pipelines and buffers, so that no step waits for them.
        try matmul.prepare(layers.flatMap(\.matrices), maxRows: maxRows)
        try matmul.prepare(layers.flatMap(\.largeInputMatrices), maxRows: maxRows, largeInputs: true)
        try matmul.prepare([output.weights], maxRows: scoredRows)
        rowsBetween = try gpu.buffer(bytes: SharedWorkspace.rowsBytes(maxRows: maxRows, columns: configuration.width))
        // The multiplies' own buffers are not made through `gpu`, so they are added by name.
        try memory.keepResident(gpu: gpu, stream: stream, allocations: gpu.stopCollecting() + matmul.ownBuffers,
                                workingSetLimit: workingSetLimit, keepResidentSeconds: keepResidentSeconds)
    }

    /// The widest matrix of the model, which sizes the multiplies' scratch.
    static func widestInputs(_ configuration: LlamaConfiguration) -> Int {
        configuration.layerTensors.filter(\.isMatrix).map { $0.shape[0] }.max() ?? 0
    }

    /// What `heldBytes` of a model made with these will be, worked out from the header: nothing is made.
    package static func gpuBytes(file: GGUFFile, configuration: LlamaConfiguration, contextTokens: Int, maxRows: Int,
                                 maxGuesses: Int) throws -> Int {
        try ModelMemory.layerRange(file: file, layers: 0..<configuration.layers).count
            + configuration.layers * PlainLayer.bytes(configuration: configuration, maxTokens: contextTokens)
            + PlainWorkspace.bytes(configuration: configuration, maxTokens: contextTokens, maxRows: maxRows)
            + Embedding.bytes(type: file.tensor("token_embd.weight").type, width: configuration.width, maxRows: maxRows)
            + OutputTable.bytes(file: file, shape: configuration.outputShape, rows: min(maxGuesses + 1, maxRows),
                                maxRows: maxRows)
            + SharedWorkspace.rowsBytes(maxRows: maxRows, columns: configuration.width)
            // `ffn_down`, the widest, is prepared for large inputs.
            + MatMul.scratchBytes(inputs: widestInputs(configuration), maxRows: maxRows, largeInputs: true)
    }

    /// The lengths of all the buffers on the residency set.
    package var heldBytes: Int { memory.heldBytes }
    var keepAlive: KeepAlive? { memory.keepAlive }

    /// How long after the load and after each step the model's memory is kept wired for the GPU, so that the next step
    /// need not wait for it: 180 seconds unless set, 0 for never. Memory pressure ends it sooner.
    public var keepResidentSeconds: TimeInterval {
        get { memory.keepAlive?.limit ?? 0 }
        set { memory.keepAlive?.limit = newValue }
    }

    /// Reads tokens, at most `maxRows`. `scores` says for which of them the output table runs. After an error from
    /// the GPU, or a row of scores with one that is not a number or an infinite best one, the model refuses further
    /// steps until `reset()`.
    public func step(_ tokens: [Int32], scores: ScoredRows) throws -> StepResult {
        let rows = tokens.count
        let scored = try sequence.scoredRows(tokens, scores, maxRows: maxRows, contextTokens: contextTokens,
                                             vocabulary: configuration.vocabulary)
        let x = rowsBetween, start = position
        return try sequence.run(rows: rows, scored: scored, output: output, vocabulary: configuration.vocabulary,
                                keepAlive: memory.keepAlive) {
            try stream.run(dispatchType: .concurrent) { e in
                try embedding.encode(e, tokens: tokens, output: x)
                e.orderAfterEarlierDispatches()
                for layer in layers { try layer.encode(e, input: x, output: x, rows: rows, position: start) }
                if scored > 0 { try output.encode(e, input: x, first: rows - scored, count: scored) }
            }
        }
    }

    /// Keeps the first `accepted` tokens of the last step and forgets the rest, of which there can be at most
    /// `maxGuesses`. A second call can only keep fewer.
    public func keep(_ accepted: Int) throws {
        // What a token leaves behind is its keys and values, which are forgotten by the count.
        let position = try sequence.keep(accepted, maxGuesses: maxGuesses)
        for layer in layers { layer.rewind(to: position) }
    }

    /// Back to an empty sequence, also after a failed step.
    public func reset() {
        for layer in layers { layer.rewind(to: 0) }
        sequence.reset()
    }
}

extension LlamaModel: LanguageModel {
    public var vocabulary: Int { configuration.vocabulary }
    /// With no guessing layer, copying is the only way to check several tokens in one step.
    public var copiesByDefault: Bool { true }
    /// These files have no guessing layer: what is guessed for them is copied by the writing loop.
    public var canGuess: Bool { false }
    public func draft(after token: Int32, count: Int) throws -> [Int32] { [] }
}
