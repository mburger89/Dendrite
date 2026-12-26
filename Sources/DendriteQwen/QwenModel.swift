import DendriteGGUF
import DendriteMetal
import DendriteOps
import Foundation
import Metal

/// For which tokens of a step the output table runs.
public enum ScoredRows: Sendable {
    case none, last, all
}

public struct StepResult {
    /// The best token after each scored row: none, one for the last token, or one for every token.
    public let topTokens: [Int32]
    public let time: GPUTime
    private let table: (any MTLBuffer)?
    private let vocabulary: Int
    /// The model's count of the steps it has run, and what it was for this one.
    private let steps: StepCount
    private let step: Int

    init(topTokens: [Int32], time: GPUTime, table: (any MTLBuffer)?, vocabulary: Int, steps: StepCount) {
        self.steps = steps
        step = steps.value
        self.topTokens = topTokens
        self.time = time
        self.table = table
        self.vocabulary = vocabulary
    }

    /// The score of every token after scored row `row`, counted as in `topTokens`. The pointer is into the model's
    /// own memory: **it is valid only until the model's next step**, and only while this result is kept. Asking after
    /// that step stops the program.
    public func scores(row: Int) -> UnsafeBufferPointer<Float> {
        precondition(steps.value == step,
                     "these are the scores of an older step, which a newer one has overwritten: read them before it")
        precondition(row >= 0 && row < topTokens.count, "\(topTokens.count) rows were scored")
        guard let table else { preconditionFailure("scored rows have a table") }
        let start = (table.contents() + row * vocabulary * 4).bindMemory(to: Float.self, capacity: vocabulary)
        return UnsafeBufferPointer(start: start, count: vocabulary)
    }
}

/// How many steps a model has run, shared with its results.
final class StepCount {
    var value = 0
}

/// The whole of Qwen3.8 over one GGUF file: tokens in, scores of the next token out. One sequence, one step at a
/// time, from one thread. A step is one command buffer.
public final class QwenModel {
    private enum Layer {
        case deltaNet(DeltaNetLayer)
        case attention(AttentionLayer)
    }

    public let configuration: QwenConfiguration
    public let contextTokens: Int
    public let maxRows: Int
    public let maxGuesses: Int
    /// How many tokens have been read.
    public private(set) var position = 0

    private let stream: CommandStream
    /// The part of the mapped file that holds the layers' tensors. All their matrices are read through it.
    private let mapped: any MTLBuffer
    private let file: GGUFFile
    /// The one that all layers and the output table multiply with.
    let matmul: MatMul
    private let embedding: Embedding
    private let output: OutputTable
    let guessing: GuessingLayer?
    /// The GPU's own time for the command buffers of the last draft.
    public private(set) var draftGPUSeconds = 0.0
    private var layers: [Layer] = []
    private var states: [DeltaNetState] = []
    /// The rows that go from layer to layer.
    private let rowsBetween: any MTLBuffer
    /// The last successful step: where it began, how many tokens it had, and how many of them stand.
    private var last: (start: Int, rows: Int, kept: Int)?
    private let steps = StepCount()
    /// A step failed after it may have changed what the model remembers. Until `reset()`, no more steps.
    private var failed = false
    /// For tests: a copy of the rows after layer `key` (-1: after the embedding) is left in the buffer.
    var taps: [Int: any MTLBuffer] = [:]
    /// A `Residency`, whose name a property cannot carry below macOS 15.
    private var residency: AnyObject?

    /// `keepResidentSeconds` is what the property of that name starts as; it also covers the time after the load.
    /// With `guessing`, the file's guessing layer is loaded as well and `draft` can be asked; without, nothing of it is.
    public convenience init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int = 512,
                            maxGuesses: Int = 7, keepResidentSeconds: TimeInterval = 180,
                            guessing: GuessingHead? = nil) throws {
        try self.init(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows, maxGuesses: maxGuesses,
                      stream: CommandStream(gpu: gpu), keepResidentSeconds: keepResidentSeconds, guessing: guessing)
    }

    /// Tests give a stream of their own, to make a command buffer fail, and their own word on memory pressure and
    /// residency.
    init(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int, maxGuesses: Int, stream: CommandStream,
         workingSetLimit: Int? = nil, keepResidentSeconds: TimeInterval = 180,
         underPressure: @escaping @Sendable () -> Bool = { KeepAlive.systemIsUnderPressure() },
         residencyRequests: ((AnyObject) -> any ResidencyRequests)? = nil, guessing: GuessingHead? = nil) throws {
        guard #available(macOS 26, *), gpu.hasAccelerators else { throw QwenError.needsNewerSystem }
        // The upper ends are far beyond any use; they keep the sizes of the buffers from overflowing.
        guard (1...1 << 22).contains(contextTokens), (1...1 << 16).contains(maxRows), (0...4096).contains(maxGuesses) else {
            throw QwenError.badSettings("a context holds 1 to 4194304 tokens, a step 1 to 65536, and 0 to 4096 are guesses")
        }
        let configuration = try QwenConfiguration(file: file)
        self.configuration = configuration
        self.contextTokens = contextTokens
        self.maxRows = maxRows
        self.maxGuesses = maxGuesses
        self.file = file
        self.stream = stream

        // All the buffers made from here on are what the model works with, and are kept resident together.
        gpu.startCollecting()
        defer { _ = gpu.stopCollecting() }  // For an error on the way; after the call below there is nothing left.
        let mapped = try Self.layerBuffer(gpu: gpu, file: file, layers: 0..<configuration.layers)
        self.mapped = mapped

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
        output = try OutputTable(gpu: gpu, file: file, workspace: workspace,
                                 configuration: configuration, rows: min(maxGuesses + 1, maxRows))
        if let guessing {
            let index = configuration.layers
            guard file.tensors["blk.\(index).nextn.eh_proj.weight"] != nil else { throw QwenError.noGuessingLayer }
            // A buffer of its own over the layer's part of the file, so that a model without it does not wire it.
            self.guessing = try GuessingLayer(
                gpu: gpu, file: file, workspace: attention, configuration: configuration,
                mapped: Self.layerBuffer(gpu: gpu, file: file, layers: index..<index + 1),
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
        rowsBetween = try gpu.buffer(bytes: maxRows * configuration.width * MemoryLayout<Float>.stride)

        // More than this and the system moves memory in and out while the model runs, or refuses it. Counted is all
        // that Metal holds for this process: the buffers over the file's tensors, the other buffers made above, and
        // whatever was there before.
        let limit = workingSetLimit ?? Int(gpu.device.recommendedMaxWorkingSetSize)
        let held = gpu.device.currentAllocatedSize
        guard held <= limit else { throw QwenError.tooLargeForMemory(bytes: held, limit: limit) }

        // Without this the system wires the memory anew for a command buffer that follows a pause.
        // The multiplies' own buffers are not made through `gpu`, so they are added by name.
        residency = try Residency(gpu: gpu, stream: stream, allocations: gpu.stopCollecting() + matmul.ownBuffers,
                                  keepResidentSeconds: keepResidentSeconds, underPressure: underPressure,
                                  requests: residencyRequests)
    }

    deinit {
        // The residency set holds buffers over the mapped file: renewal has to stop, and the set to leave the queue,
        // before the file can be unmapped. Left to themselves the properties go in the order they are declared, and the
        // file would go first.
        residency = nil
    }

    /// How long after the load and after each step the model's memory is kept wired for the GPU, so that the next step
    /// need not wait for it: 180 seconds unless set, 0 for never. Memory pressure ends it sooner.
    public var keepResidentSeconds: TimeInterval {
        get { keepAlive?.limit ?? 0 }
        set { keepAlive?.limit = newValue }
    }

    var keepAlive: KeepAlive? {
        guard #available(macOS 15, *) else { return nil }
        return (residency as? Residency)?.keepAlive
    }

    /// One buffer over the part of the file from the first to the last tensor of the layers that run. What is left out,
    /// Metal does not wire: the header, the embedding, and the layer behind the last one, which only guessing needs
    /// and gets a buffer of its own.
    private static func layerBuffer(gpu: GPU, file: GGUFFile, layers: Range<Int>) throws -> any MTLBuffer {
        var first = Int.max, end = 0
        for info in file.tensors.values where info.name.hasPrefix("blk.") {
            guard let layer = Int(info.name.dropFirst(4).prefix { $0 != "." }), layers.contains(layer) else { continue }
            let start = file.absoluteOffset(of: info)
            first = min(first, start)
            end = max(end, start + info.byteCount)
        }
        guard first < end else { throw QwenError.missingValue("tensor of any layer") }
        // Whole pages; what a last page has beyond the file reads as zero.
        let page = Int(getpagesize())
        first = first / page * page
        let length = (end - first + page - 1) / page * page
        guard length <= gpu.device.maxBufferLength else {
            throw QwenError.fileTooLarge(bytes: length, limit: gpu.device.maxBufferLength)
        }
        return try gpu.buffer(noCopy: UnsafeRawBufferPointer(start: file.mappingBase + first, count: length))
    }

    /// How much of the file Metal holds.
    var fileBytesForGPU: Int { mapped.length + output.weights.buffer.length }

    /// Reads tokens, at most `maxRows`. `scores` says for which of them the output table runs. After an error from
    /// the GPU, or a row of scores with one that is not a number or an infinite best one, the model refuses further
    /// steps until `reset()`.
    public func step(_ tokens: [Int32], scores: ScoredRows) throws -> StepResult {
        guard !failed else { throw QwenError.needsReset }
        let rows = tokens.count
        guard rows > 0 else { throw QwenError.emptyStep }
        guard rows <= maxRows else { throw QwenError.tooManyTokens(tokens: rows, maxRows: maxRows) }
        guard position + rows <= contextTokens else {
            throw QwenError.contextFull(tokens: position + rows, capacity: contextTokens)
        }
        if let bad = tokens.first(where: { $0 < 0 || Int($0) >= configuration.vocabulary }) {
            throw QwenError.unknownToken(bad)
        }
        let scored = switch scores {
        case .none: 0
        case .last: 1
        case .all: rows
        }
        try output.reserve(rows: scored)
        // No renewal of residency while the step's commands keep the memory themselves.
        let keepAlive = keepAlive
        keepAlive?.stepBegan()
        defer { keepAlive?.stepEnded() }
        let x = rowsBetween, start = position
        steps.value += 1
        // The layers set their own barriers and end with one.
        // Set until the step has gone through: a command buffer that fails leaves the states and caches half written.
        failed = true
        guessing?.beginStep()
        let time = try stream.run(advancing: states, dispatchType: .concurrent) { e in
            embedding.encode(e, tokens: tokens, output: x)
            e.orderAfterEarlierDispatches()
            tap(e, -1, rows: rows)
            if let guessing {
                guessing.encodeEmbeddingHalf(e, embedded: x, rows: rows)
                e.orderAfterEarlierDispatches()
            }
            for (index, layer) in layers.enumerated() {
                switch layer {
                case .deltaNet(let layer): try layer.encode(e, input: x, output: x, rows: rows)
                case .attention(let layer): try layer.encode(e, input: x, output: x, rows: rows, position: start)
                }
                tap(e, index, rows: rows)
            }
            if let guessing {
                // Every row is normed, as the guessing layer takes all of them, and the table scores from there.
                let row = configuration.width * MemoryLayout<Float>.stride
                output.encodeNorm(e, input: x, inputOffset: 0, output: guessing.states, outputOffset: row, rows: rows)
                if scored > 0 {
                    try output.score(e, normed: guessing.states, offset: (1 + rows - scored) * row, count: scored,
                                     into: output.scores)
                }
                try guessing.encodeFollow(e, x: x, rows: rows, position: start)
            } else if scored > 0 {
                try output.encode(e, input: x, first: rows - scored, count: scored)
            }
        }
        let top = output.topTokens(count: scored)
        // The GPU names no token (-1) for a row with a NaN. An infinite score beats all others, so it is the pick's.
        // The same went into the states, so they are no better than the scores.
        let values = output.scores.contents().bindMemory(to: Float.self, capacity: scored * configuration.vocabulary)
        if top.enumerated().contains(where: { row, pick in
            pick < 0 || !values[row * configuration.vocabulary + Int(pick)].isFinite
        }) {
            throw QwenError.unusableScores
        }
        failed = false
        position = start + rows
        last = (start, rows, rows)
        guessing?.stepped(rows: rows)
        return StepResult(topTokens: top, time: time, table: scored > 0 ? output.scores : nil,
                          vocabulary: configuration.vocabulary, steps: steps)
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
        guard !failed else { throw QwenError.needsReset }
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
            // A command buffer each: the next one's embedding row is copied by the CPU, which has to know the guess.
            let time = try stream.run(dispatchType: .concurrent) { e in
                embedding.encode(e, tokens: [next], output: rowsBetween)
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
        guard let last, !failed else { throw QwenError.nothingToKeep }
        let allowed = min(max(0, last.rows - maxGuesses), last.kept)...last.kept
        guard allowed.contains(accepted) else { throw QwenError.cannotKeep(accepted: accepted, allowed: allowed) }
        for layer in layers {
            switch layer {
            case .deltaNet(let layer): layer.keep(accepted)
            case .attention(let layer): layer.rewind(to: last.start + accepted)
            }
        }
        position = last.start + accepted
        guessing?.keep(accepted, position: position)
        self.last?.kept = accepted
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
        position = 0
        last = nil
        failed = false
    }
}
