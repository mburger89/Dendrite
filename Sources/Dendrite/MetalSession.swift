import DendriteInterface
import DendriteMetal
import DendriteModel
import Foundation

/// One open model with one sequence of tokens: the calls of `DendriteSession`, of which those that keep a chat outside
/// the session are in SavedState.swift.
///
/// Not thread-safe: the interface has one thread at a time, on which every closure is called. A closure may call the
/// session it was called from: such a call changes nothing, and `close` is done when the running call returns.
public final class MetalSession {
    /// Lives on after `close`.
    public let vocabulary: any DendriteVocabulary
    /// Nil once closed. The only lasting reference to the model: without it, buffers and file are gone.
    private(set) var opened: OpenedModel?
    private let endOfText: Set<Int32>
    /// For a model that can guess, so that what is learnt about its guesses lasts from one reply to the next.
    private(set) var planner: GuessPlanner?
    private let slots: Int
    /// The checkpoints of a model with running state; none for one that rewinds freely.
    private(set) var checkpoints: [Checkpoint]

    /// Read, written, and the last written one though the model has not read it.
    public private(set) var tokens: [Int32] = []
    /// A problem of the GPU, after which the model's memory cannot be trusted: every later call throws it.
    private(set) var gpuProblem: DendriteProblem?
    /// A call is running, so that whatever comes now comes from inside one of its closures.
    private(set) var isRunning = false
    private var isClosing = false

    /// Until `close`, what the session holds now, also after a problem of the GPU.
    public var contextTokens: Int { opened?.contextTokens ?? 0 }
    public var memoryBytes: Int64 { opened.map { Int64($0.memoryBytes) } ?? 0 }
    public var rewindsFreely: Bool { opened?.model.rewindsFreely ?? false }
    /// A step holds guesses for a moment, which are not tokens of the sequence.
    public var readCount: Int { opened.map { min($0.model.position, tokens.count) } ?? 0 }

    /// `gpu` and `stream` are for tests that put their own in.
    package init(_ url: URL, _ options: DendriteOptions, gpu: GPU? = nil,
                 stream: ((GPU) throws -> CommandStream)? = nil,
                 onProgress: (Double) -> Bool) throws(DendriteProblem) {
        var made: OpenedModel? = try OpenedModel(url, options, gpu: gpu, stream: stream, onProgress: onProgress)
        guard let opened = made, let checkpoints = Checkpoint.places(options.checkpointSlots, for: opened) else {
            // After a throw nothing of the model is held.
            autoreleasepool { made = nil }
            throw DendriteProblem(.memory, "There is not enough memory for this many checkpoints.")
        }
        self.opened = opened
        self.checkpoints = checkpoints
        slots = options.checkpointSlots
        vocabulary = opened.vocabulary
        endOfText = opened.tokenizer.endOfText
        planner = opened.model.canGuess ? GuessPlanner() : nil
    }

    deinit {
        shutDown()
    }

    // MARK: The sequence

    /// Forgets the tokens from `count` on, and more where the model cannot go back to there. Returns how many are left.
    @discardableResult public func rewind(to count: Int) -> Int {
        // After a problem of the GPU there are no tokens, and the model is left alone.
        guard !isRunning, gpuProblem == nil, let model = opened?.model else { return tokens.count }
        var left = min(max(0, count), tokens.count)
        // Without a way back, the model reaches only where it is and where its state was kept.
        if !model.rewindsFreely, left != tokens.count, left != model.position {
            left = checkpoints.compactMap(\.position).filter { $0 <= left }.max() ?? 0
        }
        if left < model.position { goBack(model, to: left) }
        tokens.removeSubrange(left...)
        for checkpoint in checkpoints where checkpoint.position ?? 0 > left { checkpoint.position = nil }
        return left
    }

    /// `position` is before the model's: any for a model that rewinds freely, else 0 or a checkpoint.
    private func goBack(_ model: any StatefulModel, to position: Int) {
        if model.rewindsFreely {
            model.rewind(to: position)
        } else if let checkpoint = checkpoints.first(where: { $0.position == position }) {
            model.takeFixed(UnsafeRawBufferPointer(checkpoint.bytes), position: position)
        } else {
            model.reset()
        }
    }

    /// Keeps the point `readCount`. Does nothing for a model that rewinds freely.
    public func setCheckpoint(_ slot: Int) throws(DendriteProblem) {
        let model = try ready(slot: slot).model
        guard !model.rewindsFreely else { return }
        // The unread token is not part of the model's state, and so not of the checkpoint.
        model.copyFixed(to: checkpoints[slot].bytes)
        checkpoints[slot].position = model.position
    }

    // MARK: Reading and writing

    /// Reads `new` after `tokens`; false where `onStep` stopped it.
    public func read(_ new: [Int32], onStep: (Int) -> Bool) throws(DendriteProblem) -> Bool {
        _ = try ready(for: new)
        return try running { () throws(DendriteProblem) in try reading(new, onStep: onStep) }
    }

    /// Reads `new` after `tokens`, then writes.
    public func write(after new: [Int32], _ settings: WriteSettings, filter: (any DendriteTokenFilter)?,
                      onStep: (Int) -> Bool, onToken: (Int32) -> Bool) throws(DendriteProblem) -> WriteResult {
        _ = try ready(for: new)
        return try running { () throws(DendriteProblem) in
            try writing(after: new, settings, filter: filter, onStep: onStep, onToken: onToken)
        }
    }

    // The model is held only inside these two, so that a `close` from a closure finds no other reference once they are
    // back.

    private func reading(_ new: [Int32], onStep: (Int) -> Bool) throws(DendriteProblem) -> Bool {
        let opened = try held()
        let sequence = tokens + new
        guard opened.model.position < sequence.count else { return true }
        var picker = SessionPicker(taking: NoPicks(), before: {}, written: { _ in })
        return try run(opened.model, sequence, picker: &picker, limit: 0, onStep: onStep) { _ in true }.end != .stopped
    }

    private func writing(after new: [Int32], _ settings: WriteSettings, filter: (any DendriteTokenFilter)?,
                         onStep: (Int) -> Bool,
                         onToken: (Int32) -> Bool) throws(DendriteProblem) -> WriteResult {
        let opened = try held()
        let sequence = tokens + new
        guard opened.model.position < sequence.count else {
            throw DendriteProblem(.misuse, "There is nothing to read, so nothing to write after.")
        }
        var picker = SessionPicker(
            taking: try picker(settings, filter: filter, sequence: sequence),
            // The model has read all of the text when the first token is picked, and the filter may look at it.
            before: { self.take(sequence, upTo: sequence.count) },
            written: { self.tokens.append($0) })
        // What still fits. The last written token takes a place, read or not.
        let limit = min(settings.limit, opened.contextTokens - sequence.count)
        let result = try run(opened.model, sequence, picker: &picker, limit: limit, onStep: onStep, onToken: onToken)
        let end: WriteResult.End = switch result.end {
        case _ where isClosing: .stopped
        case .endOfText: .ended
        case .limit: limit < settings.limit ? .contextFull : .limit
        case .stopped: .stopped
        case .contextFull: .contextFull
        }
        return WriteResult(end: end, readTokens: result.readTokens, readSeconds: result.readSeconds,
                           writtenTokens: result.written, writeSeconds: result.writeSeconds,
                           guessed: result.guessed, kept: result.kept)
    }

    /// Frees everything before it returns; from inside a closure, when the running call returns.
    public func close() {
        if isRunning {
            isClosing = true
        } else {
            shutDown()
        }
    }

    // MARK: What the calls share

    /// The sequence becomes `tokens`, whose state the model has taken: no checkpoint of the old one is left, nor what
    /// was learnt about its guesses.
    func replaceSequence(_ tokens: [Int32]) {
        for checkpoint in checkpoints { checkpoint.position = nil }
        planner = opened?.model.canGuess == true ? GuessPlanner() : nil
        self.tokens = tokens
    }

    /// The model, unless it is closed.
    private func held() throws(DendriteProblem) -> OpenedModel {
        guard let opened else { throw DendriteProblem(.misuse, "The model is closed.") }
        return opened
    }

    /// The checks that change nothing, and the model for a call that may go on.
    func ready(for new: [Int32] = [], slot: Int? = nil) throws(DendriteProblem) -> OpenedModel {
        let opened = try held()
        guard !isRunning else {
            throw DendriteProblem(.misuse, "The model is busy: it cannot be called from inside its own call.")
        }
        if let gpuProblem { throw gpuProblem }
        if let slot, !(0..<slots).contains(slot) {
            throw DendriteProblem(.misuse, "There is no checkpoint of that number.")
        }
        if let bad = new.first(where: { $0 < 0 || $0 >= opened.model.vocabulary }) {
            throw problem(ModelError.unknownToken(bad))
        }
        guard new.count <= opened.contextTokens - tokens.count else {
            throw problem(ModelError.contextFull(tokens: tokens.count + new.count, capacity: opened.contextTokens))
        }
        return opened
    }

    /// Settings that cannot be used are found here, before anything is read.
    private func picker(_ settings: WriteSettings, filter: (any DendriteTokenFilter)?,
                        sequence: [Int32]) throws(DendriteProblem) -> ChatPicker {
        do {
            let sampling = SamplerSettings(temperature: settings.temperature, topK: settings.topK, topP: settings.topP,
                                           minP: settings.minP, seed: settings.seed)
            return try ChatPicker(settings: sampling, presencePenalty: settings.presencePenalty,
                                  penaltyWindow: settings.penaltyWindow, ignoresEnd: settings.ignoresEnd,
                                  endOfText: endOfText, filter: filter.map(Filtering.init), sequence: sequence)
        } catch {
            throw problem(error)
        }
    }

    /// Marks a call with closures as running, and does a `close` that one of them asked for when it returns. What Metal
    /// autoreleases during the steps goes with the call: a later `close` has to find nothing left of it.
    private func running<T>(_ body: () throws(DendriteProblem) -> T) throws(DendriteProblem) -> T {
        isRunning = true
        defer {
            isRunning = false
            if isClosing { shutDown() }
        }
        let result: Result<T, DendriteProblem> = autoreleasepool {
            do throws(DendriteProblem) {
                return .success(try body())
            } catch {
                return .failure(error)
            }
        }
        return try result.get()
    }

    /// The one way into the model's steps: reads what of `sequence` is unread and writes at most `limit` tokens. After
    /// an error the sequence and the checkpoints are empty and the model is reset.
    private func run(_ model: any StatefulModel, _ sequence: [Int32], picker: inout SessionPicker, limit: Int,
                     onStep: (Int) -> Bool,
                     onToken: (Int32) -> Bool) throws(DendriteProblem) -> LoopResult {
        /// The tokens of `sequence` that were in `tokens` before, of which `onStep` counts none.
        let unread = tokens.count - model.position
        /// Time spent in `onToken`, which is no part of a round's cost.
        var listened = Duration.zero
        do {
            let result = try writeTokens(
                model, sequence: sequence, picker: &picker, endOfText: endOfText, limit: limit, planner: planner,
                // A plain model's copies, made anew each time; none with guesses off, which leaves it no guesses.
                // None either for a call that only reads.
                copies: model.copiesByDefault && model.maxGuesses > 0 && limit > 0 ? Copying.planned.source() : nil,
                scoresEveryStep: true,
                onStep: { done in
                    take(sequence, upTo: model.position)
                    return onStep(max(0, done - unread)) && !isClosing
                },
                onToken: { token in
                    let before = SuspendingClock.now
                    let goesOn = onToken(token)
                    listened += SuspendingClock.now - before
                    return goesOn && !isClosing
                },
                listened: { listened })
            // What was read without a token written after it.
            take(sequence, upTo: min(model.position, sequence.count))
            return result
        } catch {
            let found = problem(error)
            tokens = []
            for checkpoint in checkpoints { checkpoint.position = nil }
            model.reset()
            if found.kind == .gpu { gpuProblem = found }
            throw found
        }
    }

    /// Adds to `tokens` what of `sequence` it lacks before `count`.
    private func take(_ sequence: [Int32], upTo count: Int) {
        if count > tokens.count { tokens += sequence[tokens.count..<count] }
    }

    private func shutDown() {
        // Metal frees some of the model only when the pool around the last reference is drained.
        autoreleasepool { opened = nil }
        checkpoints = []
        tokens = []
    }
}

/// A place for the state of a model that cannot rewind: ordinary memory, which only the CPU touches.
final class Checkpoint {
    let bytes: UnsafeMutableRawBufferPointer
    /// How many tokens had been read, or nil while nothing is kept here.
    fileprivate(set) var position: Int?

    private init?(count: Int) {
        guard let start = malloc(count) else { return nil }
        bytes = UnsafeMutableRawBufferPointer(start: start, count: count)
    }

    deinit {
        free(bytes.baseAddress)
    }

    /// `slots` places for the model, none where it rewinds freely, or nil where the memory cannot be had.
    static func places(_ slots: Int, for opened: OpenedModel) -> [Checkpoint]? {
        guard !opened.model.rewindsFreely else { return [] }
        var places: [Checkpoint] = []
        for _ in 0..<slots {
            guard let place = Checkpoint(count: opened.model.fixedBytes) else { return nil }
            places.append(place)
        }
        return places
    }
}

/// The caller's filter as the picker takes it.
private final class Filtering: RowFilter {
    private let filter: any DendriteTokenFilter

    init(_ filter: any DendriteTokenFilter) {
        self.filter = filter
    }

    var isActive: Bool { filter.isActive }
    func allows(_ token: Int32) -> Bool { filter.allows(token) }
    func mask(_ scores: UnsafeMutableBufferPointer<Float>) { filter.mask(scores) }
    func accept(_ token: Int32) { filter.accept(token) }
}

/// Brings the session's tokens up to date before the caller's filter is asked or told anything.
private struct SessionPicker: RowPicker {
    var taking: any RowPicker
    let before: () -> Void
    let written: (Int32) -> Void

    mutating func pick(_ step: some ScoredStep, row: Int) throws -> Int32 {
        before()
        return try taking.pick(step, row: row)
    }

    mutating func accept(_ token: Int32) {
        written(token)
        taking.accept(token)
    }
}

/// For a call that only reads: with a limit of 0 the loop asks for no pick.
private struct NoPicks: RowPicker {
    func pick(_ step: some ScoredStep, row: Int) throws -> Int32 { step.topTokens[row] }
    func accept(_ token: Int32) {}
}

extension MetalEngine {
    /// Opens the file for one chat. Blocks until the model can write; `onProgress` returning false gives up.
    public func open(_ file: URL, _ options: DendriteOptions,
                     onProgress: (Double) -> Bool) throws(DendriteProblem) -> any DendriteSession {
        try MetalSession(file, options, onProgress: onProgress)
    }
}
