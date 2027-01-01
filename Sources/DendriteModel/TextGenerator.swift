/// Why writing stopped, how many tokens went in and out, and how long each took.
public struct WriteStatistics: Sendable, Equatable {
    public enum End: Sendable {
        /// The model ended its reply.
        case endOfText
        case limit
        /// `onText` returned false, or `shouldStop` true.
        case stopped
        case contextFull
    }
    public let end: End
    public let promptTokens: Int
    /// Without the end-of-text token.
    public let writtenTokens: Int
    /// The prompt, up to and including the choice of the first token.
    public let readSeconds: Double
    /// Everything after that: one step of the model for each further token, or each round with guessing.
    public let writeSeconds: Double
    /// With guessing or copying, how often the model checked a token and the guesses after it (none, at times), how
    /// many guesses were made, and how many of them were right and stayed in the model. All 0 without either.
    public internal(set) var rounds = 0
    public internal(set) var guessesMade = 0
    public internal(set) var guessesKept = 0
}

/// How many tokens are guessed ahead of each step, for a model that can guess. The text is the same either way, except
/// where two tokens are nearly tied: the size of a step moves the scores by a rounding error, which can turn such a pick.
public enum Guessing: Sendable, Equatable {
    case off
    /// As many as measured round times and the share of right guesses say, 0 to 7. As times vary, so do the steps: the
    /// same prompt and seed can part at a near tie from one run to the next. Use `off` where a text must repeat.
    case planned
    /// The same number in every round, 0 to 7, for measuring.
    case fixed(Int)

    /// What decides the counts; nil for none.
    func planner() throws -> GuessPlanner? {
        switch self {
        case .off: return nil
        case .planned: return GuessPlanner()
        case .fixed(let count):
            guard (0...GuessPlanner.maximum).contains(count) else {
                throw ModelError.badSettings("a round guesses 0 to \(GuessPlanner.maximum) tokens, not \(count)")
            }
            return GuessPlanner(fixed: count)
        }
    }
}

/// Writes text with the model: reads the prompt, then picks a token and reads it, over and over.
public struct TextGenerator {
    private let model: any LanguageModel
    private let tokenizer: Tokenizer
    private let planner: GuessPlanner?
    private let copies: (any CopySource)?

    /// Throws for a tokenizer that does not have as many tokens as the model: it belongs to another one. `guessing`
    /// matters only for a model that can guess; what is learnt about its guesses is kept from one reply to the next.
    ///
    /// Without `copying` the model says whether replies copy from earlier text (`copiesByDefault`; see `Copying`);
    /// `.planned` or `.fixed` switches it on for any model. A round has guesses or copies: for a model that can guess,
    /// asking for copies needs `guessing: .off`.
    ///
    /// `write` takes the prompt as tokens. Llama and Devstral files want the start token first, which
    /// `Tokenizer.encode` adds only with `addsStart: true`.
    public init(model: any LanguageModel, tokenizer: Tokenizer, guessing: Guessing = .planned,
                copying: Copying? = nil) throws {
        guard tokenizer.count == model.vocabulary else {
            throw ModelError.badSettings(
                "the tokenizer has \(tokenizer.count) tokens, the model \(model.vocabulary)")
        }
        self.model = model
        self.tokenizer = tokenizer
        planner = try guessing.planner()
        if let copying, copying != .off, model.canGuess, guessing != .off {
            throw ModelError.badSettings("a round has guesses or copies, not both: give guessing: .off to copy")
        }
        copies = try (copying ?? (model.copiesByDefault ? .planned : .off)).checkedSource()
    }

    /// Writes at most `limit` tokens after the prompt, which starts a new sequence: the model is reset. `onText` gets
    /// the text piece by piece, always in whole characters, and returns false to stop. While a long prompt is read
    /// there is no text yet: `shouldStop` is asked before each step of it, and true ends the writing as `stopped`.
    /// Throws for a prompt that is empty or longer than the context.
    /// Afterwards `model.position` counts the prompt and every picked token but the last, which was never read; after a
    /// stop while the prompt was read, only what was read of it. Guessing and copying don't change this, nor the text
    /// except at near ties (see `Guessing`).
    public func write(prompt: [Int32], settings: SamplerSettings, limit: Int,
                      shouldStop: () -> Bool = { false },
                      onText: (String) -> Bool) throws -> WriteStatistics {
        try writeText(model, bytes: tokenizer.bytes(of:), endOfText: tokenizer.endOfText, prompt: prompt,
                      settings: settings, limit: limit, planner: planner, copies: copies, shouldStop: shouldStop,
                      onText: onText)
    }

    /// A reply as tokens, with what each round's step read, for `dendrite-proof rounds`, which has to see where a
    /// reply with guessing leaves the one without.
    package struct Trace {
        /// Every picked token, an end-of-text token among them.
        package var tokens: [Int32] = []
        /// The rows of each round's step: the last picked token and the guesses after it. None without guessing or
        /// copying.
        package var rounds: [[Int32]] = []
        package var statistics: WriteStatistics
    }

    /// `write`, but for the tokens.
    package func trace(prompt: [Int32], settings: SamplerSettings, limit: Int) throws -> Trace {
        var tokens: [Int32] = [], rounds: [[Int32]] = []
        let statistics = try writeText(model, bytes: tokenizer.bytes(of:), endOfText: tokenizer.endOfText,
                                       prompt: prompt, settings: settings, limit: limit, planner: planner,
                                       copies: copies, onToken: { tokens.append($0) }, onRound: { rounds.append($0) }) { _ in true }
        return Trace(tokens: tokens, rounds: rounds, statistics: statistics)
    }
}

/// What the writing loop needs of a model and of one step's result, so that it can be tried without the model.
/// Public, with `SteppedModel`, so that the speed comparison can drive llama.cpp through this very loop.
public protocol ScoredStep {
    var topTokens: [Int32] { get }
    func scores(row: Int) -> UnsafeBufferPointer<Float>
    /// An engine with a sampler of its own picks with it; nil leaves the pick to the writing loop.
    func ownPick(row: Int) throws -> Int32?
}

public extension ScoredStep {
    func ownPick(row: Int) throws -> Int32? { nil }
}

public protocol SteppedModel: AnyObject {
    associatedtype Step: ScoredStep
    var maxRows: Int { get }
    var contextTokens: Int { get }
    var position: Int { get }
    var canGuess: Bool { get }
    var maxGuesses: Int { get }
    func reset()
    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step
    /// Up to `count` guesses for what follows `token`, which the model has not read. Changes nothing.
    func draft(after token: Int32, count: Int) throws -> [Int32]
    /// Keeps the first `accepted` rows of the last step. The writing loop calls it only after a step that has guesses
    /// among its rows, at most once, and only to drop some: at least one row stays, at most `maxGuesses` go.
    func keep(_ accepted: Int) throws
    /// Called once after every step, when its picks are made and `keep` is done: for an engine that has something left
    /// to do with the rows that stayed. Ours does all of it inside the step.
    func settle() throws
}

public extension SteppedModel {
    func settle() throws {}
}

/// One round of a reply with guessing, as measured.
public struct RoundTime: Sendable, Equatable {
    /// Guesses made, and how many of them were right.
    public let guesses, kept: Int
    /// Making the guesses, the step that checks them, and the whole round as the planner is told it.
    public let draftMs, checkMs, ms: Double
}

extension StepResult: ScoredStep {}

/// A model of ours, as `TextGenerator` takes it: its steps give `StepResult`.
public protocol LanguageModel: SteppedModel where Step == StepResult {
    /// How many tokens the model scores.
    var vocabulary: Int { get }
    /// Whether `TextGenerator` copies from earlier text when its caller says nothing of it (see `Copying`).
    var copiesByDefault: Bool { get }
}

func writeText(_ model: some SteppedModel, bytes: (Int32) -> [UInt8], endOfText: Set<Int32>, prompt: [Int32],
               settings: SamplerSettings, limit: Int, planner: GuessPlanner? = nil, copies: (any CopySource)? = nil,
               now: () -> SuspendingClock.Instant = { SuspendingClock().now }, shouldStop: () -> Bool = { false },
               onToken: (Int32) -> Void = { _ in }, onRound: ([Int32]) -> Void = { _ in },
               onTime: (RoundTime) -> Void = { _ in }, given: [Int32]? = nil, onDiffer: () -> Void = {},
               onText: (String) -> Bool) throws -> WriteStatistics {
    guard !prompt.isEmpty else { throw ModelError.badSettings("the prompt is empty") }
    guard prompt.count <= model.contextTokens else {
        throw ModelError.contextFull(tokens: prompt.count, capacity: model.contextTokens)
    }
    let sampler = try Sampler(settings)
    model.reset()
    // A followed reply cannot be longer than the text it follows.
    let limit = given.map { min(limit, $0.count) } ?? limit
    if limit <= 0 {
        return WriteStatistics(end: .limit, promptTokens: prompt.count, writtenTokens: 0, readSeconds: 0,
                               writeSeconds: 0)
    }
    var held: [UInt8] = []
    /// Time spent in `onText`, which is no part of a round's cost.
    var listened = Duration.zero
    let result = try withoutActuallyEscaping(onDiffer) { onDiffer in
        var picker = TextPicker(sampler: sampler, temperature: settings.temperature, given: given, onDiffer: onDiffer)
        return try writeTokens(
            model, sequence: prompt, picker: &picker, endOfText: endOfText, limit: limit, planner: planner,
            copies: copies, scoresEveryStep: false, onStep: { _ in !shouldStop() },
            onToken: { token in
                onToken(token)
                held += bytes(token)
                let whole = wholeCharacters(held)
                guard whole > 0 else { return true }
                let text = String(decoding: held[..<whole], as: UTF8.self)
                held.removeFirst(whole)
                let before = now()
                let goOn = onText(text)
                listened += now() - before
                return goOn
            },
            onEnd: onToken, now: now, listened: { listened }, onRound: onRound, onTime: onTime)
    }
    // Half a character that nothing will complete. Not after a stop: the caller wants no more.
    if result.end != .stopped, !held.isEmpty { _ = onText(String(decoding: held, as: UTF8.self)) }

    return WriteStatistics(end: result.end, promptTokens: prompt.count, writtenTokens: result.written,
                           readSeconds: result.readSeconds, writeSeconds: result.writeSeconds,
                           rounds: result.rounds, guessesMade: result.guessed, guessesKept: result.kept)
}

/// The picker of `writeText`: the engine's own pick where it has one, else the best token or the sampler's.
private struct TextPicker: RowPicker {
    var sampler: Sampler
    let temperature: Float
    /// The text a reply follows, and what is told of each pick that is not its token.
    let given: [Int32]?
    let onDiffer: () -> Void
    private var picked = 0

    init(sampler: Sampler, temperature: Float, given: [Int32]?, onDiffer: @escaping () -> Void) {
        self.sampler = sampler
        self.temperature = temperature
        self.given = given
        self.onDiffer = onDiffer
    }

    /// At temperature 0 the GPU's pick is taken and the scores stay where they are. Exactly one draw of the sampler
    /// otherwise. With a given text the engine picks all the same, at its usual cost, and the text's token goes on
    /// instead.
    mutating func pick(_ step: some ScoredStep, row: Int) throws -> Int32 {
        let own: Int32
        if let token = try step.ownPick(row: row) {
            own = token
        } else if temperature == 0 {
            own = step.topTokens[row]
        } else {
            // The scores are a pointer into the model's memory, good only while the result is kept.
            own = try withExtendedLifetime(step) { try sampler.pick(step.scores(row: row)) }
        }
        guard let given else { return own }
        defer { picked += 1 }
        if own != given[picked] { onDiffer() }
        return given[picked]
    }

    func accept(_ token: Int32) {}
}

/// How many of the bytes can be given out: all but a character at the end that more bytes could still complete.
private func wholeCharacters(_ bytes: [UInt8]) -> Int {
    // A character has at most four bytes, so an unfinished one begins among the last three.
    for start in bytes.indices.suffix(3).reversed() {
        let lead = bytes[start]
        if lead & 0xC0 == 0x80 { continue }  // goes on from an earlier byte
        let length: Int
        switch lead {
        case 0xC2...0xDF: length = 2
        case 0xE0...0xEF: length = 3
        case 0xF0...0xF4: length = 4
        default: return bytes.count
        }
        let have = bytes.count - start
        guard have < length else { return bytes.count }
        // Some leads allow only part of the range for the second byte.
        let second: ClosedRange<UInt8> = switch lead {
        case 0xE0: 0xA0...0xBF
        case 0xED: 0x80...0x9F
        case 0xF0: 0x90...0xBF
        case 0xF4: 0x80...0x8F
        default: 0x80...0xBF
        }
        return have > 1 && !second.contains(bytes[start + 1]) ? bytes.count : start
    }
    return bytes.count
}
