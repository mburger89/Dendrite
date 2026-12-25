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
    /// With guessing, how often the model checked a token and the guesses after it (none, at times), how many guesses
    /// it made, and how many of them were right and stayed in the model. All 0 without guessing.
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
                throw QwenError.badSettings("a round guesses 0 to \(GuessPlanner.maximum) tokens, not \(count)")
            }
            return GuessPlanner(fixed: count)
        }
    }
}

/// Writes text with the model: reads the prompt, then picks a token and reads it, over and over.
public struct TextGenerator {
    private let model: QwenModel
    private let tokenizer: Tokenizer
    private let planner: GuessPlanner?

    /// Throws for a tokenizer that does not have as many tokens as the model: it belongs to another one. `guessing`
    /// matters only for a model that can guess; what is learnt about its guesses is kept from one reply to the next.
    public init(model: QwenModel, tokenizer: Tokenizer, guessing: Guessing = .planned) throws {
        guard tokenizer.count == model.configuration.vocabulary else {
            throw QwenError.badSettings(
                "the tokenizer has \(tokenizer.count) tokens, the model \(model.configuration.vocabulary)")
        }
        self.model = model
        self.tokenizer = tokenizer
        planner = try guessing.planner()
    }

    /// Writes at most `limit` tokens after the prompt, which starts a new sequence: the model is reset. `onText` gets
    /// the text piece by piece, always in whole characters, and returns false to stop. While a long prompt is read
    /// there is no text yet: `shouldStop` is asked before each step of it, and true ends the writing as `stopped`.
    /// Throws for a prompt that is empty or longer than the context.
    /// Afterwards `model.position` counts the prompt and every picked token but the last, which was never read; after a
    /// stop while the prompt was read, only what was read of it. Guessing doesn't change this, nor the text except at
    /// near ties (see `Guessing`).
    public func write(prompt: [Int32], settings: SamplerSettings, limit: Int,
                      shouldStop: () -> Bool = { false },
                      onText: (String) -> Bool) throws -> WriteStatistics {
        try writeText(model, bytes: tokenizer.bytes(of:), endOfText: tokenizer.endOfText, prompt: prompt,
                      settings: settings, limit: limit, planner: planner, shouldStop: shouldStop, onText: onText)
    }

    /// A reply as tokens, with what each round's step read, for `dendrite-proof rounds`, which has to see where a
    /// reply with guessing leaves the one without.
    package struct Trace {
        /// Every picked token, an end-of-text token among them.
        package var tokens: [Int32] = []
        /// The rows of each round's step: the last picked token and the guesses after it. None without guessing.
        package var rounds: [[Int32]] = []
        package var statistics: WriteStatistics
    }

    /// `write`, but for the tokens.
    package func trace(prompt: [Int32], settings: SamplerSettings, limit: Int) throws -> Trace {
        var tokens: [Int32] = [], rounds: [[Int32]] = []
        let statistics = try writeText(model, bytes: tokenizer.bytes(of:), endOfText: tokenizer.endOfText,
                                       prompt: prompt, settings: settings, limit: limit, planner: planner,
                                       onToken: { tokens.append($0) }, onRound: { rounds.append($0) }) { _ in true }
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
extension QwenModel: SteppedModel {}

func writeText(_ model: some SteppedModel, bytes: (Int32) -> [UInt8], endOfText: Set<Int32>, prompt: [Int32],
               settings: SamplerSettings, limit: Int, planner: GuessPlanner? = nil,
               now: () -> ContinuousClock.Instant = { ContinuousClock().now }, shouldStop: () -> Bool = { false },
               onToken: (Int32) -> Void = { _ in }, onRound: ([Int32]) -> Void = { _ in },
               onTime: (RoundTime) -> Void = { _ in }, given: [Int32]? = nil, onDiffer: () -> Void = {},
               onText: (String) -> Bool) throws -> WriteStatistics {
    guard !prompt.isEmpty else { throw QwenError.badSettings("the prompt is empty") }
    guard prompt.count <= model.contextTokens else {
        throw QwenError.contextFull(tokens: prompt.count, capacity: model.contextTokens)
    }
    var sampler = try Sampler(settings)
    model.reset()
    // A followed reply cannot be longer than the text it follows.
    let limit = given.map { min(limit, $0.count) } ?? limit
    var picked = 0
    if limit <= 0 {
        return WriteStatistics(end: .limit, promptTokens: prompt.count, writtenTokens: 0, readSeconds: 0,
                               writeSeconds: 0)
    }
    /// The token that follows row `row` of a step. At temperature 0 the GPU's pick is taken and the scores stay
    /// where they are. Exactly one draw of the sampler otherwise, so call it only for a token that will be written
    /// (or that ends the reply): then a seed gives the same text with and without guessing.
    /// With a given text the engine picks all the same, at its usual cost, and the text's token goes on instead.
    func pick(_ step: some ScoredStep, row: Int) throws -> Int32 {
        let own: Int32
        if let token = try step.ownPick(row: row) {
            own = token
        } else if settings.temperature == 0 {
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
    /// Reads tokens and picks the one that follows.
    func next(after tokens: [Int32]) throws -> Int32 {
        let token = try pick(model.step(tokens, scores: .last), row: 0)
        try model.settle()
        return token
    }

    let started = now()
    var first = 0
    while true {
        if shouldStop() {
            return WriteStatistics(end: .stopped, promptTokens: prompt.count, writtenTokens: 0,
                                   readSeconds: (now() - started) / .seconds(1), writeSeconds: 0)
        }
        if prompt.count - first <= model.maxRows { break }
        _ = try model.step(Array(prompt[first..<first + model.maxRows]), scores: .none)
        try model.settle()
        first += model.maxRows
    }
    var token = try next(after: Array(prompt[first...]))
    let read = now()

    var readTokens = prompt.count, written = 0
    var held: [UInt8] = []
    /// Time spent in `onText`, which is no part of a round's cost.
    var listened = Duration.zero
    /// Hands out a picked token. Returns why the reply ends with it, or nil if the model is to read it.
    func give(_ token: Int32) -> WriteStatistics.End? {
        onToken(token)
        if endOfText.contains(token) { return .endOfText }
        written += 1
        held += bytes(token)
        let whole = wholeCharacters(held)
        if whole > 0 {
            let text = String(decoding: held[..<whole], as: UTF8.self)
            held.removeFirst(whole)
            let before = now()
            let goOn = onText(text)
            listened += now() - before
            if !goOn { return .stopped }
        }
        if written == limit { return .limit }
        if readTokens == model.contextTokens { return .contextFull }
        readTokens += 1
        return nil
    }

    let planner = model.canGuess ? planner : nil
    var rounds = 0, guessesMade = 0, guessesKept = 0
    /// One step over `token` and the guesses for what follows it. Hands out the guesses that the sampler picks too,
    /// and leaves in `token` the last pick: the first that was not guessed, to be handed out next, unless the reply
    /// ended at a right guess.
    func round(planner: GuessPlanner) throws -> WriteStatistics.End? {
        let start = now(), listenedBefore = listened
        // A step's rows are the token and its guesses, and each row's pick must fit within the limit.
        let count = max(0, min(planner.next, limit - written - 1, model.contextTokens - model.position - 1,
                               model.maxGuesses, model.maxRows - 1))
        let guesses = count > 0 ? try model.draft(after: token, count: count) : []
        let drafted = now()
        let step = try model.step([token] + guesses, scores: .all)
        let checked = now()
        onRound([token] + guesses)
        var row = 0
        var end: WriteStatistics.End?
        // The step's scores must be read before the next step, and are: all picks are made here.
        try withExtendedLifetime(step) {
            while true {
                token = try pick(step, row: row)
                guard row < guesses.count, token == guesses[row] else { break }
                end = give(token)
                if end != nil { break }
                row += 1
            }
        }
        // The rows up to the one of the last pick hold written tokens; the guesses after them are forgotten.
        if row < guesses.count { try model.keep(row + 1) }
        try model.settle()
        rounds += 1
        guessesMade += guesses.count
        guessesKept += row
        let cost = (now() - start - (listened - listenedBefore)) / .milliseconds(1)
        onTime(RoundTime(guesses: guesses.count, kept: row, draftMs: (drafted - start) / .milliseconds(1),
                         checkMs: (checked - drafted) / .milliseconds(1), ms: cost))
        // A round that ended the reply at a right guess never tried the next one: learnt from, it would count as wrong.
        if end == nil { planner.record(count: guesses.count, tokens: row + 1, milliseconds: cost) }
        return end
    }

    func writeOn() throws -> WriteStatistics.End {
        if let end = give(token) { return end }
        while true {
            if let planner {
                // An end at a right guess, which is handed out already.
                if let end = try round(planner: planner) { return end }
            } else {
                token = try next(after: [token])
            }
            if let end = give(token) { return end }
        }
    }
    let end = try writeOn()
    // Half a character that nothing will complete. Not after a stop: the caller wants no more.
    if end != .stopped, !held.isEmpty { _ = onText(String(decoding: held, as: UTF8.self)) }

    func seconds(_ duration: Duration) -> Double { duration / .seconds(1) }
    return WriteStatistics(end: end, promptTokens: prompt.count, writtenTokens: written,
                           readSeconds: seconds(read - started), writeSeconds: seconds(now() - read),
                           rounds: rounds, guessesMade: guessesMade, guessesKept: guessesKept)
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
