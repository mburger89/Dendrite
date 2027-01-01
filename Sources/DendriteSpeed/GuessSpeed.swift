import DendriteMetal
import Foundation

/// Which comparison a reply belongs to.
public enum GuessArm: String, CaseIterable, Codable, Sendable {
    /// Both engines guess, at most 7 ahead.
    case guess
    /// Neither guesses, and neither loads its guessing layer: the tie to the earlier figures of plain writing.
    case plain
    /// Ours as in `guess`, llama.cpp with at most 4, as Bismuth used it.
    case four
    /// Neither loads a guessing layer: both copy from earlier text, at most 63 guesses a round, following whole replies.
    case copy

    /// Whether the arm opens both engines with their guessing layers.
    public var usesGuessingLayer: Bool { self == .guess || self == .four }
}

public enum ReplyMode: String, CaseIterable, Codable, Sendable {
    case greedy
    /// The chat settings of `rounds`.
    case sampled
}

/// What both engines are asked to do when whole replies are timed.
public struct GuessPlan: Sendable {
    public struct Sampling: Equatable, Sendable {
        public let temperature, topP: Float
        public let topK: Int
    }

    public let contextTokens = 8192
    /// The most tokens of one step.
    public let stepTokens = 512
    public let maxGuesses = 7
    /// The most guesses of llama.cpp's side in the `four` arm.
    public let fourGuesses = 4
    /// The most guesses of a round with copying, on both sides: 64 rows with the token they follow.
    public let copyGuesses = 63
    /// The prompts of the copying arm that are measured; those after them are for trying settings.
    static let copyReplies = 8
    /// The seed the followed texts are written with, and the one of the timed runs.
    public let textSeed: UInt32 = 1, timedSeed: UInt32 = 2
    public let limit: Int
    /// Tokens of the untimed reply that each process begins with.
    public let warmUpTokens: Int
    /// Seconds of rest before every timed reply.
    public let rest: Double
    /// A short run to see that the commands work. Its figures are not to be quoted.
    public let quick: Bool

    /// `rest` in place of the usual seconds before every reply, for trying settings, where all of them rest alike.
    public init(quick: Bool = false, rest: Double? = nil) {
        self.quick = quick
        limit = quick ? 40 : 200
        warmUpTokens = quick ? 12 : 24
        self.rest = rest ?? (quick ? 1 : 5)
    }

    /// The prompts of an arm, as indices into `ReplyPrompt.all`, or for `copy` into `CopyingReplies.prompts`.
    public func prompts(_ arm: GuessArm) -> [Int] {
        if arm == .copy { return quick ? [0, 5] : Array(0..<Self.copyReplies) }
        if quick { return [0, 7] }
        return arm == .plain ? [0, 3, 7] : Array(ReplyPrompt.all.indices)
    }

    /// The most tokens of a timed reply. A copying reply is followed to its end: the copying is in all of it.
    public func limit(_ arm: GuessArm) -> Int { arm == .copy && !quick ? 900 : limit }

    public func sampling(_ mode: ReplyMode, thinking: Bool) -> Sampling {
        switch mode {
        case .greedy: Sampling(temperature: 0, topP: 1, topK: 0)
        case .sampled: Sampling(temperature: thinking ? 0.6 : 0.7, topP: thinking ? 0.95 : 0.8, topK: 20)
        }
    }

    /// The turns an engine has for each reply: ours, llama.cpp's, llama.cpp's, ours, and for the copying arm that again
    /// the other way round.
    public static func turns(_ engine: String, arm: GuessArm) -> [Int] {
        let two = engine == "ours" ? [1, 4] : [2, 3]
        return arm == .copy ? two + (engine == "ours" ? [6, 7] : [5, 8]) : two
    }
}

/// A reply both engines follow: the prompt's tokens, which each engine's own tokenizer has to give as well, and the
/// tokens llama.cpp wrote plainly.
public struct GivenReply: Codable, Sendable, Equatable {
    public var prompt: Int
    public var promptTokens, tokens: [Int32]

    public init(prompt: Int, promptTokens: [Int32], tokens: [Int32]) {
        (self.prompt, self.promptTokens, self.tokens) = (prompt, promptTokens, tokens)
    }
}

/// The file of the followed replies of one mode.
public struct GivenTexts: Codable, Sendable, Equatable {
    public var mode: ReplyMode
    public var replies: [GivenReply]

    public init(mode: ReplyMode, replies: [GivenReply]) { (self.mode, self.replies) = (mode, replies) }

    public static func read(_ path: String, mode: ReplyMode) throws -> GivenTexts {
        let texts = try JSONDecoder().decode(GivenTexts.self, from: Data(contentsOf: URL(filePath: path)))
        guard texts.mode == mode else { throw GuessSpeedError.wrongTexts("\(path) holds \(texts.mode.rawValue) replies") }
        return texts
    }

    /// The reply to follow for prompt `prompt`, if this engine reads the prompt as the same tokens.
    public func reply(_ prompt: Int, promptTokens: [Int32]) throws -> GivenReply {
        guard let reply = replies.first(where: { $0.prompt == prompt }) else {
            throw GuessSpeedError.wrongTexts("there is no \(mode.rawValue) reply for prompt \(prompt)")
        }
        guard reply.promptTokens == promptTokens else {
            throw GuessSpeedError.wrongTexts("prompt \(prompt) is other tokens here than where the reply was written")
        }
        return reply
    }
}

public enum GuessSpeedError: Error, CustomStringConvertible {
    case wrongTexts(String)

    public var description: String {
        switch self {
        case .wrongTexts(let what): "the followed replies cannot be used: \(what)"
        }
    }
}

/// What one reply took, as an engine's side hands it over.
public struct MeasuredReply: Sendable, Equatable {
    /// One round: guesses made, guesses kept, then milliseconds for the draft, the check and the whole round.
    public struct Round: Sendable, Equatable {
        public let guesses, kept: Int
        public let draftMs, checkMs, ms: Double

        public init(guesses: Int, kept: Int, draftMs: Double, checkMs: Double, ms: Double) {
            (self.guesses, self.kept, self.draftMs, self.checkMs, self.ms) = (guesses, kept, draftMs, checkMs, ms)
        }
    }

    /// The tokens picked in the timed span: all of the reply but the first.
    public var tokens: Int
    /// From the first token's pick to the last.
    public var seconds: Double
    /// The prompt, up to and including the first token's pick. Not part of `seconds`.
    public var readSeconds: Double
    public var promptTokens: Int
    /// The picks of the engine's own that were not the followed text's token.
    public var differing: Int
    public var rounds: [Round]

    public init(tokens: Int, seconds: Double, readSeconds: Double, promptTokens: Int, differing: Int,
                rounds: [Round]) {
        (self.tokens, self.seconds, self.readSeconds) = (tokens, seconds, readSeconds)
        (self.promptTokens, self.differing, self.rounds) = (promptTokens, differing, rounds)
    }
}

/// One line of the raw file.
public struct GuessRecord: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable {
        /// From opening the file to the model being ready.
        case load
        case reply
        /// The memory held after the last reply.
        case memory
    }

    public var kind: Kind
    public var engine: String
    public var arm: GuessArm
    public var mode: ReplyMode
    public var turn: Int
    public var quick = false
    public var noisy = false
    /// What our guesses are scored with; nil where nothing guesses with such a choice (llama.cpp, plain writing).
    public var head: String?
    /// How this engine copies, in the copying arm.
    public var copying: String?
    public var prompt: Int?
    /// The kind of text the prompt asks for.
    public var text: String?
    public var tokens: Int?
    public var seconds, readSeconds: Double?
    public var promptTokens: Int?
    public var differing: Int?
    public var rounds, guessesMade, guessesKept: Int?
    /// Each round as guesses, kept, draft ms, check ms, round ms.
    public var roundList: [[Double]]?
    /// The median round by the number of guesses.
    public var medianRoundMs: [String: Double]?
    public var allocatedBytes, footprintBytes: Int?
    public var thermal: Int?

    public init(kind: Kind, engine: String, arm: GuessArm, mode: ReplyMode, turn: Int) {
        (self.kind, self.engine, self.arm, self.mode, self.turn) = (kind, engine, arm, mode, turn)
    }

    public mutating func take(_ reply: MeasuredReply) {
        (tokens, seconds, readSeconds) = (reply.tokens, reply.seconds, reply.readSeconds)
        (promptTokens, differing) = (reply.promptTokens, reply.differing)
        rounds = reply.rounds.count
        guessesMade = reply.rounds.reduce(0) { $0 + $1.guesses }
        guessesKept = reply.rounds.reduce(0) { $0 + $1.kept }
        func rounded(_ ms: Double) -> Double { (ms * 100).rounded() / 100 }
        roundList = reply.rounds.map {
            [Double($0.guesses), Double($0.kept), rounded($0.draftMs), rounded($0.checkMs), rounded($0.ms)]
        }
        medianRoundMs = Dictionary(grouping: reply.rounds) { String($0.guesses) }.mapValues { rounds in
            TimedRuns.Summary(milliseconds: rounds.map { rounded($0.ms) }).medianMs
        }
    }

    public var jsonLine: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return String(decoding: (try? encoder.encode(self)) ?? Data(), as: UTF8.self)
    }
}

/// One process of the comparison: the same steps whichever engine answers, so that neither is timed in another way.
public struct GuessSpeedRun {
    let engine: String
    let arm: GuessArm
    let mode: ReplyMode
    let turn: Int
    let plan: GuessPlan
    let head: String?
    let copying: String?
    /// The prompts the numbers point into.
    let asked: [ReplyPrompt]
    let pause: (Double) -> Void
    /// The machine's thermal state; above 0 a timing is not to be trusted.
    let thermal: () -> Int
    let emit: (GuessRecord) -> Void

    public init(engine: String, arm: GuessArm, mode: ReplyMode, turn: Int, plan: GuessPlan, head: String? = nil,
                copying: String? = nil, asked: [ReplyPrompt] = ReplyPrompt.all,
                pause: @escaping (Double) -> Void = { Thread.sleep(forTimeInterval: $0) },
                thermal: @escaping () -> Int = { ProcessInfo.processInfo.thermalState.rawValue },
                emit: @escaping (GuessRecord) -> Void) {
        (self.engine, self.arm, self.mode, self.turn, self.plan) = (engine, arm, mode, turn, plan)
        (self.head, self.pause, self.emit) = (head, pause, emit)
        (self.copying, self.asked, self.thermal) = (copying, asked, thermal)
    }

    private func record(_ kind: GuessRecord.Kind) -> GuessRecord {
        var record = GuessRecord(kind: kind, engine: engine, arm: arm, mode: mode, turn: turn)
        record.quick = plan.quick
        record.head = head
        record.copying = copying
        record.thermal = thermal()
        record.noisy = (record.thermal ?? 0) > 0
        return record
    }

    /// `warmUp` writes one reply that counts for nothing, with a planner of its own; then `reply` writes each of
    /// `prompts`, with one planner over all of them, each after a rest.
    public func run(prompts: [Int], loadSeconds: Double, warmUp: () throws -> Void,
                    reply: (Int) throws -> MeasuredReply) rethrows {
        var load = record(.load)
        load.seconds = loadSeconds
        emit(load)
        try warmUp()
        for prompt in prompts {
            pause(plan.rest)
            var record = record(.reply)
            (record.prompt, record.text) = (prompt, asked[prompt].kind)
            record.take(try reply(prompt))
            // A machine that warmed up while the reply was written counts too.
            record.thermal = max(record.thermal ?? 0, thermal())
            record.noisy = (record.thermal ?? 0) > 0
            emit(record)
        }
        var memory = record(.memory)
        (memory.allocatedBytes, memory.footprintBytes) = memoryHeld()
        emit(memory)
    }
}
