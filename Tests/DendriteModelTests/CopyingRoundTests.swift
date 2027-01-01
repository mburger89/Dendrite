import Testing
@testable import DendriteModel

private func mix(_ value: UInt64) -> UInt64 {
    var z = value &+ 0x9E37_79B9_7F4A_7C15
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
}

/// 0 ends a reply, 1 to 255 are a byte each.
private func bytes(_ token: Int32) -> [UInt8] { [UInt8(97 + token % 26)] }

/// A model that means to write `script`: after each token the next one of it has the best score by far enough that a
/// temperature of 0 always takes it, and a warm one mostly. The rest of the scores depend on every token read, so a
/// wrong `keep` shows in the sampled text and in what the model holds afterwards.
private final class ScriptModel: SteppedModel {
    static let vocabulary = 256

    final class Step: ScoredStep {
        let topTokens: [Int32]
        private let table: UnsafeMutableBufferPointer<Float>
        private unowned let model: ScriptModel
        private let number: Int

        init(model: ScriptModel, rows: [[Float]]) {
            self.model = model
            number = model.stepRows.count
            table = .allocate(capacity: max(1, rows.count * ScriptModel.vocabulary))
            _ = table.initialize(from: rows.flatMap { $0 })
            topTokens = rows.map { row in Int32(row.indices.max { row[$0] < row[$1] } ?? 0) }
        }

        deinit { table.deallocate() }

        func scores(row: Int) -> UnsafeBufferPointer<Float> {
            #expect(number == model.stepRows.count, "the scores of an older step")
            let start = row * ScriptModel.vocabulary
            return UnsafeBufferPointer(rebasing: table[start..<start + ScriptModel.vocabulary])
        }
    }

    let prompt: [Int32], script: [Int32]
    let maxRows: Int, contextTokens: Int, maxGuesses: Int
    var canGuess = false
    private(set) var read: [Int32] = []
    private var states: [UInt64] = []
    var position: Int { read.count }
    private(set) var stepRows: [Int] = []
    private(set) var keeps: [Int] = []
    private var keepable: Int?

    init(prompt: [Int32], script: [Int32], maxRows: Int = 64, contextTokens: Int = 1000, maxGuesses: Int = 63) {
        self.prompt = prompt
        self.script = script
        self.maxRows = maxRows
        self.contextTokens = contextTokens
        self.maxGuesses = maxGuesses
    }

    func reset() {
        read = []
        states = []
        keepable = nil
    }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        #expect(!tokens.isEmpty && tokens.count <= maxRows && position + tokens.count <= contextTokens)
        stepRows.append(tokens.count)
        let first = position
        for token in tokens {
            states.append(mix((states.last ?? 0) ^ UInt64(token + 1)))
            read.append(token)
        }
        keepable = tokens.count
        let scored: Range<Int> = switch scores {
        case .none: 0..<0
        case .last: position - 1..<position
        case .all: first..<position
        }
        return Step(model: self, rows: scored.map { after in
            // Its place in the reply. The script goes round, so that it lasts to any limit.
            let next = after + 1 - prompt.count
            let meant = next >= 0 && !script.isEmpty ? Int(script[next % script.count]) : 1
            var row = (0..<Self.vocabulary).map { Float(mix(states[after] &+ UInt64($0)) % 1000) / 1000 }
            row[0] = -1000
            row[meant] = 12
            return row
        })
    }

    func keep(_ accepted: Int) throws {
        let rows = try #require(keepable, "keep without a step before it, or a second keep")
        #expect(accepted >= 1 && accepted < rows && rows - accepted <= maxGuesses, "keep(\(accepted)) of \(rows)")
        keepable = nil
        keeps.append(accepted)
        read.removeLast(rows - accepted)
        states.removeLast(rows - accepted)
    }

    func draft(after token: Int32, count: Int) throws -> [Int32] {
        #expect(canGuess, "this model cannot guess")
        return [Int32](repeating: 1, count: count)
    }
}

/// A given text of different tokens, and a reply that repeats it with one token changed here and there, then itself.
private let given: [Int32] = (20..<100).map { Int32($0) }
private let changed: [Int32] = given.enumerated().map { $0.offset % 29 == 17 ? Int32(200 + $0.offset % 50) : $0.element }

private func copyingModel(maxRows: Int = 64, contextTokens: Int = 1000, script: [Int32] = changed + given)
    -> ScriptModel {
    ScriptModel(prompt: [2, 3] + given + [4, 5], script: script, maxRows: maxRows, contextTokens: contextTokens)
}

/// Guesses 7s, whatever the text.
private final class WrongSource: CopySource {
    private(set) var records: [(guessed: Int, kept: Int)] = []
    func begin(_ prompt: [Int32]) {}
    func guesses(after text: [Int32], limit: Int) -> [Int32] { [Int32](repeating: 7, count: limit) }
    func record(guessed: Int, kept: Int) { records.append((guessed, kept)) }
}

/// Remembers what the loop hands over.
private final class WatchingSource: CopySource {
    private(set) var prompts: [[Int32]] = []
    private(set) var texts: [[Int32]] = []
    func begin(_ prompt: [Int32]) { prompts.append(prompt) }
    func guesses(after text: [Int32], limit: Int) -> [Int32] {
        texts.append(text)
        return []
    }
    func record(guessed: Int, kept: Int) { Issue.record("nothing was guessed") }
}

private struct Run: Equatable {
    var tokens: [Int32]
    var texts: [String]
    var end: WriteStatistics.End
    var written: Int
    /// All the model holds afterwards.
    var read: [Int32]
}

private struct Writing {
    var temperature: Float = 0
    var limit = 60
    var stopAfter = Int.max

    func run(_ model: ScriptModel, _ copies: (any CopySource)?, planner: GuessPlanner? = nil) throws
        -> (run: Run, statistics: WriteStatistics, rounds: [[Int32]]) {
        var tokens: [Int32] = [], texts: [String] = [], rounds: [[Int32]] = []
        let settings = SamplerSettings(temperature: temperature, seed: 11)
        let start = SuspendingClock().now
        let statistics = try writeText(model, bytes: bytes, endOfText: [0], prompt: model.prompt, settings: settings,
                                       limit: limit, planner: planner, copies: copies, now: { start },
                                       onToken: { tokens.append($0) }, onRound: { rounds.append($0) }) {
            texts.append($0)
            return texts.count < stopAfter
        }
        return (Run(tokens: tokens, texts: texts, end: statistics.end, written: statistics.writtenTokens,
                    read: model.read), statistics, rounds)
    }

    /// Writes plainly and with copying, expects the same of both, and returns the copying run.
    @discardableResult
    func compare(_ copying: Copying, sourceLocation: SourceLocation = #_sourceLocation,
                 model make: () -> ScriptModel = { copyingModel() }) throws
        -> (model: ScriptModel, run: Run, statistics: WriteStatistics, rounds: [[Int32]]) {
        let plain = try run(make(), nil)
        #expect(plain.statistics.rounds == 0 && plain.statistics.guessesMade == 0)
        let model = make()
        let copied = try run(model, copying.source())
        #expect(copied.run == plain.run, "\(copying), \(self)", sourceLocation: sourceLocation)
        #expect(copied.statistics.guessesKept <= copied.statistics.guessesMade, sourceLocation: sourceLocation)
        return (model, copied.run, copied.statistics, copied.rounds)
    }
}

private let everyCopying: [Copying] = [.planned, .fixed(match: 3, most: 7), .fixed(match: 6, most: 63),
                                       .fixed(match: 1, most: 1), .fixed(match: 12, most: 31)]

struct CopyingRoundTests {
    @Test(arguments: everyCopying, [Float(0), 1]) func writesWhatPlainWritingWrites(copying: Copying,
                                                                                   temperature: Float) throws {
        let result = try Writing(temperature: temperature, limit: 150).compare(copying)
        #expect(result.run.written == 150)
        // Copying did happen, and saved steps.
        #expect(result.statistics.guessesKept > 20)
        #expect(result.statistics.rounds > 0 && result.statistics.rounds < 150)
        #expect(!result.model.keeps.isEmpty)
    }

    /// Every limit, end token and size of context from the first token to well inside copied stretches.
    @Test(arguments: everyCopying, [Float(0), 1]) func theEndAnywhereInACopiedStretch(copying: Copying,
                                                                                     temperature: Float) throws {
        for size in 1..<45 {
            var writing = Writing(temperature: temperature, limit: size)
            #expect(try writing.compare(copying).run.end == .limit)
            writing.limit = 500
            let full = try writing.compare(copying) {
                copyingModel(contextTokens: given.count + 4 + size)
            }
            #expect(full.run.end == .contextFull && full.run.written == size + 1)
            let ended = try writing.compare(copying) {
                copyingModel(script: Array(changed[..<size]) + [0])
            }
            if temperature == 0 { #expect(ended.run.end == .endOfText && ended.run.written == size) }
            writing.stopAfter = size
            #expect(try writing.compare(copying).run.end == .stopped)
        }
    }

    /// The end token stands in the prompt, so a copy brings it: the reply ends at a right guess.
    @Test(arguments: everyCopying, [Float(0), 1]) func theEndTokenAsARightGuess(copying: Copying,
                                                                              temperature: Float) throws {
        let ends = 16..<45
        var atAGuess = 0
        for size in ends {
            let ended = try Writing(temperature: temperature, limit: 500).compare(copying) {
                let reply = given[..<size] + [0]
                return ScriptModel(prompt: [2, 3] + reply + given[size...] + [4, 5], script: Array(reply))
            }
            #expect(ended.run.end == .endOfText && ended.run.written == size && ended.run.tokens.last == 0)
            // Copying was at work before the end.
            #expect(ended.statistics.guessesKept > 0, "\(size)")
            if ended.rounds.last?.dropFirst().contains(0) == true { atAGuess += 1 }
        }
        // Where the end token falls in a round depends on the size: often enough among the guesses.
        #expect(atAGuess > ends.count / 3, "\(atAGuess) of \(ends.count)")
    }

    @Test func sixtyThreeGuessesAllDropped() throws {
        let plain = try Writing(limit: 100).run(copyingModel(), nil)
        let model = copyingModel(), source = WrongSource()
        let copied = try Writing(limit: 100).run(model, source)
        #expect(copied.run == plain.run)
        // The first round fills all 64 rows and keeps one of them.
        #expect(copied.rounds.first?.count == 64 && model.keeps.first == 1)
        #expect(copied.statistics.guessesKept == 0 && copied.statistics.guessesMade > 63)
        #expect(source.records.first.map { $0.guessed == 63 && $0.kept == 0 } == true)
    }

    /// Without a row for a guess, or a guess to drop, there are no rounds at all.
    @Test(arguments: [(1, 63), (64, 0)]) func aModelThatCannotTakeGuessesWritesPlainly(maxRows: Int,
                                                                                    maxGuesses: Int) throws {
        for temperature: Float in [0, 1] {
            let result = try Writing(temperature: temperature).compare(.planned) {
                ScriptModel(prompt: [2, 3] + given + [4, 5], script: changed, maxRows: maxRows, maxGuesses: maxGuesses)
            }
            #expect(result.statistics.rounds == 0 && result.model.keeps.isEmpty)
            #expect(result.model.stepRows.allSatisfy { $0 <= maxRows })
        }
    }

    @Test func aSmallRoomForGuessesIsKept() throws {
        for maxRows in [2, 3, 9] {
            let result = try Writing().compare(.planned) { copyingModel(maxRows: maxRows) }
            #expect(result.rounds.map(\.count).max() == maxRows)
        }
        let few = try Writing().compare(.planned) {
            ScriptModel(prompt: [2, 3] + given + [4, 5], script: changed, maxGuesses: 4)
        }
        #expect(few.rounds.map(\.count).max() == 5)
    }

    @Test func aTextThatNeverRepeatsHasNoRoundOfMoreThanOneRow() throws {
        let fresh: [Int32] = (100..<200).map { Int32($0) }
        let result = try Writing(limit: 100).compare(.planned) {
            ScriptModel(prompt: (1..<90).map { Int32($0) }, script: fresh)
        }
        #expect(result.rounds.count == 99 && result.rounds.allSatisfy { $0.count == 1 })
        #expect(result.statistics.rounds == 99 && result.statistics.guessesMade == 0)
    }

    /// One source over two replies, as `TextGenerator` holds it: the second prompt ends in a run that only the first
    /// reply has seen go on.
    @Test func aSecondReplyDoesNotCopyFromTheFirst() throws {
        let first = copyingModel()
        let second = { ScriptModel(prompt: [6] + given[30..<36], script: (150..<190).map { Int32($0) }) }
        let fresh = try Writing(limit: 30).run(second(), Copying.planned.source())
        let source = Copying.planned.source()
        _ = try Writing().run(first, source)
        let after = try Writing(limit: 30).run(second(), source)
        #expect(after.run == fresh.run && after.rounds == fresh.rounds)
        #expect(after.statistics.guessesMade == 0)
    }

    /// The last token within the limit has no room for a guess, so the source is not asked for it.
    @Test func theSourceGetsThePromptAndEveryTokenWritten() throws {
        let model = copyingModel(), source = WatchingSource()
        let result = try Writing(limit: 5).run(model, source)
        #expect(source.prompts == [model.prompt])
        #expect(source.texts == (1..<4).map { model.prompt + result.run.tokens.prefix($0) })
    }

    /// Following a given text, the source gets the given tokens, not the engine's own.
    @Test func aFollowingWriterHandsOverTheGivenText() throws {
        let model = copyingModel(), source = WatchingSource()
        let followed: [Int32] = [9, 8, 7, 6, 5]
        let writer = FollowingWriter(guessing: false, copies: source)
        let reply = try writer.write(model, prompt: model.prompt, settings: SamplerSettings(temperature: 0),
                                     limit: 100, given: followed, bytes: bytes, endOfText: [0])
        #expect(reply.tokens == followed && reply.differing == 5)
        #expect(source.texts == (1..<4).map { model.prompt + followed.prefix($0) })
        #expect(reply.rounds.count == 4 && reply.statistics.rounds == 4)
    }

    @Test func aFollowingWriterCopies() throws {
        // Far enough into the part without changes for long copies.
        let plain = try Writing(limit: 150).run(copyingModel(), nil)
        let writer = FollowingWriter(guessing: false, copies: Copying.planned.source())
        for _ in 0..<2 {
            let model = copyingModel()
            let reply = try writer.write(model, prompt: model.prompt, settings: SamplerSettings(temperature: 0),
                                         limit: 150, given: plain.run.tokens, bytes: bytes, endOfText: [0])
            #expect(reply.tokens == plain.run.tokens && reply.differing == 0)
            #expect(reply.statistics.guessesKept > 20 && reply.rounds.contains { $0.guesses >= 31 })
        }
    }

    /// With a guessing layer the guesses are its own, also when a source is at hand.
    @Test func aModelWithAGuessingLayerWritesAsBefore() throws {
        let guessing = { () -> ScriptModel in
            let model = copyingModel()
            model.canGuess = true
            return model
        }
        let before = guessing(), with = guessing(), source = WatchingSource()
        let old = try Writing().run(before, nil, planner: GuessPlanner(fixed: 4))
        let new = try Writing().run(with, source, planner: GuessPlanner(fixed: 4))
        #expect(new.run == old.run && new.rounds == old.rounds && with.stepRows == before.stepRows)
        #expect(source.prompts.isEmpty && source.texts.isEmpty)
    }
}
