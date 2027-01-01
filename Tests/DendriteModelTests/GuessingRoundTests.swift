import Testing
@testable import DendriteModel

/// SplitMix64, so every run of a test is the same.
private func mix(_ value: UInt64) -> UInt64 {
    var z = value &+ 0x9E37_79B9_7F4A_7C15
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
}

private struct Broken: Error, Equatable {}

/// A model whose scores after a token depend on every token read up to it, so that a wrong `keep` changes the text.
/// Its guesses come from what plain writing picked (`truth`), each one right by the chance `rate`.
private final class MadeUpModel: SteppedModel {
    static let vocabulary = 16
    static let prompt: [Int32] = [3, 1, 2, 9, 14]

    final class Step: ScoredStep {
        let topTokens: [Int32]
        private let table: UnsafeMutableBufferPointer<Float>
        private unowned let model: MadeUpModel
        private let number: Int

        init(model: MadeUpModel, rows: [[Float]]) {
            self.model = model
            number = model.stepCalls
            table = .allocate(capacity: max(1, rows.count * MadeUpModel.vocabulary))
            _ = table.initialize(from: rows.flatMap { $0 })
            topTokens = rows.map { row in Int32(row.indices.max { row[$0] < row[$1] } ?? 0) }
        }

        deinit { table.deallocate() }

        func scores(row: Int) -> UnsafeBufferPointer<Float> {
            #expect(number == model.stepCalls, "the scores of an older step")
            #expect(row < topTokens.count)
            model.scoresRead += 1
            let start = row * MadeUpModel.vocabulary
            return UnsafeBufferPointer(rebasing: table[start..<start + MadeUpModel.vocabulary])
        }
    }

    let maxRows: Int, contextTokens: Int, maxGuesses: Int
    var canGuess = true
    private(set) var read: [Int32] = []
    private var states: [UInt64] = []
    var position: Int { read.count }

    /// Picks that are certain, by the position of the picked token.
    var forced: [Int: Int32] = [:]
    var truth: [Int32] = []
    var rate = 1.0
    /// Whether a draft may bring fewer guesses than asked, also none.
    var cutsDrafts = false
    var failingDraft = 0, failingStep = 0
    /// Whether a draft guessed `token` for the pick number `index` of the reply, counted from 0.
    func guessed(_ token: Int32, asPick index: Int) -> Bool {
        guessed.contains { $0[Self.prompt.count + index] == token }
    }
    /// Milliseconds: the clock the writing loop is given.
    var elapsed = 0.0
    var draftCost = 0.0, stepCost = 0.0, rowCost = 0.0

    private(set) var stepRows: [Int] = []
    private(set) var drafts: [Int] = []
    /// What each draft returned, by the position of the pick each guess is for.
    private(set) var guessed: [[Int: Int32]] = []
    private(set) var keeps: [Int] = []
    private(set) var stepCalls = 0
    private(set) var draftCalls = 0
    var scoresRead = 0
    private var seed: UInt64 = 1
    /// The rows of the last step while `keep` may still be called for it.
    private var keepable: Int?
    private var failed = false

    init(maxRows: Int = 8, contextTokens: Int = 200, maxGuesses: Int = 7) {
        self.maxRows = maxRows
        self.contextTokens = contextTokens
        self.maxGuesses = maxGuesses
    }

    private func random() -> UInt64 {
        seed &+= 1
        return mix(seed)
    }

    func reset() {
        read = []
        states = []
        keepable = nil
        failed = false
    }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        #expect(!failed, "a step after a failed one, without reset")
        #expect(!tokens.isEmpty && tokens.count <= maxRows && position + tokens.count <= contextTokens)
        stepCalls += 1
        stepRows.append(tokens.count)
        elapsed += stepCost + rowCost * Double(tokens.count)
        let first = position
        for token in tokens {
            states.append(mix((states.last ?? 0) ^ UInt64(token + 1)))
            read.append(token)
        }
        if stepCalls == failingStep {
            failed = true
            throw Broken()
        }
        keepable = tokens.count
        let scored: Range<Int> = switch scores {
        case .none: 0..<0
        case .last: position - 1..<position
        case .all: first..<position
        }
        return Step(model: self, rows: scored.map { after in
            if let token = forced[after + 1] {
                return (0..<Self.vocabulary).map { $0 == Int(token) ? 1000 : 0 }
            }
            // The end token only where a test forces it.
            return (0..<Self.vocabulary).map { $0 == 0 ? -1000 : Float(mix(states[after] &+ UInt64($0)) % 4000) / 1000 }
        })
    }

    func keep(_ accepted: Int) throws {
        let rows = try #require(keepable, "keep without a step before it, or a second keep")
        #expect(accepted >= 1 && accepted <= rows && rows - accepted <= maxGuesses, "keep(\(accepted)) of \(rows)")
        keepable = nil
        keeps.append(accepted)
        read.removeLast(rows - accepted)
        states.removeLast(rows - accepted)
    }

    func draft(after token: Int32, count: Int) throws -> [Int32] {
        #expect(count >= 1 && count <= maxGuesses && position + 1 + count <= contextTokens)
        draftCalls += 1
        drafts.append(count)
        if draftCalls == failingDraft { throw Broken() }
        elapsed += draftCost * Double(count)
        let next = position - Self.prompt.count
        if next < truth.count { #expect(token == truth[next], "drafted after a token that was not picked there") }
        let length = cutsDrafts ? Int(random() % UInt64(count + 1)) : count
        let first = position + 1
        let guesses: [Int32] = (0..<length).map { i in
            let at = next + 1 + i
            let right = at < truth.count ? truth[at] : 1
            if Double(random() % 1_000_000) / 1_000_000 < rate { return right }
            return (right + 1 + Int32(random() % UInt64(Self.vocabulary - 1))) % Int32(Self.vocabulary)
        }
        guessed.append(Dictionary(uniqueKeysWithValues: guesses.enumerated().map { (first + $0.offset, $0.element) }))
        return guesses
    }
}

/// 0 ends a reply; the rest holds characters of one to four bytes, cut into their bytes.
private let pieces: [[UInt8]] = [Array("<end>".utf8), Array("a".utf8), Array("b".utf8), Array("c".utf8),
                                 [0xC3], [0xA9], [0xE4], [0xB8], [0xAD], Array("d".utf8),
                                 [0xF0], [0x9F], [0x98], [0x80], Array("e".utf8), Array("f".utf8)]

private struct Run: Equatable {
    var texts: [String]
    var end: WriteStatistics.End
    var written: Int
    /// All the model holds afterwards.
    var read: [Int32]
}

private struct Writing {
    var temperature: Float = 0
    var seed: UInt64 = 0
    var limit = 40
    var stopAfter = Int.max
    /// What `onText` costs on the model's clock.
    var listening = 0.0

    /// `picks` are the written tokens.
    func run(_ model: MadeUpModel, _ planner: GuessPlanner?) throws
        -> (run: Run, statistics: WriteStatistics, picks: [Int32]) {
        var texts: [String] = []
        var picks: [Int32] = []
        let base = SuspendingClock().now
        let settings = SamplerSettings(temperature: temperature, seed: seed)
        let statistics = try writeText(model, bytes: { picks.append($0); return pieces[Int($0)] }, endOfText: [0], prompt: MadeUpModel.prompt,
                                       settings: settings, limit: limit, planner: planner,
                                       now: { base.advanced(by: .microseconds(Int(model.elapsed * 1000))) }) {
            texts.append($0)
            model.elapsed += listening
            return texts.count < stopAfter
        }
        #expect(statistics.promptTokens == MadeUpModel.prompt.count)
        return (Run(texts: texts, end: statistics.end, written: statistics.writtenTokens, read: model.read), statistics, picks)
    }

    /// Plain writing, and every token it picks, which the guessing run's drafts are made from: also the last one,
    /// which is not read, and what it would have gone on with had `onText` not stopped it.
    func plain(_ model: () -> MadeUpModel) throws -> (run: Run, truth: [Int32]) {
        let stopped = model()
        let result = try run(stopped, nil)
        #expect(result.statistics.rounds == 0 && result.statistics.guessesMade == 0 && result.statistics.guessesKept == 0)
        #expect(stopped.keeps.isEmpty && stopped.drafts.isEmpty)
        var on = self
        on.stopAfter = .max
        let whole = try on.run(model(), nil)
        return (result.run, whole.picks + (whole.run.end == .endOfText ? [0] : []))
    }

    /// Writes plainly and with guessing, expects the same of both, and returns the guessing run.
    @discardableResult
    func compare(_ guessing: Guessing, rate: Double = 1, cuts: Bool = false,
                 sourceLocation: SourceLocation = #_sourceLocation,
                 model make: () -> MadeUpModel = { MadeUpModel() }) throws -> (model: MadeUpModel, statistics: WriteStatistics) {
        let plain = try plain(make)
        let model = make()
        model.truth = plain.truth
        model.rate = rate
        model.cutsDrafts = cuts
        let guessed = try run(model, try guessing.planner())
        #expect(guessed.run == plain.run, "\(guessing), rate \(rate), \(self)", sourceLocation: sourceLocation)
        if temperature == 0 { #expect(model.scoresRead == 0, sourceLocation: sourceLocation) }
        let statistics = guessed.statistics
        #expect(statistics.guessesKept <= statistics.guessesMade, sourceLocation: sourceLocation)
        return (model, statistics)
    }
}

private let everyGuessing: [Guessing] = (0...7).map { .fixed($0) } + [.planned]

/// With all drafts right and `count` guesses a round, whether pick number `index` is a guess: the first pick comes from
/// the prompt, and the last of each round's `count + 1` picks is one past the guesses.
private func isGuessed(_ index: Int, count: Int) -> Bool { index >= 1 && (index - 1) % (count + 1) < count }

struct GuessingRoundTests {
    @Test(arguments: everyGuessing, [0, 0.3, 0.7, 1.0])
    func writesWhatPlainWritingWrites(guessing: Guessing, rate: Double) throws {
        for seed in 0..<15 as Range<UInt64> {
            for temperature: Float in [0, 1.2] {
                var writing = Writing(temperature: temperature, seed: seed)
                writing.limit = 20 + Int(seed)
                let statistics = try writing.compare(guessing, rate: rate) {
                    let model = MadeUpModel()
                    model.forced[5] = Int32(1 + seed % 15)  // Other texts for other seeds, also greedy ones.
                    return model
                }.statistics
                // The made-up drafts are as right as they are meant to be, also when the picks are sampled.
                if rate == 1 { #expect(statistics.guessesKept == statistics.guessesMade) }
                if rate == 0 { #expect(statistics.guessesKept == 0) }
            }
        }
    }

    /// The end token is each of the picks in turn: the first, a right guess, the one after all guesses were right.
    @Test(arguments: [0, 0.6, 1.0]) func theEndTokenAnywhereInARound(rate: Double) throws {
        for guessing in everyGuessing {
            for end in 0..<20 {
                for temperature: Float in [0, 1] {
                    let result = try Writing(temperature: temperature).compare(guessing, rate: rate) {
                        let model = MadeUpModel()
                        model.forced[MadeUpModel.prompt.count + end] = 0
                        return model
                    }
                    if rate == 1, case .fixed(let count) = guessing {
                        #expect(result.model.guessed(0, asPick: end) == isGuessed(end, count: count))
                    }
                }
            }
        }
    }

    @Test(arguments: [0, 0.6, 1.0]) func theLimitAndTheContextAnywhereInARound(rate: Double) throws {
        for guessing in everyGuessing {
            for size in 1..<20 {
                for temperature: Float in [0, 1] {
                    var writing = Writing(temperature: temperature)
                    writing.limit = size
                    try writing.compare(guessing, rate: rate)
                    writing.limit = 100
                    let full = try writing.compare(guessing, rate: rate) {
                        MadeUpModel(contextTokens: MadeUpModel.prompt.count + size)
                    }
                    #expect(full.statistics.end == .contextFull && full.statistics.writtenTokens == size + 1)
                }
            }
        }
    }

    @Test(arguments: [0, 0.6, 1.0]) func onTextStoppingAnywhereInARound(rate: Double) throws {
        for guessing in everyGuessing {
            for stop in 1..<20 {
                for temperature: Float in [0, 1] {
                    let writing = Writing(temperature: temperature, stopAfter: stop)
                    let result = try writing.compare(guessing, rate: rate)
                    if rate == 1, case .fixed(let count) = guessing, result.statistics.end == .stopped {
                        let last = result.statistics.writtenTokens - 1
                        let token = try writing.plain { MadeUpModel() }.truth[last]
                        #expect(result.model.guessed(token, asPick: last) == isGuessed(last, count: count))
                    }
                }
            }
        }
    }

    @Test func aDraftCutShortOrEmpty() throws {
        for seed in 0..<20 as Range<UInt64> {
            for guessing in everyGuessing {
                let result = try Writing(temperature: 1, seed: seed).compare(guessing, rate: 0.8, cuts: true)
                #expect(result.statistics.guessesMade <= result.model.drafts.reduce(0, +))
            }
        }
    }

    /// Rows, drafts and keeps, one by one. Limit 10: one token from the prompt, then rounds of 4, 4 and 1.
    @Test func allGuessesRight() throws {
        var writing = Writing()
        writing.limit = 10
        let result = try writing.compare(.fixed(3))
        #expect(result.model.stepRows == [5, 4, 4, 1])
        #expect(result.model.drafts == [3, 3])
        #expect(result.model.keeps.isEmpty)
        #expect(result.statistics.rounds == 3 && result.statistics.guessesMade == 6)
        #expect(result.statistics.guessesKept == 6)
    }

    @Test func allGuessesWrong() throws {
        var writing = Writing()
        writing.limit = 5
        let result = try writing.compare(.fixed(3), rate: 0)
        #expect(result.model.stepRows == [5, 4, 3, 2, 1])
        #expect(result.model.keeps == [1, 1, 1])
        #expect(result.statistics.rounds == 4 && result.statistics.guessesMade == 6)
        #expect(result.statistics.guessesKept == 0)
    }

    /// The end token as a right guess: the rows before it are kept, and it is not read.
    @Test func theEndTokenAsARightGuess() throws {
        let result = try Writing().compare(.fixed(5)) {
            let model = MadeUpModel()
            model.forced[MadeUpModel.prompt.count + 3] = 0
            return model
        }
        #expect(result.model.guessed(0, asPick: 3))
        #expect(result.model.stepRows == [5, 6])
        #expect(result.model.keeps == [3])
        #expect(result.statistics.writtenTokens == 3 && result.statistics.guessesKept == 2)
    }

    /// A round that ends the reply at a right guess says nothing wrong about the guess after it: it is not learnt from.
    @Test(arguments: [true, false]) func aRoundThatEndsTheReplyAtAGuessIsNotRecorded(byEndToken: Bool) throws {
        var writing = Writing()
        if !byEndToken { writing.stopAfter = 2 }
        let make = {
            let model = MadeUpModel()
            for i in 0..<8 { model.forced[MadeUpModel.prompt.count + i] = 1 }
            if byEndToken { model.forced[MadeUpModel.prompt.count + 1] = 0 }
            return model
        }
        let plain = try writing.plain(make)
        let model = make()
        model.truth = plain.truth
        model.stepCost = 10  // A round that costs nothing would be ignored anyway.
        let planner = try #require(try Guessing.planned.planner())
        #expect(try writing.run(model, planner).run == plain.run)
        #expect(model.guessed(plain.truth[1], asPick: 1))
        #expect(planner.next == GuessPlanner.start)  // Any round learnt from would have moved it: the first to 1.
    }

    /// The model allows fewer guesses, or a step holds fewer rows, than the planner may ask for.
    @Test func theModelsOwnBoundsHold() throws {
        let few = try Writing().compare(.fixed(7)) { MadeUpModel(maxGuesses: 2) }
        #expect(few.model.drafts.max() == 2)
        let narrow = try Writing().compare(.fixed(7)) { MadeUpModel(maxRows: 4) }
        #expect(narrow.model.drafts.max() == 3)
        let none = try Writing().compare(.fixed(7)) { MadeUpModel(maxGuesses: 0) }
        #expect(none.model.drafts.isEmpty && none.statistics.guessesMade == 0)
    }

    @Test func aModelThatCannotGuessWritesPlainly() throws {
        let model = MadeUpModel()
        model.canGuess = false
        let result = try Writing().run(model, try Guessing.fixed(4).planner())
        #expect(model.drafts.isEmpty && model.keeps.isEmpty && model.stepRows.dropFirst().allSatisfy { $0 == 1 })
        #expect(result.statistics.rounds == 0)
    }

    @Test(arguments: [true, false]) func anErrorInARoundComesOutAndTheNextReplyIsWhole(inDraft: Bool) throws {
        let writing = Writing(temperature: 1)
        let plain = try writing.plain { MadeUpModel() }
        let model = MadeUpModel()
        model.truth = plain.truth
        model.rate = 0.6
        if inDraft { model.failingDraft = 3 } else { model.failingStep = 4 }
        let planner = try Guessing.fixed(3).planner()
        #expect(throws: Broken.self) { try writing.run(model, planner) }
        #expect(try writing.run(model, planner).run == plain.run)
    }

    /// 中 (E4 B8 AD) and é (C3 A9) lie across the ends of rounds.
    @Test func aCharacterSplitAcrossRounds() throws {
        let script: [Int32] = [1, 6, 7, 8, 4, 5, 2, 0]
        for count in 0...7 {
            for rate in [0, 1.0] {
                let result = try Writing().compare(.fixed(count), rate: rate) {
                    let model = MadeUpModel()
                    for (i, token) in script.enumerated() { model.forced[MadeUpModel.prompt.count + i] = token }
                    return model
                }
                #expect(result.statistics.writtenTokens == 7)
            }
        }
        var writing = Writing()
        writing.limit = 3  // Half of 中 is left at the end.
        try writing.compare(.fixed(2)) {
            let model = MadeUpModel()
            for (i, token) in script.enumerated() { model.forced[MadeUpModel.prompt.count + i] = token }
            return model
        }
    }

    /// One planner over several replies: cheap right guesses, then dear wrong ones, then cheap right ones again.
    /// `onText` is slow: counted into a round, its time would make every guess look dear.
    @Test func thePlannerFollowsWhatGuessesAreWorth() throws {
        let planner = try #require(try Guessing.planned.planner())
        var writing = Writing(listening: 100)
        writing.limit = 3000
        let make = { MadeUpModel(contextTokens: 4000) }
        let plain = try writing.plain(make)
        func reply(rate: Double, draftCost: Double, rowCost: Double) throws -> Int {
            let model = make()
            model.truth = plain.truth
            model.rate = rate
            (model.draftCost, model.stepCost, model.rowCost) = (draftCost, 10, rowCost)
            #expect(try writing.run(model, planner).run == plain.run)
            return planner.current
        }
        #expect(try reply(rate: 1, draftCost: 0.1, rowCost: 0.2) == 7)
        #expect(try reply(rate: 0, draftCost: 3, rowCost: 3) == 0)
        #expect(try reply(rate: 1, draftCost: 0.1, rowCost: 0.2) == 7)
    }
}

struct GuessPlannerTests {
    @Test func offHasNoPlannerAndAFixedCountStays() throws {
        #expect(try Guessing.off.planner() == nil)
        #expect(try #require(try Guessing.planned.planner()).next == GuessPlanner.start)
        let fixed = try #require(try Guessing.fixed(4).planner())
        for i in 0..<200 {
            fixed.record(count: i % 2 == 0 ? 4 : 1, tokens: 1, milliseconds: 50)
            #expect(fixed.next == 4)
        }
    }

    @Test(arguments: [-1, 8]) func aCountOutsideZeroToSevenIsRefused(count: Int) {
        #expect(throws: ModelError.self) { try Guessing.fixed(count).planner() }
    }
}
