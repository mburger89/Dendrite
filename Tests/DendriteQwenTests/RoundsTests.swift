import Foundation
import Testing
@testable import DendriteModel
@testable import DendriteQwen
@testable import dendrite_proof

/// `dendrite-proof rounds` and `guesses` without the model: the judging of a first difference, and the reading again of a
/// place in a reply.

/// Stands in for the model with guessing: the scores after a token depend on its place only, the best score of a row is
/// mostly the sampler's pick, and every fifth guess is wrong. It writes down what it was asked.
private final class GuessingModel: SteppedModel, ReplayedModel {
    static let vocabulary = 32

    struct Step: ScoredStep, ReplayStep {
        let topTokens: [Int32]
        let rows: [ContiguousArray<Float>]

        func scores(row: Int) -> UnsafeBufferPointer<Float> {
            rows[row].withUnsafeBufferPointer { $0 }  // The array lives as long as the step.
        }
    }

    let maxRows = 4, maxGuesses = 7, contextTokens = 500
    let canGuess = true
    private var read: [Int32] = []
    private(set) var calls: [String] = []
    /// What was asked before each reset.
    private(set) var earlier: [[String]] = []
    var position: Int { read.count }

    static func best(_ place: Int) -> Int32 { Int32(place * 7 % 31) }

    func reset() {
        earlier.append(calls)
        read = []
        calls = []
    }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        calls.append("step \(tokens)")
        read += tokens
        let scored = switch scores {
        case .none: 0
        case .last: 1
        case .all: tokens.count
        }
        let rows = (read.count - scored..<read.count).map { place in
            ContiguousArray((0..<Self.vocabulary).map { token in
                Int32(token) == Self.best(place) ? 6 : Float((place * 31 + token * 17) % 11) / 10
            })
        }
        return Step(topTokens: (read.count - scored..<read.count).map(Self.best), rows: rows)
    }

    func draft(after token: Int32, count: Int) throws -> [Int32] {
        calls.append("draft \(token) \(count)")
        return (0..<count).map { i in (read.count + i) % 5 == 0 ? 31 : Self.best(read.count + i) }
    }

    func keep(_ accepted: Int) throws {
        calls.append("keep \(accepted)")
        let rows = lastRows
        read.removeLast(rows - accepted)
    }

    /// The rows of the last step, from what was written down.
    private var lastRows: Int {
        let step = calls.last { $0.hasPrefix("step") } ?? ""
        return step.split(separator: ",").count
    }
}

@Suite struct RoundsReplayTests {
    private let prompt: [Int32] = (1...10).map { $0 }

    /// The place rebuilt is only worth something if the model is asked just what the writing loop asked it.
    @Test(arguments: [Float(0), 1])
    func readingAgainAsksTheModelWhatTheLoopAsked(temperature: Float) throws {
        let model = GuessingModel()
        let settings = SamplerSettings(temperature: temperature, topK: 0, topP: 1, minP: 0, seed: 5)
        var tokens: [Int32] = [], rounds: [[Int32]] = []
        let statistics = try writeText(model, bytes: { _ in [97] }, endOfText: [], prompt: prompt, settings: settings,
                                       limit: 60, planner: GuessPlanner(fixed: 3), onToken: { tokens.append($0) },
                                       onRound: { rounds.append($0) }) { _ in true }
        #expect(tokens.count == 60)
        #expect(rounds.count == statistics.rounds)
        #expect(statistics.guessesKept > 10 && statistics.guessesKept < statistics.guessesMade)
        let asked = model.calls
        #expect(asked.contains { $0.hasPrefix("keep") } && asked.contains { $0.hasPrefix("draft") })
        for place in [0, 1, 7, 30, 59] {
            let again = try #require(try replay(model, prompt: prompt, settings: settings, tokens: tokens,
                                                rounds: rounds, at: place))
            #expect(again.reproduced)
            #expect(again.pick == tokens[place], "place \(place)")
            #expect(Array(asked.prefix(model.calls.count)) == model.calls, "place \(place)")
            // As plain writing reads it: one token to a step.
            let plain = try #require(try replay(model, prompt: prompt, settings: settings, tokens: tokens,
                                                rounds: tokens.prefix(place).map { [$0] }, at: place))
            #expect(plain.reproduced && plain.pick == tokens[place] && plain.scores == again.scores, "place \(place)")
        }
    }

    /// The place is judged from two readings: plain writing's, one token to a step, and the guessed reply's, by its
    /// rounds, for a greedy reply as for a sampled one.
    @Test(arguments: [Float(0), 1])
    func judgingReadsPlainByTokensAndTheGuessedReplyByItsRounds(temperature: Float) throws {
        let model = GuessingModel()
        let settings = SamplerSettings(temperature: temperature, topK: 0, topP: 1, minP: 0, seed: 5)
        var tokens: [Int32] = [], rounds: [[Int32]] = []
        _ = try writeText(model, bytes: { _ in [97] }, endOfText: [], prompt: prompt, settings: settings, limit: 20,
                          planner: GuessPlanner(fixed: 3), onToken: { tokens.append($0) },
                          onRound: { rounds.append($0) }) { _ in true }
        let loop = model.calls
        var guessed = tokens
        guessed[12] = 30
        let verdict = try judgePlace(model, prompt: prompt, settings: settings, plain: tokens, guessed: guessed,
                                     rounds: rounds, at: 12)
        // Token 30 is nothing the made-up model would write, so reading the guessed reply again cannot give it.
        #expect(!verdict.passed)
        let plain = try #require(model.earlier.last), again = model.calls
        #expect(plain == ["step \(prompt[0..<4])", "step \(prompt[4..<8])", "step \(prompt[8...])"]
            + tokens.prefix(12).map { "step [\($0)]" })
        #expect(Array(loop.prefix(again.count)) == again && again.contains { $0.hasPrefix("draft") })
    }

    @Test func aPlaceThatOneReplyDoesNotReachFails() throws {
        let verdict = try judgePlace(GuessingModel(), prompt: prompt, settings: SamplerSettings(temperature: 0),
                                     plain: [1, 2], guessed: [1], rounds: [], at: 1)
        #expect(!verdict.passed)
    }

    @Test func aTokenTheModelWouldNotHaveWrittenIsToldOf() throws {
        let model = GuessingModel()
        let settings = SamplerSettings(temperature: 0)
        let tokens = [GuessingModel.best(9), 30, GuessingModel.best(11)]
        let again = try #require(try replay(model, prompt: prompt, settings: settings, tokens: tokens,
                                            rounds: tokens.map { [$0] }, at: 2))
        #expect(!again.reproduced)
    }
}

@Suite struct RoundsJudgingTests {
    /// Token 1 scores best with 10, token 2 is `gap` behind, token 0 far behind.
    private static func row(gap: Float, third: Float = 1) -> [Float] { [third, 10, 10 - gap, 0] }

    private static func replayed(_ scores: [Float], _ pick: Int32) -> Replayed {
        Replayed(scores: scores, pick: pick, reproduced: true)
    }

    @Test func theFirstDifferenceIsFoundAlsoWhenOneReplyIsShorter() {
        #expect(firstDifference([1, 2, 3], [1, 2, 3]) == nil)
        #expect(firstDifference([1, 2, 3], [1, 9, 3]) == 1)
        #expect(firstDifference([1, 2, 3], [1, 2]) == 2)
    }

    @Test func greedyPassesOnlyOurSecondTokenWithinAThousandth() {
        // The best is 10, so the limit is a gap of 0.01. The round's own rows have ours ahead.
        func passes(_ ours: Int32, gap: Float) -> Bool {
            judgeGreedyPlace(plain: Self.replayed(Self.row(gap: gap), 1), round: Self.replayed(Self.row(gap: gap), ours),
                             plainToken: 1, ourToken: ours).passed
        }
        #expect(passes(2, gap: 0.009))
        #expect(!passes(2, gap: 0.011))
        #expect(!passes(0, gap: 0.001))
    }

    @Test func greedyNeedsBothPlacesToBeRebuiltAndCloseRows() {
        let row = Self.row(gap: 0.001)
        let good = Self.replayed(row, 1), ours = Self.replayed(row, 2)
        func passes(_ plain: Replayed, _ round: Replayed) -> Bool {
            judgeGreedyPlace(plain: plain, round: round, plainToken: 1, ourToken: 2).passed
        }
        #expect(passes(good, ours))
        #expect(!passes(Replayed(scores: row, pick: 1, reproduced: false), ours))
        #expect(!passes(Self.replayed(row, 2), ours))
        #expect(!passes(good, Replayed(scores: row, pick: 2, reproduced: false)))
        #expect(!passes(good, good))
        #expect(!passes(good, Self.replayed(Self.row(gap: 0.001, third: 1.2), 2)))
    }

    @Test func sampledPassesWhenBothPicksComeBackFromRowsThatAreClose() {
        let verdict = judgeSampledPlace(plain: Self.replayed(Self.row(gap: 1), 1), round: Self.replayed(Self.row(gap: 1.009), 2),
                                        plainToken: 1, ourToken: 2)
        #expect(verdict.passed, "\(verdict.text)")
    }

    @Test func sampledFailsForRowsThatAreFarApart() {
        #expect(!judgeSampledPlace(plain: Self.replayed(Self.row(gap: 1), 1), round: Self.replayed(Self.row(gap: 1.011), 2),
                                   plainToken: 1, ourToken: 2).passed)
    }

    @Test func sampledFailsWhenEitherPickDoesNotComeBack() {
        let row = Self.row(gap: 1)
        let good = Self.replayed(row, 1), ours = Self.replayed(row, 2)
        #expect(!judgeSampledPlace(plain: good, round: good, plainToken: 1, ourToken: 2).passed)
        #expect(!judgeSampledPlace(plain: ours, round: ours, plainToken: 1, ourToken: 2).passed)
        let lost = Replayed(scores: row, pick: 2, reproduced: false)
        #expect(!judgeSampledPlace(plain: good, round: lost, plainToken: 1, ourToken: 2).passed)
        let strayed = Replayed(scores: row, pick: 1, reproduced: false)
        #expect(!judgeSampledPlace(plain: strayed, round: ours, plainToken: 1, ourToken: 2).passed)
    }

    @Test func theRowsAreComparedOverTheTokensSamplingCanTake() {
        // Twenty tokens near the top; a change far below them is not looked at.
        var a = (0..<40).map { Float(100 - $0) }, b = a
        b[39] = -500
        #expect(rowDistance(a, b) == 0)
        b = a
        b[19] += 0.5
        #expect(abs(rowDistance(a, b) - 0.005) < 1e-6)
        // A token only the second row ranks among its twenty counts too.
        a[30] = 0
        b = a
        b[30] = 101
        #expect(rowDistance(a, b) > 0.9)
    }
}

@Suite struct GuessWalkTests {
    @Test func everyPositionIsDraftedAfterJustTheTokensBeforeIt() {
        var calls: [String] = []
        let guesses = draftedChains("code", tokens: [5, 6, 7, 8], positions: [0, 1, 3], depth: 4,
                                        read: { calls.append("read \($0)") },
                                        draft: { calls.append("draft \($0) \($1)"); return [$0 + 1] })
        #expect(calls == ["draft 5 4", "read [5]", "draft 6 4", "read [6, 7]", "draft 8 4"])
        #expect(guesses.map(\.position) == [0, 1, 3])
        #expect(guesses.map(\.guesses) == [[6], [7], [9]])
        #expect(guesses.allSatisfy { $0.text == "code" })
    }
}

@Suite struct RoundsRunTests {
    private static func reply(passed: Bool = true, short: Bool = false, tokens: Int = 200, ended: Bool = false,
                              made: Int = 100, kept: Int = 50) -> ReplyResult {
        ReplyResult(name: "one", short: short, passed: passed, tokens: tokens, endedByItself: ended, made: made, kept: kept)
    }

    @Test func aRunWithGuessesAndNoUnexplainedDifferencePasses() throws {
        try requireRoundsPass([Self.reply(), Self.reply(short: true, tokens: 30, ended: true),
                               Self.reply(short: true, tokens: 200)])
        // A reply of a few tokens may end before anything is guessed.
        try requireRoundsPass([Self.reply(), Self.reply(tokens: 8, made: 0, kept: 0)])
    }

    @Test func aReplyThatDiffersFailsTheRun() {
        #expect(throws: ProofFailure.self) { try requireRoundsPass([Self.reply(), Self.reply(passed: false)]) }
    }

    @Test func aRunThatGuessedNothingFails() {
        #expect(throws: ProofFailure.self) { try requireRoundsPass([Self.reply(), Self.reply(tokens: 9, made: 0, kept: 0)]) }
        #expect(throws: ProofFailure.self) { try requireRoundsPass([Self.reply(kept: 0), Self.reply(kept: 0)]) }
        #expect(throws: ProofFailure.self) { try requireRoundsPass([]) }
    }

    @Test func theShortPromptsHaveToEndOneReplyByItself() {
        #expect(throws: ProofFailure.self) { try requireRoundsPass([Self.reply(), Self.reply(short: true)]) }
    }

    @Test func noPromptsAreRefused() throws {
        #expect(try chosenPrompts(nil, of: 3) == [0, 1, 2])
        #expect(try chosenPrompts("2,0", of: 3) == [2, 0])
        for text in ["", ",", "3", "a"] {
            #expect(throws: ProofFailure.self) { try chosenPrompts(text, of: 3) }
        }
    }

    @Test func equalRepliesAlsoEndTheSameWay() {
        func ended(_ end: WriteStatistics.End, _ written: Int) -> WriteStatistics {
            WriteStatistics(end: end, promptTokens: 5, writtenTokens: written, readSeconds: 0, writeSeconds: 0)
        }
        #expect(endingDifference(ended(.limit, 200), ended(.limit, 200)) == nil)
        #expect(endingDifference(ended(.limit, 200), ended(.endOfText, 200)) != nil)
        #expect(endingDifference(ended(.limit, 200), ended(.limit, 199)) != nil)
    }

    @Test func anEndThatWasGuessedRightIsSeen() {
        // The last round read token 4 and the guesses 5, 0 and 9; 0 ends a reply.
        let rounds: [[Int32]] = [[1, 2], [4, 5, 0, 9]]
        #expect(endWasGuessed(tokens: [3, 4, 5, 0], rounds: rounds, endOfText: [0]))
        // The second guess was wrong, so the end came from the model.
        #expect(!endWasGuessed(tokens: [3, 4, 6, 0], rounds: rounds, endOfText: [0]))
        #expect(!endWasGuessed(tokens: [3, 4, 5, 7], rounds: rounds, endOfText: [0]))
        #expect(!endWasGuessed(tokens: [0], rounds: [], endOfText: [0]))
    }
}
