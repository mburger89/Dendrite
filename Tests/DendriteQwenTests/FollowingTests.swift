import Foundation
import Testing
import DendriteGGUF
import DendriteMetal
@testable import DendriteQwen

/// A model whose own pick is always token 9, and whose guesses are what `guesses` says for the place they are for.
/// Following a given text must keep a guess that is the given text's, whatever the model itself would have picked.
private final class StubbornModel: SteppedModel {
    struct Step: ScoredStep {
        let topTokens: [Int32]
        func scores(row: Int) -> UnsafeBufferPointer<Float> { UnsafeBufferPointer(start: nil, count: 0) }
    }

    let maxRows = 8, contextTokens = 100, maxGuesses = 7
    let canGuess = true
    private(set) var position = 0
    /// The guess for the token at this place of the reply, counted from 0.
    let guesses: [Int32]
    private(set) var settled: [[Int32]] = []
    private var rows: [Int32] = []
    private let promptTokens = 2
    /// The time this model's work has taken: each step a millisecond, whatever its rows, and nothing else any.
    private(set) var time = ContinuousClock().now

    init(guesses: [Int32]) { self.guesses = guesses }

    func reset() { position = 0 }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        time += .milliseconds(1)
        position += tokens.count
        rows = tokens
        let scored = switch scores {
        case .none: 0
        case .last: 1
        case .all: tokens.count
        }
        return Step(topTokens: [Int32](repeating: 9, count: scored))
    }

    func draft(after token: Int32, count: Int) throws -> [Int32] {
        // `token` is the reply's token number position - 2.
        let next = position - promptTokens + 1
        return Array(guesses.dropFirst(next).prefix(count))
    }

    func keep(_ accepted: Int) throws {
        position -= rows.count - accepted
        rows.removeLast(rows.count - accepted)
    }

    func settle() throws { settled.append(rows) }
}

/// A clock that goes on a millisecond each time it is read, for a model that keeps no time of its own.
private func countingClock() -> () -> ContinuousClock.Instant {
    var time = ContinuousClock().now
    return {
        time += .milliseconds(1)
        return time
    }
}

private let small = TinyModel(seed: 5, guessing: true)

/// Following a given text, which is how both engines of the speed comparison are made to do the same work.
@Suite(.serialized) struct FollowingTests {
    private let greedy = SamplerSettings(temperature: 0)
    private let sampled = SamplerSettings(temperature: 0.8, topK: 20, topP: 0.9, minP: 0, seed: 3)

    private func write(_ writer: FollowingWriter, _ model: some SteppedModel, prompt: [Int32],
                       settings: SamplerSettings, given: [Int32]?, limit: Int = 24,
                       endOfText: Set<Int32> = []) throws -> FollowedReply {
        // Never the machine's time: the planner would take other counts from one run to the next, and a busy machine
        // could keep it below a count a test expects.
        if let model = model as? StubbornModel { writer.now = { model.time } } else { writer.now = countingClock() }
        return try writer.write(model, prompt: prompt, settings: settings, limit: limit, given: given,
                                bytes: { _ in [97] }, endOfText: endOfText)
    }

    @Test func aRightGuessIsOneOfTheGivenTextNotOfTheModel() throws {
        let given: [Int32] = [1, 2, 3, 4, 5, 6]
        let model = StubbornModel(guesses: given)
        let reply = try write(FollowingWriter(guessing: true), model, prompt: [7, 8], settings: greedy, given: given)
        #expect(reply.tokens == given)
        // Every pick but the first of a right guess is the model's own, and none of them was taken.
        #expect(reply.differing == given.count)
        #expect(reply.statistics.guessesMade > 0 && reply.statistics.guessesKept == reply.statistics.guessesMade)
        #expect(reply.rounds.reduce(0) { $0 + $1.kept + 1 } + 1 == given.count)
        // The prompt, then the rows of every round, which are all of the text but its last token.
        #expect(model.settled.first == [7, 8])
        #expect(model.settled.dropFirst().flatMap { $0 } == Array(given.dropLast()))
    }

    @Test func aWrongGuessLeavesOnlyTheGivenTokensInTheModel() throws {
        let given: [Int32] = [1, 2, 3, 4, 5, 6]
        let model = StubbornModel(guesses: [1, 2, 3, 40, 41, 42])
        let reply = try write(FollowingWriter(guessing: true), model, prompt: [7, 8], settings: greedy, given: given)
        #expect(reply.tokens == given)
        #expect(reply.statistics.guessesKept < reply.statistics.guessesMade)
        #expect(model.settled.dropFirst().flatMap { $0 } == Array(given.dropLast()))
    }

    @Test func theGivenTextsEndTokenEndsTheReply() throws {
        let reply = try write(FollowingWriter(guessing: true), StubbornModel(guesses: [1, 2, 0]), prompt: [7, 8],
                              settings: greedy, given: [1, 2, 0], endOfText: [0])
        #expect(reply.tokens == [1, 2, 0] && reply.statistics.end == .endOfText)
    }

    @Test(arguments: [false, true]) func followingItsOwnPlainTextKeepsIt(isSampled: Bool) throws {
        let settings = isSampled ? sampled : greedy
        let file = try small.open()
        let model = try QwenModel(gpu: GPU(), file: file, contextTokens: 128, maxRows: 16, guessing: .full)
        let prompt: [Int32] = [3, 1, 4, 1, 5]
        let plain = try write(FollowingWriter(guessing: false), model, prompt: prompt, settings: settings, given: nil)
        #expect(plain.tokens.count == 24 && plain.differing == 0 && plain.rounds.isEmpty)
        let followed = try write(FollowingWriter(guessing: true), model, prompt: prompt, settings: settings,
                                 given: plain.tokens)
        #expect(followed.tokens == plain.tokens && followed.differing == 0)
        #expect(followed.statistics.rounds > 0)
    }

    @Test func followingAnotherTextGoesOnWithThatText() throws {
        let file = try small.open()
        let gpu = try GPU()
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 128, maxRows: 16, guessing: .full)
        let other = try QwenModel(gpu: gpu, file: file, contextTokens: 128, maxRows: 16, guessing: .full)
        let prompt: [Int32] = [3, 1, 4, 1, 5]
        let given: [Int32] = (0..<24).map { Int32(($0 * 11 + 2) % small.tokenCount) }
        let reply = try write(FollowingWriter(guessing: true), model, prompt: prompt, settings: greedy, given: given)
        #expect(reply.tokens == given && reply.differing > 0)
        // What the model has read is the prompt and the given text but its last token: its next step says so.
        _ = try other.step(prompt, scores: .none)
        for token in given.dropLast() { _ = try other.step([token], scores: .none) }
        #expect(model.position == other.position)
        let ours = try model.step([given[23]], scores: .last), theirs = try other.step([given[23]], scores: .last)
        #expect(ours.topTokens == theirs.topTokens)
    }

    /// Rounds that cost the same whatever their size take the planner to the most it may ask for, and no further.
    @Test(arguments: [0, 1, 4, 7]) func aWriterAsksForAsManyGuessesAsItMayAndNoMore(atMost: Int) throws {
        let given = [Int32](repeating: 1, count: 80)
        let writer = FollowingWriter(guessing: true, atMost: atMost)
        let reply = try write(writer, StubbornModel(guesses: given), prompt: [7, 8], settings: greedy, given: given,
                              limit: 80)
        #expect(reply.rounds.map(\.guesses).max() == atMost)
    }
}
