import DendriteTestSupport
import Testing
import DendriteGGUF
import DendriteMetal
@testable import DendriteModel
import DendriteQwen

/// A clock that goes on a millisecond each time it is read, for a model that keeps no time of its own.
private func countingClock() -> () -> SuspendingClock.Instant {
    var time = SuspendingClock().now
    return {
        time += .milliseconds(1)
        return time
    }
}

private let small = TinyModel(seed: 5, guessing: true)

/// `FollowingTests` with the model's own code on the narrow made-up file.
@Suite(.serialized) struct FollowingModelTests {
    private let greedy = SamplerSettings(temperature: 0)
    private let sampled = SamplerSettings(temperature: 0.8, topK: 20, topP: 0.9, minP: 0, seed: 3)

    private func write(_ writer: FollowingWriter, _ model: some SteppedModel, prompt: [Int32],
                       settings: SamplerSettings, given: [Int32]?) throws -> FollowedReply {
        // Never the machine's time: the planner would take other counts from one run to the next.
        writer.now = countingClock()
        return try writer.write(model, prompt: prompt, settings: settings, limit: 24, given: given,
                                bytes: { _ in [97] }, endOfText: [])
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
}
