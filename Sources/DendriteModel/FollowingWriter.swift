/// A reply as the speed comparison measures it.
public struct FollowedReply: Sendable {
    /// Every picked token, an end-of-text token among them. With a given text, its tokens.
    public var tokens: [Int32] = []
    /// The picks of the engine's own that were not the given text's token.
    public var differing = 0
    public var rounds: [RoundTime] = []
    public var statistics: WriteStatistics
}

/// The writing loop of `TextGenerator` for measuring an engine, ours or another, beside a second one. With a given text
/// the reply follows it: the engine drafts, checks and picks as always, but a guess is kept when it is the given text's
/// next token, and the given token is what goes on. So two engines do the same work, whatever each would have picked.
/// One object holds one planner, which so lasts over all the replies it writes.
public final class FollowingWriter {
    private let planner: GuessPlanner?
    private let copies: (any CopySource)?

    /// What a round's cost is measured with. A test puts in a clock of its own, so that what the planner does, and with
    /// it the steps, does not depend on how busy the machine is.
    var now: () -> SuspendingClock.Instant = { SuspendingClock().now }

    /// `copies` are used where the model's own guesses are not: without `guessing`, or for a model that cannot guess.
    /// Following a text, the source is handed that text's tokens.
    public init(guessing: Bool, atMost: Int = 7, copies: (any CopySource)? = nil) {
        planner = guessing ? GuessPlanner(most: atMost) : nil
        self.copies = copies
    }

    /// As `TextGenerator.write`, with at most `limit` tokens, or as many as `given` holds.
    public func write(_ model: some SteppedModel, prompt: [Int32], settings: SamplerSettings, limit: Int,
                      given: [Int32]?, bytes: (Int32) -> [UInt8], endOfText: Set<Int32>) throws -> FollowedReply {
        var tokens: [Int32] = [], rounds: [RoundTime] = []
        var differing = 0
        let statistics = try writeText(model, bytes: bytes, endOfText: endOfText, prompt: prompt, settings: settings,
                                       limit: limit, planner: planner, copies: copies, now: now, onToken: { tokens.append($0) },
                                       onTime: { rounds.append($0) }, given: given,
                                       onDiffer: { differing += 1 }) { _ in true }
        return FollowedReply(tokens: tokens, differing: differing, rounds: rounds, statistics: statistics)
    }
}
