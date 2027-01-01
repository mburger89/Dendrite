/// The rounds of a followed reply, without a model: what a source guesses and how much of it is right depends on the
/// text alone, so the copying of two settings can be compared before either is timed. Only the counts mean anything.
/// The end of the reply is that of `given`.
public func dryRounds(prompt: [Int32], given: [Int32], copies: (any CopySource)?) throws -> [RoundTime] {
    try FollowingWriter(guessing: false, copies: copies)
        .write(TextOnlyModel(), prompt: prompt, settings: SamplerSettings(temperature: 0), limit: given.count,
               given: given, bytes: { _ in [] }, endOfText: []).rounds
}

/// Scores nothing: every pick is replaced by the given text's token.
private final class TextOnlyModel: SteppedModel {
    struct Step: ScoredStep {
        let topTokens: [Int32]
        func scores(row: Int) -> UnsafeBufferPointer<Float> { UnsafeBufferPointer(start: nil, count: 0) }
    }

    /// As the engines have them in the copying comparison.
    let maxRows = 512, contextTokens = 8192, maxGuesses = 63
    let canGuess = false
    private(set) var position = 0

    func reset() { position = 0 }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        position += tokens.count
        return Step(topTokens: [Int32](repeating: 0, count: tokens.count))
    }

    func draft(after token: Int32, count: Int) throws -> [Int32] { [] }

    func keep(_ accepted: Int) throws {}
}
