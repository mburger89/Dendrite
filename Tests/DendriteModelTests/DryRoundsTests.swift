import Testing
@testable import DendriteModel

struct DryRoundsTests {
    /// A prompt of 40 different tokens, and a reply that says them again: after the first two everything is a copy.
    @Test func aRepeatedPromptIsWrittenInFewRounds() throws {
        let prompt: [Int32] = Array(0..<40)
        let given: [Int32] = Array(0..<40)
        let rounds = try dryRounds(prompt: prompt, given: given, copies: CopyPlanner())
        #expect(rounds.map(\.guesses) == [0, 15, 15, 5])
        #expect(rounds.map(\.kept) == [0, 15, 15, 5])
    }

    @Test func withoutAnythingToCopyEveryRoundIsOneRow() throws {
        let rounds = try dryRounds(prompt: [1, 2, 3], given: [4, 5, 6, 7], copies: CopyPlanner())
        #expect(rounds.count == 3 && rounds.allSatisfy { $0.guesses == 0 })
    }

    /// The engines keep at most 63 guesses a round, whatever a source offers.
    @Test func aRoundNeverHasMoreThanSixtyThreeGuesses() throws {
        let prompt: [Int32] = Array(0..<400)
        let rounds = try dryRounds(prompt: prompt, given: prompt, copies: Copying.fixed(match: 3, most: 400).source())
        #expect(rounds.map(\.guesses).max() == 63)
    }
}
