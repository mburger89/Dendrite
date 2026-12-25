import Testing
@testable import dendrite_check

@Suite struct GuessTests {
    @Test func theShareOfADepthAsksForEveryGuessUpToIt() {
        #expect(shares([2, 0, 1, 2], depths: 3) == [0.75, 0.5, 0])
    }

    /// A round writes the right guesses and one more, and the next starts after them.
    @Test func roundsFollowOneAnother() {
        // Depth 2: starts 0, 3, 4 write 3, 1 and 3 tokens. Depth 1: starts 0, 2, 3, 4 write 2, 1, 1 and 2.
        #expect(tokensPerRound([[2, 0, 0, 0, 2, 0]], depth: 2) == 7.0 / 3)
        #expect(tokensPerRound([[2, 0, 0, 0, 2, 0]], depth: 1) == 1.5)
    }

    /// Time per token over several texts is all the time over all the tokens, so tokens per round are all the tokens over
    /// all the rounds; a mean of each text's figure counts the good texts too high.
    @Test func severalTextsArePooledByTheirRounds() {
        // A: 6 positions, always 2 right. B: 2 positions, 1 right then none.
        let texts = [[2, 2, 2, 2, 2, 2], [1, 0]]
        // In turn, depth 1: A writes 6 tokens in 3 rounds, B 2 in 1. Depth 2: A 6 in 2, B 2 in 1.
        #expect(tokensPerRound(texts, depth: 1) == 8.0 / 4)
        #expect(tokensPerRound(texts, depth: 2) == 8.0 / 3)
        // 1 + sum: A is 2 and 3, B is 1.5 at both depths. Each text's rounds are its tokens over its own figure:
        // depth 1: 6/2 + 2/1.5 = 13/3; depth 2: 6/3 + 2/1.5 = 10/3.
        let expected = expectedTokens(texts, depths: 2)
        #expect(abs(expected[0] - 24.0 / 13) < 1e-12)
        #expect(abs(expected[1] - 2.4) < 1e-12)
        // One text alone is still 1 + its own sum.
        #expect(expectedTokens([[1, 0]], depths: 2) == [1.5, 1.5])
    }
}

@Suite struct VocabularyTests {
    @Test func theBestTokenIsTakenFromTheAllowedOnesOnly() {
        let scores: [Float] = [1, 9, 3, 7, 7]
        #expect(scores.withUnsafeBufferPointer { bestToken($0, allowed: nil) } == 1)
        #expect(scores.withUnsafeBufferPointer { bestToken($0, allowed: [0, 2, 4, 3]) } == 3)
        #expect(scores.withUnsafeBufferPointer { bestToken($0, allowed: [0, 2]) } == 2)
    }

    @Test func aListByTokenizerOrderKeepsTheSpecialTokensAndItsSize() {
        #expect(firstTokens(5, special: [8, 9]) == [0, 1, 2, 8, 9])
        #expect(firstTokens(4, special: [1]) == [0, 1, 2, 3])
    }

    /// The most counted first; a list the corpus cannot fill goes on in tokenizer order.
    @Test func aCountedListTakesTheMostFrequentAndFillsUpInOrder() {
        #expect(countedTokens(5, counts: [0, 0, 0, 2, 0, 7, 1], always: [6]) == [0, 3, 5, 6, 1].sorted())
        #expect(countedTokens(3, counts: [0, 0, 0, 2, 0, 7, 1], always: [0]) == [0, 3, 5])
    }

    @Test func aWrittenTokenCostsTheRoundOverTheTokensItGives() {
        // Depth 1: a check of 2 rows and one guess of 5 ms, for 1.5 tokens.
        #expect(costPerToken(checks: [100, 130], guess: 5, tokens: [1.5]) == [90])
        // Reading the kept tokens comes once a round, at every depth.
        #expect(costPerToken(checks: [100, 130, 140], guess: 5, reading: 3, tokens: [1.5, 2]) == [92, 76.5])
    }

    @Test func aGuessWithASmallerTableSavesPartOfTheOutput() {
        #expect(guessCost(guess: 9, output: 7, rows: 100, of: 100) == 9)
        #expect(guessCost(guess: 9, output: 7, rows: 25, of: 100) == 3.75)
    }
}
