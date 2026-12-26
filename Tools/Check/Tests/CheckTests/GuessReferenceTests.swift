import Foundation
import Testing
@testable import dendrite_check

/// Writes down what it was asked, and guesses ten times the token it was given plus the position.
private final class FakeLayer: DraftingLayer {
    var calls: [String] = []

    func follow(_ range: Range<Int>) { calls.append("follow \(range.lowerBound)..<\(range.upperBound)") }

    func guess(_ token: Int, state: [Float]?, at position: Int) -> LayerGuess {
        calls.append("guess \(token) at \(position), \(state.map { "state \($0[0])" } ?? "the text's state")")
        let first = token * 10 + position
        return LayerGuess(best: [Scored(id: first, score: 3), Scored(id: first + 1, score: 1)], state: [Float(position)])
    }

    func forget(from position: Int) { calls.append("forget from \(position)") }
}

@Suite struct GuessReferenceTests {
    @Test func positionsAreTheFirstTwoEveryEighthAndTheLast() {
        #expect(guessPositions(20) == [0, 1, 8, 16, 19])
        // Nothing twice when the last is one of them.
        #expect(guessPositions(17) == [0, 1, 8, 16])
        #expect(guessPositions(1) == [0])
    }

    @Test func aChainFeedsItsOwnGuessAndStateAndIsForgotten() throws {
        let layer = FakeLayer()
        let text = try guessChains(layer, name: "code", tokens: [7, 8, 9, 5], positions: [0, 1, 3], depth: 2)
        #expect(layer.calls == [
            "guess 7 at 0, the text's state", "guess 70 at 1, state 0.0", "forget from 0",
            "follow 0..<1", "guess 8 at 1, the text's state", "guess 81 at 2, state 1.0", "forget from 1",
            "follow 1..<3", "guess 5 at 3, the text's state", "guess 53 at 4, state 3.0", "forget from 3",
        ])
        #expect(text.positions == [0, 1, 3])
        #expect(text.guesses == [[70, 701], [81, 812], [53, 534]])
        #expect(text.second == [[71, 702], [82, 813], [54, 535]])
        #expect(text.best == [[3, 3], [3, 3], [3, 3]])
        #expect(text.gap == [[2, 2], [2, 2], [2, 2]])
    }

    /// Both steps of llama.cpp, the model's reading and the layer's following, are cut up the same way.
    @Test func aRangeIsTakenAtOnceOrATokenAtATime() {
        #expect(pieces(3..<6, rows: nil) == [3..<6])
        #expect(pieces(3..<6, rows: 1) == [3..<4, 4..<5, 5..<6])
        #expect(pieces(2..<2, rows: 1).isEmpty)
    }

    /// The file says when it was made one token at a time; one made as before has not gained a field.
    @Test func theFileSaysThatItWasMadeOneTokenAtATime() throws {
        func written(_ rows: Int?) throws -> String {
            let file = GuessFile(depth: 4, model: nil, rows: rows, texts: [])
            return String(decoding: try JSONEncoder().encode(file), as: UTF8.self)
        }
        #expect(try written(1).contains("\"rows\":1"))
        #expect(try !written(nil).contains("rows"))
    }

    /// `accept` lets the layer follow one token at a time, so the check of the tool against it does too.
    @Test func inTurnEveryTokenIsFollowedByItself() throws {
        let layer = FakeLayer()
        let first = try guessInTurn(layer, tokens: [7, 8, 9], positions: [0, 2])
        #expect(layer.calls == [
            "guess 7 at 0, the text's state", "forget from 0", "follow 0..<1", "follow 1..<2",
            "guess 9 at 2, the text's state", "forget from 2", "follow 2..<3",
        ])
        #expect(first.map { $0[0].id } == [70, 92])
    }
}
