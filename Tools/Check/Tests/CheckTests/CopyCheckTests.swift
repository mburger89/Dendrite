import DendriteSpeed
import Testing
@testable import dendrite_check

@Suite struct CopyCheckTests {
    @Test func theGapIsAPartOfThePickedScore() {
        let scores: [Float] = [8, 10, 9.995]
        scores.withUnsafeBufferPointer {
            #expect(scoreGap($0, picked: 1, token: 0) == 0.2)
            #expect(scoreGap($0, picked: 1, token: 2) < nearTieGap)
        }
    }

    @Test func theCopyingArmNeedsAMethodAndOnlyItTakesOne() {
        #expect(throws: CheckError.self) {
            try guessSpeed(modelPath: "", texts: "", arm: .copy, mode: .greedy, turn: 1, quick: true, prompts: nil)
        }
        #expect(throws: CheckError.self) {
            try guessSpeed(modelPath: "", texts: "", arm: .plain, mode: .greedy, turn: 1, quick: true, prompts: nil,
                           copying: .mod(match: 24, most: 64, least: 48))
        }
        #expect(throws: CheckError.self) {
            _ = try followed(texts: "", arm: .copy, mode: .sampled, copyPrompts: "")
        }
    }
}

@Suite struct PlainFileCommandTests {
    /// The arms `copy` and `plain` load no guessing layer, so the comparison opens every file; `guess` and `four` are
    /// refused for a file without one when it is opened.
    @Test func theComparisonsCommandsDoNotNeedADeltaNet() {
        #expect(!deltaNetCommands.contains("guess-speed") && !deltaNetCommands.contains("guess-texts"))
    }
}
