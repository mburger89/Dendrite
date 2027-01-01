import Foundation
import Testing
@testable import dendrite_check

private func setup(context: Int = 9216, bytes: Int = 100, flash: [String] = ["on"]) -> How {
    How(batch: 2048, microBatch: 512, tokensPerDecode: 1, contextLength: context, flashAttention: flash,
        model: ModelInfo(bytes: bytes, fileType: "15"))
}

private let tokens: [Int32] = [1, 5, 6, 7]

private func saved(position: Int = 2, rows: Int = 2) -> PieceState {
    PieceState(position: position, pieces: 1, tokens: tokenHash(tokens), how: setup(), stateBytes: 8,
               top: Array(repeating: [1, 0.5], count: rows), logProbabilities: Array(repeating: -1, count: rows),
               hashes: Array(repeating: "a", count: rows))
}

/// A long reading goes on from a saved state only where everything that shapes its numbers is as it was. No model needed.
@Suite struct LongPiecesTests {
    private func refusal(_ state: PieceState, _ now: How = setup(), _ asked: [Int32] = tokens) -> String {
        do {
            try requireFittingState(state, tokens: asked, how: now)
            return ""
        } catch {
            return "\(error)"
        }
    }

    @Test func whatFitsIsTaken() {
        #expect(refusal(saved()) == "")
    }

    @Test func eachDifferenceIsRefusedByName() {
        #expect(refusal(saved(), setup(), [1, 5, 6, 8]).contains("tokens"))
        #expect(refusal(saved(), setup(bytes: 101)).contains("model"))
        #expect(refusal(saved(), setup(context: 8192)).contains("context length"))
        #expect(refusal(saved(), setup(flash: ["off"])).contains("flash attention"))
        #expect(refusal(saved(position: 3)).contains("position"))
        #expect(refusal(saved(position: 4, rows: 4)).contains("position"))
    }

    /// Seen before anything is decoded: a reading that asks for no token would save another reading's state anew.
    @Test func aStateOfAnotherTextOrModelIsRefusedBeforeTheReading() throws {
        let model = ModelInfo(bytes: 100, fileType: "15")
        try requireStateOfThisText(saved(), tokens: tokens, model: model)
        #expect(throws: CheckError.self) { try requireStateOfThisText(saved(), tokens: [1, 5, 6, 8], model: model) }
        #expect(throws: CheckError.self) {
            try requireStateOfThisText(saved(), tokens: tokens, model: ModelInfo(bytes: 101, fileType: "15"))
        }
    }

    @Test(arguments: [0.0, -5]) func aPieceOfUnderASecondIsRefused(seconds: Double) {
        let nowhere = URL(fileURLWithPath: "/nonexistent")
        do {
            try readLongPiece(modelPath: nowhere.path, directory: nowhere, state: nowhere, to: nil, seconds: seconds)
            Issue.record("taken")
        } catch {
            #expect("\(error)".contains("--seconds"), "\(error)")
        }
    }

    /// The state must be of the cache's own f16 numbers: 2 bytes a value, keys and values, and little beside them.
    @Test func theStatesSizeIsThatOfSixteenBitKeysAndValues() throws {
        // Devstral's: 40 × 2 × 8 × 128 × 2 = 163,840 bytes a position.
        func check(_ bytes: Int) throws {
            try requireHalfPrecisionState(bytes: bytes, positions: 1000, layers: 40, heads: 8, width: 128)
        }
        try check(163_840_000 + 30_000)
        for wrong in [2 * 163_840_000, 163_840_000 - 1] {
            #expect(throws: CheckError.self) { try check(wrong) }
        }
    }
}
