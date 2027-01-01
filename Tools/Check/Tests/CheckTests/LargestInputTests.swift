import Testing
@testable import dendrite_check

@Suite struct LargestInputTests {
    @Test func theLargestValueKeepsItsPlaceWhateverItsSign() {
        let found = LargestInputs()
        found.sequence = "code"
        found.add("blk.0.ffn_down.weight", [1, -3, 2, 0], rowWidth: 2)
        found.firstPosition = 512
        found.add("blk.0.ffn_down.weight", [-40_000, 5, 1, 1], rowWidth: 2)
        found.add("blk.0.ffn_down.weight", [7, 5], rowWidth: 2)
        #expect(found.largest["blk.0.ffn_down.weight"] == LargestInput(value: 40_000, sequence: "code", position: 512))
        #expect(found.table(layers: 1).contains("Over 30000: blk.0.ffn_down.weight 40000.0 (code, position 512)"))
    }

    @Test func notANumberCountsAsOverTheLimit() {
        let found = LargestInputs()
        found.add("output.weight", [1, .nan], rowWidth: 2)
        #expect(found.largest["output.weight"]?.value == .infinity)
    }

    @Test func aMatrixThatWasNotSeenIsNamed() {
        let found = LargestInputs()
        #expect { try found.requireAll(layers: 1) } throws: { "\($0)".contains("blk.0.attn_q.weight") }
    }
}
