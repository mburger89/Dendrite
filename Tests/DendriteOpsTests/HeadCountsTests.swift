import DendriteMetal
import DendriteOps
import Testing

@Suite struct HeadCountsTests {
    @Test func onlyThePairsThatWereTriedCanBeMade() {
        #expect(HeadCounts(query: 24, deltaValues: 48) == .qwen27B)
        #expect(HeadCounts(query: 16, deltaValues: 32) == .qwen9B)
        for (query, values) in [(24, 32), (16, 48), (32, 64), (8, 16), (0, 0)] {
            #expect(HeadCounts(query: query, deltaValues: values) == nil, "\(query)/\(values)")
        }
    }

    @Test func theDeltaNetsShapeFollowsTheValueHeads() {
        let large = DeltaNetShape(.qwen27B), small = DeltaNetShape(.qwen9B)
        #expect((large.channels, large.outputs, large.stateCount) == (10240, 6144, 786_432))
        #expect((small.channels, small.outputs, small.stateCount) == (8192, 4096, 524_288))
    }
}
