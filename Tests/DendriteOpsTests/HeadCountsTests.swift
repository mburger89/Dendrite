import DendriteMetal
@testable import DendriteOps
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

    @Test func fiveAttentionShapesWereTried() {
        #expect(AttentionShape.tried == [.qwen27B, .qwen9B, .plain32, .qwen3, .qwen25])
        #expect(HeadCounts.qwen27B.attention == .qwen27B)
        #expect(HeadCounts.qwen9B.attention == .qwen9B)
        #expect(AttentionShape.tried.map(\.queriesPerKVHead) == [6, 4, 4, 4, 7])
        for shape in AttentionShape.tried {
            #expect(AttentionShape(queryHeads: shape.queryHeads, kvHeads: shape.kvHeads, headWidth: shape.headWidth,
                                   rotated: shape.rotated, pairs: shape.pairs, hasNorms: shape.hasNorms,
                                   hasGate: shape.hasGate) == shape)
        }
    }

    @Test func anUntriedShapeCannotBeMade() {
        // Llama 3.2 3B has 24 query heads over 8, which nobody has tried.
        #expect(AttentionShape(queryHeads: 24, kvHeads: 8, headWidth: 128, rotated: 128, pairs: .neighbours,
                               hasNorms: false, hasGate: false) == nil)
        #expect(AttentionShape(queryHeads: 32, kvHeads: 8, headWidth: 128, rotated: 128, pairs: .neighbours,
                               hasNorms: true, hasGate: false) == nil)
        #expect(AttentionShape(queryHeads: 32, kvHeads: 8, headWidth: 128, rotated: 64, pairs: .halves,
                               hasNorms: true, hasGate: false) == nil)
    }

    /// A block's queries, rounded up to 8, have to fit the 32 of the float kernel's memory.
    @Test func theRowsOfABlockFitTheKernel() {
        #expect(AttentionShape.tried.map(\.maxRowsPerBlock) == [5, 5, 5, 5, 4])
        for shape in AttentionShape.tried {
            #expect(shape.defaultTuning.rowsPerBlock <= shape.maxRowsPerBlock)
        }
        #expect(AttentionShape.tried.map(\.defaultTuning.acceleratorFromRows) == [6, 6, 5, 5, 4])
    }
}
