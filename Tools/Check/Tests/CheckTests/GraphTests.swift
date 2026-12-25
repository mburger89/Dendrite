import Foundation
import Testing
import llama
@testable import dendrite_check

/// Uses the GPU, so it only runs under scripts/gpu.sh.
@Suite(.enabled(if: ProcessInfo.processInfo.environment["DENDRITE_GPU"] != nil)) struct GraphTests {
    /// ggml lends an input's memory to later tensors, so a graph computed again must be given its inputs again.
    /// Without that, the delta-net read a count of replayed tokens that was left over from another tensor and never ended.
    @Test func aGraphComputedAgainGivesTheSameResult() throws {
        let metal = try Metal()
        let g = try Graph(metal)
        let values = (0..<4096).map { Float($0 % 7 + 1) }
        let a = try g.input(GGML_TYPE_F32, [4096], values)
        var t = a
        for _ in 0..<4 { t = ggml_scale(g.context, t, 2) }
        g.keep(t)
        try g.allocate()
        for _ in 0..<3 {
            try g.compute(metal)
            #expect(try floats(t) == values.map { $0 * 16 })
        }
    }
}
