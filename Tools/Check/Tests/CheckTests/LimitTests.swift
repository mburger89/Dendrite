import Foundation
import Testing
@testable import dendrite_check

@Suite struct LimitTests {
    /// A command buffer that never finishes must not hold the GPU: the tool gives up and exits.
    @Test func aStepOverItsLimitEndsTheProcess() async {
        await #expect(processExitsWith: .failure) {
            watched("a stuck graph", limit: 0.05) { Thread.sleep(forTimeInterval: 5) }
        }
    }

    @Test func aStepWithinItsLimitDoesNot() {
        #expect(watched("a quick one", limit: 0.05) { 7 } == 7)
        Thread.sleep(forTimeInterval: 0.1)
    }

    /// One short probe must not turn into a graph that runs for seconds.
    @Test func repeatsGrowByEightAtMost() {
        #expect(nextRepeats(1, probe: 0.00001, most: 4000) == 8)
        #expect(nextRepeats(8, probe: 0.020, most: 4000) == 50)
        #expect(nextRepeats(3000, probe: 0.010, most: 4000) == 4000)
        #expect(nextRepeats(50, probe: 0.104, most: 4000) == 61)
        #expect(nextRepeats(50, probe: 0.110, most: 4000) == nil)
        #expect(nextRepeats(4000, probe: 0.010, most: 4000) == nil)
    }
}
