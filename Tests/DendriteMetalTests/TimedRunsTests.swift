import Foundation
import Testing
@testable import DendriteMetal

/// A pretend kernel that takes 3 ms of GPU time and 4 ms of wall time each repeat.
private func pretend(_ repeats: Int) -> GPUTime {
    GPUTime(gpuSeconds: 0.003 * Double(repeats), wallSeconds: 0.004 * Double(repeats))
}

@Test func runsAreLongEnoughAndReportedPerRepeat() throws {
    var lengths: [Double] = []
    let timed = try TimedRuns.series { repeats in
        lengths.append(pretend(repeats).gpuSeconds)
        return pretend(repeats)
    }
    #expect(timed.runs == 7)
    #expect(lengths.suffix(8).allSatisfy { $0 >= 0.1 })  // the warm-up and the seven runs
    #expect(abs(timed.gpu.medianMs - 3) < 1e-9)
    #expect(abs(timed.wall.medianMs - 4) < 1e-9)
}

@Test func neverFewerThanSevenRuns() throws {
    #expect(try TimedRuns.series(runs: 2, pretend).runs == 7)
    #expect(try TimedRuns.series(runs: 9, pretend).runs == 9)
}

@Test func medianMinMaxAndSpread() {
    let summary = TimedRuns.Summary(milliseconds: [5, 1, 4, 2, 3, 9, 8])
    #expect(summary.medianMs == 4)
    #expect(summary.minMs == 1)
    #expect(summary.maxMs == 9)
    #expect(summary.spread == 2)
}

@Test func jsonLineHasThePlansKeysAndBothTimes() throws {
    let line = try TimedRuns.series(pretend).jsonLine(piece: "matmul:blk.0.x", rows: 5, depth: 2)
    #expect(!line.contains("\n"))
    let object = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
    #expect(object["piece"] as? String == "matmul:blk.0.x")
    #expect(object["rows"] as? Int == 5)
    #expect(object["depth"] as? Int == 2)
    #expect(object["runs"] as? Int == 7)
    for key in ["medianMs", "minMs", "maxMs", "gpuMedianMs", "gpuMinMs", "gpuMaxMs", "spread", "gpuSpread"] {
        #expect(object[key] is Double, "\(key)")
    }
    #expect(object["noisy"] as? Bool == false)
}

/// Times of one repeat that depend on which call it is, to play a clock or a neighbour that changes.
private final class PretendClock {
    var calls = 0
    private let seconds: (_ call: Int) -> (gpu: Double, wall: Double)

    init(_ seconds: @escaping (_ call: Int) -> (gpu: Double, wall: Double)) { self.seconds = seconds }

    func run(_ repeats: Int) -> GPUTime {
        calls += 1
        let one = seconds(calls)
        return GPUTime(gpuSeconds: one.gpu * Double(repeats), wallSeconds: one.wall * Double(repeats))
    }
}

/// With 3 ms a repeat: calls 1 and 2 find the length, call 3 warms up and calls 4 to 10 are the first set. Each
/// further set is nine calls: one that checks the length, a warm-up and seven runs. So the fifth run of set 0, 1 and 2
/// is call 8, 17 and 26, and a set whose fifth run is slower by a share has that share as its spread.
private func spiky(_ spikes: [Double], wallOnly: Bool = false) -> PretendClock {
    PretendClock { call in
        let slow = call >= 8 && (call - 8) % 9 == 0 ? 1 + spikes[(call - 8) / 9] : 1
        return (0.003 * (wallOnly ? 1 : slow), 0.004 * slow)
    }
}

@Test func aClockThatSpeedsUpAfterTheWarmUpStartsTheRunsAgain() throws {
    let clock = PretendClock { call in call <= 5 ? (0.003, 0.003) : (0.001, 0.001) }
    var counted: [Double] = []
    let timed = try TimedRuns.series { repeats in
        let time = clock.run(repeats)
        counted.append(time.gpuSeconds)
        return time
    }
    // Calls 4 and 5 were measured at 3 ms a repeat; none of them may be left in the result.
    #expect(abs(timed.gpu.maxMs - 1) < 1e-9)
    #expect(abs(timed.wall.maxMs - 1) < 1e-9)
    // Two to find the length, a warm-up, three runs until the clock is seen to have risen, then one more to check the
    // length, a warm-up and seven runs. Without the fresh start the noisy set would only be measured again.
    #expect(clock.calls == 15)
    #expect(timed.repeats >= 100)
    #expect(counted.suffix(7).allSatisfy { $0 >= 0.1 })
    #expect(!timed.noisy)
}

@Test func aNoisySetIsRepeatedUpToThreeTimesAndMarked() throws {
    let clock = spiky([0.5, 0.1, 0.3])
    let timed = try TimedRuns.series(clock.run)
    #expect(clock.calls == 10 + 9 + 9)
    #expect(timed.noisy)
    #expect(abs(timed.gpu.spread - 0.1) < 1e-9)  // The quietest of the three is kept.
    #expect(timed.jsonLine(piece: "x", rows: 1, depth: 1).contains("\"noisy\":true"))
}

@Test func aCleanRepeatOfANoisySetIsNotMarked() throws {
    let clock = spiky([0.5, 0.04, 9])
    let timed = try TimedRuns.series(clock.run)
    #expect(clock.calls == 10 + 9)
    #expect(!timed.noisy)
    #expect(abs(timed.gpu.spread - 0.04) < 1e-9)
}

@Test func noiseInTheWallTimeAloneCounts() throws {
    let timed = try TimedRuns.series(spiky([0.2, 0.2, 0.2], wallOnly: true).run)
    #expect(timed.noisy)
    #expect(timed.gpu.spread < 1e-9)
    #expect(abs(timed.wall.spread - 0.2) < 1e-9)
}

@Test func aBodyThatDoesNoWorkThrows() {
    // No GPU time at all, as from a body that encodes nothing on a coarse clock.
    #expect(throws: TimingError.self) {
        try TimedRuns.series { _ in GPUTime(gpuSeconds: 0, wallSeconds: 0.001) }
    }
    // A fixed tiny time however many repeats are asked for: the run never gets long enough.
    #expect(throws: TimingError.self) {
        try TimedRuns.series { _ in GPUTime(gpuSeconds: 2e-6, wallSeconds: 0.001) }
    }
}

@Test func speedIsOnlyMeasuredUnderTheGPULock() throws {
    try TimedRuns.requireGPULock("timed")
    try TimedRuns.requireGPULock("normal")
    for mode in ["small", "", nil] as [String?] {
        let error = #expect(throws: TimingError.self) { try TimedRuns.requireGPULock(mode) }
        #expect(String(describing: error).contains("scripts/gpu.sh --timed"))
    }
}

@Test func measuringWithoutTheLockRunsNothing() throws {
    var calls = 0
    #expect(throws: TimingError.self) {
        try TimedRuns.measure(lockMode: "small") { repeats in
            calls += 1
            return pretend(repeats)
        }
    }
    #expect(calls == 0)
    #expect(try TimedRuns.measure(lockMode: "timed", pretend).runs == 7)
}
