import Foundation

/// Work that cannot be timed.
public enum TimingError: Error, CustomStringConvertible {
    /// The GPU reported no time, as when nothing was encoded.
    case noGPUTime
    /// A run stayed shorter than asked for however often the work was repeated.
    case tooShort(repeats: Int, seconds: Double)
    /// The program was not started through `scripts/gpu.sh`, so others could be using the GPU meanwhile.
    case noGPULock(mode: String?)

    public var description: String {
        switch self {
        case .noGPUTime: "a timed run took no GPU time: was anything encoded?"
        case .tooShort(let repeats, let seconds): "a run of \(repeats) repeats took only \(seconds) s: was the work encoded?"
        case .noGPULock(let mode):
            "speed is only measured under the GPU lock, and this run is \(mode.flatMap { $0.isEmpty ? nil : "'\($0)'" } ?? "not under it"). "
                + "Start it as: scripts/gpu.sh --timed .build/release/dendrite-proof <command> [options]"
        }
    }
}

/// The timing loop of every speed measurement: repeat the work until one run is long enough to time, warm up,
/// then take several runs. All times are for one repeat.
public struct TimedRuns: Sendable {
    public struct Summary: Sendable {
        public let medianMs, minMs, maxMs: Double
        /// How far apart the fastest and slowest runs are, as a share of the median.
        public var spread: Double { medianMs > 0 ? (maxMs - minMs) / medianMs : 0 }

        public init(milliseconds: [Double]) {
            let sorted = milliseconds.sorted()
            let middle = sorted.count / 2
            minMs = sorted.first ?? 0
            maxMs = sorted.last ?? 0
            if sorted.isEmpty {
                medianMs = 0
            } else {
                medianMs = sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
            }
        }
    }

    /// Above this share of the median, in GPU or wall time, a set of runs does not count as clean.
    public static let largestCleanSpread = 0.05

    /// Repeats in one run.
    public let repeats: Int
    public let runs: Int
    public let gpu: Summary
    public let wall: Summary

    /// Every set of runs that was tried stayed above `largestCleanSpread`, so these figures should not be relied on.
    public var noisy: Bool { worstSpread > Self.largestCleanSpread }

    private var worstSpread: Double { max(gpu.spread, wall.spread) }

    /// Refuses unless `scripts/gpu.sh` started this program for timing: it sets `DENDRITE_GPU` to `timed` or `normal`
    /// (`small` runs beside other programs' GPU work).
    public static func requireGPULock(_ mode: String? = ProcessInfo.processInfo.environment["DENDRITE_GPU"])
        throws(TimingError) {
        guard mode == "timed" || mode == "normal" else { throw .noGPULock(mode: mode) }
    }

    /// `run` does the work the given number of times in one go, and says how long that took. Each run that counts
    /// takes at least `minimumSeconds` of GPU time. Before them comes one warm-up run of the same length, whose time
    /// is thrown away. A set of runs with too wide a spread is measured again, up to three sets in all, and the
    /// quietest is kept.
    ///
    /// Throws `TimingError` for work that cannot be timed or without the GPU lock, and whatever `run` throws.
    public static func measure(runs: Int = 7, minimumSeconds: Double = 0.1,
                               _ run: (_ repeats: Int) throws -> GPUTime) throws -> TimedRuns {
        try measure(lockMode: ProcessInfo.processInfo.environment["DENDRITE_GPU"], runs: runs,
                    minimumSeconds: minimumSeconds, run)
    }

    static func measure(lockMode: String?, runs: Int = 7, minimumSeconds: Double = 0.1,
                        _ run: (_ repeats: Int) throws -> GPUTime) throws -> TimedRuns {
        try requireGPULock(lockMode)
        return try series(runs: runs, minimumSeconds: minimumSeconds, run)
    }

    /// The timing loop alone, for tests that play the GPU with a pretend clock.
    static func series(runs: Int = 7, minimumSeconds: Double = 0.1,
                       _ run: (_ repeats: Int) throws -> GPUTime) throws -> TimedRuns {
        let runs = max(runs, 7)
        let limit = 1 << 20  // Stops a body that does no work from growing for ever.
        var repeats = 1

        func timed() throws -> GPUTime {
            let time = try run(repeats)
            guard time.gpuSeconds > 0 else { throw TimingError.noGPUTime }
            return time
        }

        /// Whether the run was too short, in which case there are more repeats from now on.
        func grew(after time: GPUTime) throws -> Bool {
            guard time.gpuSeconds < minimumSeconds else { return false }
            guard repeats < limit else { throw TimingError.tooShort(repeats: repeats, seconds: time.gpuSeconds) }
            // A quarter more than needed, because the clock may still rise.
            let wanted = Double(repeats) * minimumSeconds * 1.25 / time.gpuSeconds
            repeats = min(limit, max(repeats + 1, Int(min(wanted, Double(repeats) * 100).rounded(.up))))
            return true
        }

        func set() throws -> TimedRuns {
            search: while true {
                while try grew(after: timed()) {}
                _ = try timed()  // The warm-up, at the final length.
                var times: [GPUTime] = []
                while times.count < runs {
                    let time = try timed()
                    // The clock rose and the run became too short: drop what was measured and start again.
                    if try grew(after: time) { continue search }
                    times.append(time)
                }
                let perRepeat = 1000 / Double(repeats)
                return TimedRuns(repeats: repeats, runs: runs,
                                 gpu: Summary(milliseconds: times.map { $0.gpuSeconds * perRepeat }),
                                 wall: Summary(milliseconds: times.map { $0.wallSeconds * perRepeat }))
            }
        }

        var best = try set()
        for _ in 1..<3 where best.noisy {
            let again = try set()
            if again.worstSpread < best.worstSpread { best = again }
        }
        return best
    }

    /// One line of JSON with the keys `dendrite-check time` prints. `medianMs`, `minMs` and `maxMs` are wall time,
    /// which is what both engines can measure; the `gpu` keys come from GPU timestamps.
    public func jsonLine(piece: String, rows: Int, depth: Int) -> String {
        let fields: [(String, String)] = [
            ("piece", quoted(piece)), ("rows", "\(rows)"), ("depth", "\(depth)"),
            ("medianMs", "\(wall.medianMs)"), ("minMs", "\(wall.minMs)"), ("maxMs", "\(wall.maxMs)"), ("runs", "\(runs)"),
            ("gpuMedianMs", "\(gpu.medianMs)"), ("gpuMinMs", "\(gpu.minMs)"), ("gpuMaxMs", "\(gpu.maxMs)"),
            ("repeats", "\(repeats)"),
            ("spread", "\(wall.spread)"), ("gpuSpread", "\(gpu.spread)"), ("noisy", "\(noisy)"),
        ]
        return "{" + fields.map { "\"\($0.0)\":\($0.1)" }.joined(separator: ",") + "}"
    }

    private func quoted(_ text: String) -> String {
        let escaped = text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        return "\"\(escaped)\""
    }
}
