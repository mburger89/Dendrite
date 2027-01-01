/// What is measured. A part is one hold, or for reading four, of two turns each.
public enum SpeedPart: String, CaseIterable, Codable, Sendable {
    case write, check
    /// `write`'s writing after a longer prompt.
    case write2000 = "write-2000"
    case write6000 = "write-6000"
    /// `write-6000`'s prompt and tokens through Dendrite's session, which llama.cpp has no counterpart of.
    case session6000 = "session-6000"
    case read512 = "read-512"
    case read2000 = "read-2000"
    case read8000 = "read-8000"
    /// What a rest costs: the first token after the GPU has been idle.
    case pause
    /// A diagnosis, not part of the comparison: does a step get slower the longer the GPU has worked?
    case steady

    /// The turns an engine has in a whole run of the part, as `scripts/speed-compare.sh` runs them: four pairs, each
    /// in a hold of its own, ours first, then llama.cpp's twice, then ours.
    public func turns(_ engine: String) -> [Int] {
        if self == .steady || (self == .session6000 && engine != "ours") { return [] }
        return engine == "ours" ? [1, 4, 6, 7] : [2, 3, 5, 8]
    }
}

/// What both engines are asked to do, so that their figures can be divided by each other.
public struct SpeedPlan: Sendable {
    public struct Read: Equatable, Sendable {
        public let tokens, runs: Int
        /// How often a noisy set of runs may be run.
        public let attempts: Int
    }
    public struct Check: Equatable, Sendable {
        public let rows, kept: Int
        public var label: String { "check \(rows), \(kept == rows ? "all" : "\(kept)") kept" }
    }

    public let contextTokens = 8192
    /// The most tokens of one step, on both sides.
    public let stepTokens = 512
    public let promptTokens = 512
    /// Guesses a check can take back: 8 rows with 1 kept.
    public let maxGuesses = 7
    public let writeWarmUps = 3
    public let writeTokens: Int
    /// The steps whose mean is one of the values the spread of writing is judged by.
    public let writeBlock: Int
    public let checks = [Check(rows: 5, kept: 1), Check(rows: 5, kept: 5), Check(rows: 8, kept: 1), Check(rows: 8, kept: 8)]
    public let checkWarmUps, checkRuns: Int
    /// The reads of the diagnosis: at once, then rested.
    public let steadyRuns = 20, restedRuns = 10
    /// The idle time whose cost the pause part measures, and its samples of a turn for each of the two ways.
    public let pauseSeconds = 15.0
    public let pauseSamples: Int
    /// How often a noisy set of writing or checking may be run: once more at most.
    public let maxAttempts = 2
    /// A short run to see that the commands work. Its figures are not to be quoted.
    public let quick: Bool

    public init(quick: Bool = false) {
        self.quick = quick
        writeTokens = quick ? 20 : 200
        writeBlock = quick ? 5 : 20
        checkWarmUps = quick ? 1 : 3
        checkRuns = quick ? 3 : 9
        pauseSamples = quick ? 2 : 5
    }

    /// The tokens read before the writing that a part times; nil for a part that times none.
    public func writingPrompt(_ part: SpeedPart) -> Int? {
        switch part {
        case .write: promptTokens
        case .write2000: 2000
        case .write6000, .session6000: 6000
        case .check, .read512, .read2000, .read8000, .pause, .steady: nil
        }
    }

    public func reads(_ part: SpeedPart) -> [Read] {
        let runs = quick ? 1 : 3
        return switch part {
        case .read512: [Read(tokens: 512, runs: runs, attempts: maxAttempts)]
        case .read2000: [Read(tokens: 2000, runs: runs, attempts: maxAttempts)]
        // Run again it would take too much of its hold.
        // And two runs a turn, eight for each engine in all, keep its holds short.
        case .read8000: [Read(tokens: 8000, runs: quick ? 1 : 2, attempts: 1)]
        case .write, .write2000, .write6000, .session6000, .check, .pause, .steady: []
        }
    }

    /// The sizes of the steps that read `total` tokens.
    public func readSteps(_ total: Int) -> [Int] {
        stride(from: 0, to: total, by: stepTokens).map { min(stepTokens, total - $0) }
    }

    /// Made-up token ids, all in the ordinary part of the vocabulary. The same for both engines, run after run.
    public func tokens() -> [Int32] {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        return (0..<contextTokens).map { _ in
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return Int32(1000 + state % 89_000)
        }
    }
}
