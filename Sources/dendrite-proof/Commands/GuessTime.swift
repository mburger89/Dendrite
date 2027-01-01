import DendriteGGUF
import DendriteMetal
import DendriteQwen
import Foundation
import Metal

/// What guessing costs: a guess and a chain of four, what `follow` adds to a step, and the memory.
enum GuessTime: ProofCommand {
    static let name = "guess-time"
    static let usage = """
        guess-time [--model PATH (default: $DENDRITE_MODEL)] [--turns N (default 2)] [--head quick|full|both]
          Loads the whole model without and with guessing, in turns, and times steps of 1, 5 and 512 rows with both
          and drafts with guessing. `both` also takes the two heads in turns, and fails for a model whose output table
          can't be scored quickly. Token ids are made up: only the times are meant.
        """
    static let valueOptions: Set<String> = ["--model", "--turns", "--head"]
    static let flags: Set<String> = []

    private static let context = 4096

    /// Which heads `--head` asks to be timed.
    static func heads(_ arguments: [String]) throws -> [GuessingHead] {
        switch try option("head", in: arguments) ?? "quick" {
        case "quick": [.quick]
        case "full": [.full]
        case "both": [.full, .quick]
        case let other: throw ProofFailure("--head takes full, quick or both, not '\(other)'")
        }
    }

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        guard let turns = Int(try option("turns", in: arguments) ?? "2"), (1...10).contains(turns) else {
            throw ProofFailure("--turns takes 1 to 10")
        }
        let heads = try heads(arguments)
        let file = try GGUFFile(url: URL(filePath: path))
        try requireQwen35(file, for: name)
        let gpu = try GPU()
        /// Milliseconds by what was measured, in the order first seen.
        var samples: [(name: String, values: [Double])] = []
        func record(_ name: String, _ seconds: Double) {
            if let i = samples.firstIndex(where: { $0.name == name }) {
                samples[i].values.append(seconds * 1000)
            } else {
                samples.append((name, [seconds * 1000]))
            }
        }
        for turn in 0..<turns {
            // Which goes first changes, so that none always finds the machine the warmer.
            let all: [GuessingHead?] = [nil] + heads.map { $0 }
            for guessing in turn % 2 == 0 ? all : all.reversed() {
                try autoreleasepool {
                    try measure(gpu: gpu, file: file, guessing: guessing, comparing: heads.count > 1,
                                record: record)
                }
            }
        }
        for (name, values) in samples {
            let sorted = values.sorted()
            print(String(format: "%@: median %.3f ms, %.3f to %.3f, n %d", name, sorted[sorted.count / 2],
                         sorted.first ?? 0, sorted.last ?? 0, sorted.count))
        }
    }

    private static func measure(gpu: GPU, file: GGUFFile, guessing: GuessingHead?, comparing: Bool,
                                record: (String, Double) -> Void) throws {
        let before = gpu.device.currentAllocatedSize
        // Two of this model do not fit beside each other: the one before has to be gone.
        guard before < 1 << 30 else { throw ProofFailure("Metal still holds \(before) bytes before a load") }
        print("guessing \(guessing == nil ? "off" : "on"): Metal holds \(before) bytes before the load")
        let clock = ContinuousClock()
        var loaded: QwenModel?
        let load = try clock.measure {
            loaded = try QwenModel(gpu: gpu, file: file, contextTokens: context, guessing: guessing)
        }
        guard let model = loaded else { return }
        let head = try Write.headName(asked: guessing, used: model.guessingHead, comparing: comparing)
        let which = head.map { "guessing on, \($0) head" } ?? "guessing off"
        record("load, \(which)", load / .seconds(1))
        print("\(which): Metal holds \(gpu.device.currentAllocatedSize - before) bytes more after the load")
        var next: Int32 = 1000
        func tokens(_ count: Int) -> [Int32] {
            (0..<count).map { _ in
                next = 1000 + (next &* 31 &+ 7) % 20_000
                return next
            }
        }
        func step(_ rows: Int, _ scores: ScoredRows, _ name: String?) throws {
            let ids = tokens(rows)
            var gpuSeconds = 0.0
            let wall = try clock.measure { gpuSeconds = try model.step(ids, scores: scores).time.gpuSeconds }
            guard let name else { return }
            record("\(name), \(which), GPU", gpuSeconds)
            record("\(name), \(which), wall", wall / .seconds(1))
        }
        func draft(_ count: Int, _ name: String?) throws {
            var made = 0
            let wall = try clock.measure { made = try model.draft(after: tokens(1)[0], count: count).count }
            guard let name else { return }
            guard made == count else { throw ProofFailure("a draft of \(count) gave \(made) guesses") }
            record("\(name), GPU", model.draftGPUSeconds)
            record("\(name), wall", wall / .seconds(1))
        }
        // Not recorded: what runs for the first time after a load is slower.
        for rows in [512, 1, 5] { try step(rows, .last, nil) }
        if guessing != nil { try draft(4, nil) }
        for _ in 0..<3 { try step(512, .last, "step of 512 rows") }
        for _ in 0..<10 {
            try step(1, .last, "step of 1 row")
            try step(5, .all, "step of 5 rows, all scored")
            if guessing != nil {
                try draft(1, "draft of 1 guess, \(which)")
                try draft(4, "draft of 4 guesses, \(which)")
                try draft(7, "draft of 7 guesses, \(which)")
            }
        }
    }
}
