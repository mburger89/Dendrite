import Foundation
import llama

struct StepResult: Encodable {
    let step: String
    let rows: Int
    let replay: Int
    let medianMs: Double
    let minMs: Double
    let maxMs: Double
    let runs: Int
    let spread: Double
    let attempts: Int
    let noisy: Bool
}

/// The whole model's own time for the steps the pieces are added up to, from a prompt of 512 tokens: a check of the
/// last token and four guesses, a single token, and one MTP guess.
func baseline(modelPath: String, runs: Int = 9) throws {
    // Bismuth's micro-batch for a hybrid model without experts.
    let model = try FullModel(path: modelPath, microBatch: 256, hostStates: false, guessing: true)
    let tokens = try model.tokenize(captureText)
    let warmUps = 3
    let zeros = [Float](repeating: 0, count: model.width)

    /// `measure` gives a set's times after its own warm-up.
    func report(_ step: String, rows: Int, replay: Int, _ measure: () throws -> [Double]) throws {
        let set = try steady { try watched("a set of \(step) steps") { try measure() } }
        let s = summary(set.times)
        let result = StepResult(step: step, rows: rows, replay: replay, medianMs: s.median * 1000, minMs: s.min * 1000,
                                maxMs: s.max * 1000, runs: set.times.count, spread: set.spread, attempts: set.attempts,
                                noisy: set.noisy)
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        print(String(decoding: (try? encoder.encode(result)) ?? Data(), as: UTF8.self))
        fflush(stdout)
    }

    /// Times `rows`-token decodes, keeping `keep` of each, so that the next one replays `keep` tokens.
    func steps(_ name: String, rows: Int, keep: Int) throws -> [Double] {
        model.clear()
        try model.decode(Array(tokens[0..<512]), at: 0, allLogits: false)
        var position = 512
        var times: [Double] = []
        for run in 0..<warmUps + runs {
            let batch = (0..<rows).map { tokens[(run * rows + $0) % tokens.count] }
            times.append(try seconds {
                // Every row's scores are wanted after a check, as Bismuth asks for them.
                try model.decode(batch, at: position, allLogits: true)
                for row in 0..<rows { _ = try model.logits(model.target, row: row) }
            })
            if keep < rows {
                guard model.rollBack(to: position + keep) else { throw CheckError("could not roll back to \(position + keep)") }
            }
            position += keep
        }
        return Array(times.dropFirst(warmUps))
    }

    try report("check", rows: 5, replay: 5) { try steps("check", rows: 5, keep: 5) }
    try report("check", rows: 5, replay: 1) { try steps("check", rows: 5, keep: 1) }
    try report("token", rows: 1, replay: 0) { try steps("token", rows: 1, keep: 1) }

    // One guess as MTPDrafter.draft makes it, at the end of the same prompt.
    model.clear()
    try model.decode(Array(tokens[0..<512]), at: 0, allLogits: false)
    try model.draft(Array(tokens[0..<512]), states: [[Float]](repeating: zeros, count: 512), at: 0)
    try report("guess", rows: 1, replay: 0) {
        var times: [Double] = []
        for _ in 0..<warmUps + runs {
            times.append(try seconds {
                try model.draft([tokens[512]], states: [zeros], at: 512)
                _ = try model.logits(try model.drafter(), row: 0)
            })
            guard llama_memory_seq_rm(llama_get_memory(try model.drafter()), 0, 512, -1) else { throw CheckError("could not roll back MTP") }
        }
        return Array(times.dropFirst(warmUps))
    }
}
