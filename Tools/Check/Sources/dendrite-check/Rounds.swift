import Foundation
import llama

struct RoundResult: Encodable {
    let step: String
    let rows: Int
    /// Pending tokens the delta-net runs again before the rows.
    let replay: Int
    let snapshots: Int
    let medianMs: Double
    let minMs: Double
    let maxMs: Double
    let runs: Int
    let spread: Double
    let attempts: Int
    let noisy: Bool
}

/// The whole model's time for a check of each number of rows, from 512 stored tokens. The row counts take turns sample by
/// sample, so that a drift of the machine meets all of them. With `extra`, one MTP guess and the MTP layer reading kept
/// tokens are timed in the same turns.
func rounds(modelPath: String, rowCounts: [Int], snapshots: Int, extra: Bool, runs: Int = 9) throws {
    let model = try FullModel(path: modelPath, microBatch: 256, hostStates: false, guessing: extra ? true : nil,
                              rollbackSnapshots: UInt32(snapshots))
    let tokens = try model.tokenize(captureText)
    let stored = 512
    let zeros = [Float](repeating: 0, count: model.width)
    let memory = llama_get_memory(model.target)
    model.clear()
    try model.decode(Array(tokens[0..<stored]), at: 0, allLogits: false)
    // A copy to go back to: a hybrid model cannot drop more than it can replay.
    llama_memory_seq_cp(memory, 0, 1, -1, -1)
    if model.guessing {
        try model.draft(Array(tokens[0..<stored]), states: [[Float]](repeating: zeros, count: stored), at: 0, scores: false)
    }

    struct Item {
        let step: String
        let rows: Int
        let replay: Int
        let sample: () throws -> Double
    }

    /// One untimed decode, so that the timed one meets the state a round before it leaves; then the timed one.
    func check(rows: Int, keep: Int) throws -> Double {
        llama_memory_seq_rm(memory, 0, -1, -1)
        llama_memory_seq_cp(memory, 1, 0, -1, -1)
        var position = stored
        var time = 0.0
        for _ in 0..<2 {
            let batch = (0..<rows).map { tokens[(position + $0) % tokens.count] }
            time = try seconds {
                try model.decode(batch, at: position, allLogits: true)
                for row in 0..<rows { _ = try model.logits(model.target, row: row) }
            }
            if keep < rows {
                guard model.rollBack(to: position + keep) else { throw CheckError("could not roll back \(rows - keep) tokens") }
            }
            position += keep
        }
        return time
    }

    func drafter(rows: Int, scores: Bool) throws -> Double {
        let batch = (0..<rows).map { tokens[stored + $0] }
        let time = try seconds {
            try model.draft(batch, states: [[Float]](repeating: zeros, count: rows), at: stored, scores: scores)
            if scores { _ = try model.logits(try model.drafter(), row: 0) }
        }
        guard llama_memory_seq_rm(llama_get_memory(try model.drafter()), 0, llama_pos(stored), -1) else { throw CheckError("could not roll back MTP") }
        return time
    }

    var items: [Item] = []
    for rows in rowCounts {
        items.append(Item(step: "check, all kept", rows: rows, replay: rows > 1 && rows <= snapshots + 1 ? rows : 0) { try check(rows: rows, keep: rows) })
        if rows > 1, rows <= snapshots + 1 {
            items.append(Item(step: "check, 1 kept", rows: rows, replay: 1) { try check(rows: rows, keep: 1) })
        }
    }
    if extra {
        items.append(Item(step: "guess", rows: 1, replay: 0) { try drafter(rows: 1, scores: true) })
        for rows in rowCounts {
            items.append(Item(step: "follow", rows: rows, replay: 0) { try drafter(rows: rows, scores: false) })
        }
    }

    var best = [[Double]?](repeating: nil, count: items.count)
    var spreads = [Double](repeating: .infinity, count: items.count)
    var attempts = 0
    repeat {
        attempts += 1
        var times = [[Double]](repeating: [], count: items.count)
        for turn in 0..<3 + runs {
            try watched("a turn of rounds") {
                for (i, item) in items.enumerated() {
                    let time = try item.sample()
                    if turn >= 3 { times[i].append(time) }
                }
            }
        }
        for i in items.indices {
            let s = summary(times[i])
            if (s.max - s.min) / s.median < spreads[i] { (best[i], spreads[i]) = (times[i], (s.max - s.min) / s.median) }
        }
    } while spreads.contains { $0 > 0.05 } && attempts < 3

    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    for (i, item) in items.enumerated() {
        guard let times = best[i] else { continue }
        let s = summary(times)
        let result = RoundResult(step: item.step, rows: item.rows, replay: item.replay, snapshots: snapshots, medianMs: s.median * 1000,
                                 minMs: s.min * 1000, maxMs: s.max * 1000, runs: times.count, spread: spreads[i], attempts: attempts,
                                 noisy: spreads[i] > 0.05)
        print(String(decoding: try encoder.encode(result), as: UTF8.self))
    }
}
