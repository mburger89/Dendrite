import DendriteGGUF
import DendriteMetal
import DendriteOps
import Foundation
import Metal

/// Measures the quick output head for guesses on saved states of the guessing layer (`dendrite-check quick-states`):
/// its time beside the full table's, and its picks.
enum QuickHeadCommand: ProofCommand {
    static let name = "quickhead"
    static let usage = """
    quickhead --part time --states DIR [--model PATH (default: $DENDRITE_MODEL)]
      quickhead --part check --states DIR [--sim FILE]
    """
    static let valueOptions: Set<String> = ["--part", "--states", "--model", "--sim"]
    static let flags: Set<String> = []

    private static let width = 5120

    /// A scored state as `quick-states` describes it.
    private struct Row: Decodable {
        var kind: String
        var text: Int
        var position: Int
        var guess: Int
        var real: Int
        var onText: Bool
        var top: [Int]
    }

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let file = try GGUFFile(url: URL(fileURLWithPath: path))
        try requireQwen35(file, for: name)
        guard let folder = try option("states", in: arguments) else { throw ProofFailure("give --states DIR") }
        let directory = URL(fileURLWithPath: folder)
        let rows = try JSONDecoder().decode([Row].self, from: Data(contentsOf: directory.appendingPathComponent("rows.json")))
        let states = try Data(contentsOf: directory.appendingPathComponent("states.f32"), options: .alwaysMapped)
        guard states.count == rows.count * width * 4 else { throw ProofFailure("states.f32 does not match rows.json") }
        let gpu = try GPU()
        let weights = try WeightMatrix(gpu: gpu, file: file, name: "output.weight")
        // The saved states are read as rows of the 27B's width: a narrower table would give figures that mean nothing.
        guard weights.inputs == width else {
            throw ProofFailure("quickhead is for the 27B only (rows of \(width)): this file's output table takes rows of "
                + "\(weights.inputs)")
        }
        switch try option("part", in: arguments) {
        case "time":
            try time(gpu: gpu, weights: weights, states: states)
        case "check":
            try check(gpu: gpu, weights: weights, rows: rows, states: states,
                      sim: try option("sim", in: arguments).map { URL(fileURLWithPath: $0) })
        default:
            throw ProofFailure("--part takes time or check")
        }
    }

    // MARK: - Time

    private static func time(gpu: GPU, weights: WeightMatrix, states: Data) throws {
        let stream = try CommandStream(gpu: gpu)
        // 64 states spread over all of them, taken in turn, so that the exact rows are not always the same ones.
        let held = 64, count = states.count / (width * 4)
        let buffer = try gpu.buffer(bytes: held * width * 4)
        states.withUnsafeBytes { bytes in
            for i in 0..<held {
                let from = (i * count / held) * width * 4
                UnsafeMutableRawBufferPointer(start: buffer.contents() + i * width * 4, count: width * 4)
                    .copyMemory(from: UnsafeRawBufferPointer(rebasing: bytes[from..<from + width * 4]))
            }
        }
        var next = 0
        func offset() -> Int {
            next += 1
            return next % held * width * 4
        }
        func report(_ name: String, _ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
            let timed = try TimedRuns.measure { repeats in
                try stream.run { e in for _ in 0..<repeats { try body(e) } }
            }
            print(String(format: "%@: GPU median %.3f ms (%.3f to %.3f), wall median %.3f ms (%.3f to %.3f), repeats %d%@", name,
                         timed.gpu.medianMs, timed.gpu.minMs, timed.gpu.maxMs, timed.wall.medianMs, timed.wall.minMs,
                         timed.wall.maxMs, timed.repeats, timed.noisy ? " NOISY" : ""))
        }

        /// One guess to a command buffer, waited for, as a guess is made: the median of 200.
        func alone(_ name: String, _ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
            var gpuMs: [Double] = [], wallMs: [Double] = []
            for i in 0..<210 {
                let time = try stream.run { try body($0) }
                if i >= 10 {
                    gpuMs.append(time.gpuSeconds * 1000)
                    wallMs.append(time.wallSeconds * 1000)
                }
            }
            gpuMs.sort()
            wallMs.sort()
            print(String(format: "%@, one to a command buffer: GPU median %.3f ms (middle 80 %%: %.3f to %.3f), wall median %.3f ms (%.3f to %.3f)",
                         name, gpuMs[100], gpuMs[20], gpuMs[180], wallMs[100], wallMs[20], wallMs[180]))
        }

        // Today's full table: the product, then the best token.
        let matmul = try MatMul(gpu: gpu)
        let argmax = try Argmax(gpu: gpu, columns: weights.outputs)
        let full = { (e: any MTLComputeCommandEncoder) in
            try matmul.encode(e, weights, input: buffer, inputOffset: offset(), output: argmax.scores, outputOffset: 0, rows: 1, path: nil)
            argmax.encode(e)
        }
        try report("full table", full)
        try alone("full table", full)

        var builds: [String] = []
        var built: QuickHead?
        for _ in 0..<4 {
            built = nil  // never two tables at once
            let start = Date()
            let head = try QuickHead(gpu: gpu, weights: weights)
            built = head
            builds.append(String(format: "%.0f ms wall (mean row %.0f ms, rows %.0f ms of GPU)", -start.timeIntervalSinceNow * 1000,
                                 head.buildTimes[0].gpuSeconds * 1000, head.buildTimes[1].gpuSeconds * 1000))
        }
        guard let head = built else { throw ProofFailure("no quick head was built") }
        print("quick head: table \(head.tableBytes) bytes; build: \(builds.joined(separator: "; "))")
        try report("quick head, scan") { try head.encodeScan($0, state: buffer, offset: offset()) }
        try report("quick head, scan + choose") { e in
            try head.encodeScan(e, state: buffer, offset: offset())
            try head.encodeChoose(e)
        }
        try report("quick head, whole guess") { try head.encode($0, state: buffer, offset: offset()) }
        try alone("quick head, whole guess") { try head.encode($0, state: buffer, offset: offset()) }
        try report("full table, again", full)
    }

    // MARK: - Picks

    private struct Simulated: Decodable {
        var pick: Int
        var candidates: [Int]
    }

    private static func check(gpu: GPU, weights: WeightMatrix, rows: [Row], states: Data, sim: URL?) throws {
        let head = try QuickHead(gpu: gpu, weights: weights)
        let simulated = try sim.map { try JSONDecoder().decode([Simulated].self, from: Data(contentsOf: $0)) }
        if let simulated, simulated.count != rows.count { throw ProofFailure("the simulation has other rows") }
        let stream = try CommandStream(gpu: gpu)
        let buffer = try gpu.buffer(bytes: width * 4)
        var picks: [Int] = []
        var candidates = 0, most = 0
        var missing = 0, simMissing = 0, simPicks = 0, simRows = 0, simTotal = 0
        for (i, row) in rows.enumerated() {
            states.withUnsafeBytes {
                UnsafeMutableRawBufferPointer(start: buffer.contents(), count: width * 4)
                    .copyMemory(from: UnsafeRawBufferPointer(rebasing: $0[i * width * 4..<(i + 1) * width * 4]))
            }
            _ = try stream.run { try head.encode($0, state: buffer, offset: 0) }
            picks.append(head.pick)
            let chosen = Set(head.candidates)
            candidates += chosen.count
            most = max(most, chosen.count)
            if !chosen.contains(row.top[0]) { missing += 1 }
            if let simulated {
                let absent = simulated[i].candidates.filter { !chosen.contains($0) }.count
                simMissing += absent
                simTotal += simulated[i].candidates.count
                if absent > 0 { simRows += 1 }
                if simulated[i].pick == head.pick { simPicks += 1 }
            }
        }
        let n = rows.count
        print("\(QuickHead.kept) candidates asked for; table \(head.tableBytes) bytes")
        print(String(format: "candidates: mean %.1f, most %d; llama.cpp's full pick absent from them in %d of %d rows",
                     Double(candidates) / Double(n), most, missing, n))
        if simulated != nil {
            print("against the CPU simulation: same pick in \(simPicks) of \(n); of its \(simTotal) candidates "
                  + "\(simMissing) are not among ours, in \(simRows) rows")
        }
        // Per group: rows, same pick as the full table, rows on the text, ours is the text's token, the full pick is.
        var groups: [String: [Int]] = [:]
        for (row, pick) in zip(rows, picks) {
            for key in ["all", "kind \(row.kind)", "guess \(row.guess)"] {
                var c = groups[key] ?? [0, 0, 0, 0, 0]
                c[0] += 1
                if pick == row.top[0] { c[1] += 1 }
                if row.onText {
                    c[2] += 1
                    if pick == row.real { c[3] += 1 }
                    if row.top[0] == row.real { c[4] += 1 }
                }
                groups[key] = c
            }
        }
        print("| group | rows | same pick % | on-text rows | text's token, quick % | text's token, full % |")
        print("|---|--:|--:|--:|--:|--:|")
        for (key, c) in groups.sorted(by: { $0.key < $1.key }) {
            print(String(format: "| %@ | %d | %.2f | %d | %.2f | %.2f |", key, c[0], 100 * Double(c[1]) / Double(c[0]), c[2],
                         100 * Double(c[3]) / Double(max(1, c[2])), 100 * Double(c[4]) / Double(max(1, c[2]))))
        }
        kept(rows: rows, picks: picks)
    }

    /// Rounds as Bismuth runs them, over states whose chains were fed the text's own tokens: draft four guesses, keep
    /// them up to the first wrong one, take the token the model then gives, and go on from there.
    private static func kept(rows: [Row], picks: [Int]) {
        var texts: [Int: [Int: [(full: Bool, quick: Bool)]]] = [:]
        var kinds: [Int: String] = [:]
        for (row, pick) in zip(rows, picks) {
            texts[row.text, default: [:]][row.position, default: []].append((row.top[0] == row.real, pick == row.real))
            kinds[row.text] = row.kind
        }
        print("| text | rounds, full/quick | guesses kept of those drafted, full % | quick % | tokens a round, full | quick |")
        print("|---|--:|--:|--:|--:|--:|")
        var sums = [0, 0, 0, 0]  // rounds full, rounds quick, kept full, kept quick
        var drafted = [0, 0]
        for (text, positions) in texts.sorted(by: { $0.key < $1.key }) {
            // Only where every position was saved: a round starts where the last one ended.
            guard let first = positions.keys.min(), let end = positions.keys.max(), positions.count == end - first + 1 else { continue }
            var mine = [0, 0, 0, 0]
            for (which, pick) in [\(full: Bool, quick: Bool).full, \(full: Bool, quick: Bool).quick].enumerated() {
                var p = first
                while let chain = positions[p] {
                    let right = chain.prefix { $0[keyPath: pick] }.count
                    mine[which] += 1
                    mine[2 + which] += right
                    drafted[which] += chain.count
                    p += right + 1
                }
            }
            for i in 0..<4 { sums[i] += mine[i] }
            print(String(format: "| %d %@ | %d/%d | %.2f | %.2f | %.3f | %.3f |", text, kinds[text] ?? "?", mine[0], mine[1],
                         100 * Double(mine[2]) / Double(4 * mine[0]), 100 * Double(mine[3]) / Double(4 * mine[1]),
                         1 + Double(mine[2]) / Double(mine[0]), 1 + Double(mine[3]) / Double(mine[1])))
        }
        guard sums[0] > 0, sums[1] > 0 else { return }
        print(String(format: "| all | %d/%d | %.2f | %.2f | %.3f | %.3f |", sums[0], sums[1], 100 * Double(sums[2]) / Double(drafted[0]),
                     100 * Double(sums[3]) / Double(drafted[1]), 1 + Double(sums[2]) / Double(sums[0]), 1 + Double(sums[3]) / Double(sums[1])))
    }
}
