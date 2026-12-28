import Foundation
import llama

struct TimingResult: Encodable {
    let piece: String
    let rows: Int
    let depth: Int
    /// Pending delta-net tokens run again before the rows, as after a round that kept them.
    let replay: Int
    /// "captured" or "noise".
    let input: String
    let medianMs: Double
    let minMs: Double
    let maxMs: Double
    let runs: Int
    /// (max − min) / median of the runs, how often the set was timed, and whether it stayed over 5 %.
    let spread: Double
    let attempts: Int
    let noisy: Bool
    /// Repeats in one graph, and copies of the weights they take turns on.
    let repeats: Int
    let copies: Int

    var json: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return String(decoding: (try? encoder.encode(self)) ?? Data(), as: UTF8.self)
    }
}

/// Repeatable numbers in ±scale; their size does not change what a run costs.
func noise(_ count: Int, scale: Float = 1, seed: UInt64 = 1) -> [Float] {
    var state = seed &* 0x9E37_79B9_7F4A_7C15 | 1
    return (0..<count).map { _ in
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return (Float(state >> 40) / Float(1 << 23) - 1) * scale
    }
}

/// Seconds of one run of `body`.
func seconds(_ body: () throws -> Void) rethrows -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    try body()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
}

func summary(_ times: [Double]) -> (median: Double, min: Double, max: Double) {
    let sorted = times.sorted()
    let middle = sorted.count / 2
    let median = sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
    return (median, sorted[0], sorted[sorted.count - 1])
}

/// One set of runs, timed again while (max − min) / median is over 5 %, at most three times; `noisy` when the tightest
/// set still is.
func steady(_ measure: () throws -> [Double]) rethrows -> (times: [Double], spread: Double, attempts: Int, noisy: Bool) {
    func spread(_ times: [Double]) -> Double {
        let s = summary(times)
        return (s.max - s.min) / s.median
    }
    var times = try measure()
    var tightest = spread(times)
    precondition(tightest < .infinity, "the first set of runs has no spread: its median time is zero")
    var attempts = 1
    while tightest > 0.05 && attempts < 3 {
        attempts += 1
        let again = try measure()
        let s = spread(again)
        if s < tightest { (times, tightest) = (again, s) }
    }
    return (times, tightest, attempts, tightest > 0.05)
}

/// The repeats to probe next, or nil when a run is long enough. A run should last 0.105 s; a step grows at most eightfold,
/// so that one probe that came out too short cannot make a graph that runs for seconds.
func nextRepeats(_ repeats: Int, probe: Double, most: Int) -> Int? {
    guard probe < 0.105, repeats < most else { return nil }
    let wanted = Int((Double(repeats) * 0.125 / probe).rounded(.up))
    return min(most, repeats * 8, max(repeats + 1, wanted))
}

/// A piece with its weights and caches loaded, ready to be chained into a graph any number of times.
final class Piece {
    let name: String
    let rows: Int
    let depth: Int
    let replay: Int
    let copies: Int
    private let input: String
    private let metal: Metal
    private let stores: [Store]
    /// Adds repeat `i` to the graph: from the previous repeat's output (nil for the first) to this one's.
    private let add: (Graph, Int, Tensor?) throws -> Tensor
    /// Room in the graph for one repeat's tensors.
    private var nodes: Int { name == "output" || name.hasPrefix("matmul:") ? 8 : 256 }
    /// Enough for the smallest matrix to fill 100 ms.
    private var mostRepeats: Int { nodes == 8 ? 50_000 : 4000 }

    /// `captures` is the folder `capture` wrote: the delta-net then runs on a case's input and state (c1, c5 or c512 by the
    /// number of rows, r5 when tokens are replayed) instead of noise.
    init(_ name: String, rows: Int, depth: Int, replay: Int?, file: ModelFile, metal: Metal, captures: URL? = nil) throws {
        self.name = name
        self.rows = rows
        self.depth = depth
        self.metal = metal
        let replayed = replay ?? (name == "deltanet" && (2...DeltaCache.slots).contains(rows) ? rows : 0)
        self.replay = replayed
        input = name == "deltanet" && captures != nil ? "captured" : "noise"
        let shape = try ModelShape(file.optionalUint)
        let width = shape.width
        let weightStore = try Store(maxTensors: 65536), cacheStore = try Store()
        var stores = [weightStore, cacheStore]
        let cells = max(1024, (depth + rows + 511) / 256 * 256)

        func weights(_ names: [String]) throws -> [Weights] {
            try Weights.load(file, names, copies: Weights.copies(file, names), into: weightStore, metal)
        }
        func attentionCaches(_ count: Int) throws -> [AttentionCache] {
            let caches = try (0..<count).map { _ in try AttentionCache(cacheStore, cells: cells) }
            try cacheStore.allocate(metal)
            let stored = noise(1024 * depth, scale: 0.5).map { Float16($0) }
            if depth > 0 {
                for cache in caches {
                    upload(stored, to: cache.k)
                    upload(stored, to: cache.v)
                }
            }
            return caches
        }
        /// A later repeat's input: the piece's own input, tied to the previous output so that repeats run one after
        /// the other, as layers do.
        func chained(_ g: Graph, _ input: [Float], _ ne: [Int], _ previous: Tensor?) throws -> Tensor {
            let x = try g.input(GGML_TYPE_F32, ne, input)
            guard let previous else { return x }
            return ggml_add(g.context, x, ggml_view_1d(g.context, previous, 1, 0))
        }

        switch name {
        case "deltanet":
            let sets = try weights(LayerTensors.deltaNet())
            let caches = try sets.map { _ in try DeltaCache(cacheStore, shape) }
            try cacheStore.allocate(metal)
            for cache in caches {
                upload(noise(Int(ggml_nelements(cache.state)), scale: 0.01), to: cache.state)
                for t in [cache.conv, cache.k, cache.v, cache.decayBeta] {
                    upload(noise(Int(ggml_nelements(t)), scale: 0.01, seed: 2), to: t)
                }
            }
            var captured: [Float]?
            if let captures {
                let label = replayed > 0 ? "r5" : "c\(rows)"
                let saved = try CapturedCase(captures.appendingPathComponent(label))
                guard saved.index.rows == rows else { throw CheckError("no captured case with \(rows) rows") }
                captured = try saved.values("0.input")
                for cache in caches { try restore(cache, from: saved, replay: replayed) }
            }
            copies = sets.count
            let input = captured ?? noise(width * rows)
            add = { g, i, previous in
                // Every repeat takes the same input; the previous output, times zero, only puts the repeats in line.
                var x = try g.input(GGML_TYPE_F32, [width, rows], input)
                if let previous { x = ggml_add(g.context, x, ggml_scale(g.context, ggml_view_1d(g.context, previous, 1, 0), 0)) }
                var steps: [String: Tensor] = [:]
                return try deltaNetLayer(g, sets[i % sets.count], x, caches[i % sets.count], replay: replayed, steps: &steps)
            }
        case "attention":
            let sets = try weights(LayerTensors.attention())
            let caches = try attentionCaches(sets.count)
            let rope = try Rope(file)
            copies = sets.count
            let input = noise(width * rows)
            add = { g, i, previous in
                let x = try previous ?? g.input(GGML_TYPE_F32, [width, rows], input)
                var steps: [String: Tensor] = [:]
                return try attentionLayer(g, sets[i % sets.count], x, caches[i % sets.count], depth: depth, rope, steps: &steps)
            }
        case "mtp":
            let index = try shape.requiredGuessingLayer()
            let sets = try weights(LayerTensors.mtp(index))
            let embeddingStore = try Store()
            let embeddings = try Weights.load(file, ["token_embd.weight"], copies: 1, into: embeddingStore, metal)[0]["token_embd.weight"]
            stores.append(embeddingStore)
            let caches = try attentionCaches(sets.count)
            let rope = try Rope(file)
            copies = sets.count
            let input = noise(width * rows)
            let tokens = (0..<rows).map { Int32(1000 + $0) }
            add = { g, i, previous in
                let h = try previous ?? g.input(GGML_TYPE_F32, [width, rows], input)
                var steps: [String: Tensor] = [:]
                return try mtpLayer(g, sets[i % sets.count], embeddings: embeddings, tokens: tokens, h: h, caches[i % sets.count],
                                    depth: depth, rope, index: index, steps: &steps)
            }
        case "output":
            let sets = try weights(LayerTensors.output(file.has))
            copies = sets.count
            let input = noise(width * rows)
            add = { g, i, previous in
                var steps: [String: Tensor] = [:]
                return outputTable(g, sets[i % sets.count], try chained(g, input, [width, rows], previous), steps: &steps)
            }
        default:
            guard name.hasPrefix("matmul:") else { throw CheckError("unknown piece \(name)") }
            let tensor = String(name.dropFirst("matmul:".count))
            let sets = try weights([tensor])
            copies = sets.count
            let columns = try file.info(tensor).ne[0]
            let input = noise(columns * rows)
            add = { g, i, previous in
                ggml_mul_mat(g.context, sets[i % sets.count][tensor], try chained(g, input, [columns, rows], previous))
            }
        }
        self.stores = stores
    }

    private func graph(repeats: Int) throws -> Graph {
        let g = try Graph(metal, maxNodes: repeats * nodes + 256)
        var previous: Tensor?
        for i in 0..<repeats { previous = try add(g, i, previous) }
        g.keep(try require(previous, "no repeats, so no result to keep"))
        try g.allocate()
        return g
    }

    /// Times one repeat: as many in a graph as make a run last 100 ms or more.
    func time(runs: Int = 9) throws -> TimingResult {
        var repeats = 1
        while true {
            fputs("\(name) rows \(rows) depth \(depth): building \(repeats) repeats\n", stderr)
            let g = try graph(repeats: repeats)
            // The first runs compile pipelines and bring the memory in.
            for _ in 0..<2 { try g.compute(metal) }
            /// One run, its inputs put back outside the clock.
            func run() throws -> Double {
                g.load()
                return try seconds { try g.execute(metal) }
            }
            let probe = try run()
            // Said as it goes, so that a graph that hangs can be told from the one before.
            fputs("\(name) rows \(rows) depth \(depth): \(repeats) repeats, run \(Int(probe * 1000)) ms\n", stderr)
            if let more = nextRepeats(repeats, probe: probe, most: mostRepeats) {
                repeats = more
                continue
            }
            let set = try steady { try (0..<runs).map { _ in try run() } }
            let s = summary(set.times)
            let ms = 1000 / Double(repeats)
            return TimingResult(piece: name, rows: rows, depth: depth, replay: replay, input: input, medianMs: s.median * ms, minMs: s.min * ms,
                                maxMs: s.max * ms, runs: runs, spread: set.spread,
                                attempts: set.attempts, noisy: set.noisy, repeats: repeats, copies: copies)
        }
    }
}
