import Accelerate
import Foundation
import llama

/// How often an approximate output head picks what the full table picks, over the states `quickStates` saved. All on the
/// CPU. A token the full table would pick wins the exact rescoring whenever it is among the candidates, so agreement is
/// "the full pick is a candidate", and the approximate pick is the best exact token that is one.

private let width = 5120
/// Tokens to a block; rank levels and quantisation blocks do not cross it.
private let blockTokens = 2048
private let exactKept = 64
private let firstTokensCount = 65_536

/// Which candidates a run measures: the plan's (`first`), or those that looked worth a second run.
private struct Plan {
    /// 1: the plan's candidates. 2: the projections that looked worth more rows. 3: the whole table at 1 bit.
    let round: Int
    var more: Bool { round == 2 }
    var counts: [Int] { round == 1 ? [32, 64, 128, 256] : round == 2 ? [128, 256, 512, 1024] : [32, 64, 128, 256, 512] }
    var ranks: [Int] { more ? [512, 1024, 1536] : [256, 512, 768, 1024] }
    var topRank: Int { ranks[ranks.count - 1] }
    var kept: Int { counts[counts.count - 1] }
    var results: String { ["results.json", "results-more.json", "results-bit.json"][round - 1] }
}

/// The best `size` of the tokens offered to each state: a min-heap per state.
final class Collector: @unchecked Sendable {
    let size: Int
    private var scores: [Float]
    private var ids: [Int32]
    private let s: UnsafeMutableBufferPointer<Float>
    private let i: UnsafeMutableBufferPointer<Int32>

    init(states: Int, size: Int) {
        self.size = size
        scores = []
        ids = []
        s = .allocate(capacity: states * size)
        s.initialize(repeating: -.infinity)
        i = .allocate(capacity: states * size)
        i.initialize(repeating: -1)
    }

    deinit {
        s.deallocate()
        i.deallocate()
    }

    /// `row[t]` is the score of token `first + t` for `state`. Different states may be offered at the same time.
    func offer(state: Int, row: UnsafePointer<Float>, count: Int, first: Int) {
        let heap = s.base + state * size
        let names = i.base + state * size
        for t in 0..<count where row[t] > heap[0] {
            let score = row[t]
            var at = 0
            while true {
                var child = 2 * at + 1
                if child >= size { break }
                if child + 1 < size && heap[child + 1] < heap[child] { child += 1 }
                if heap[child] >= score { break }
                heap[at] = heap[child]
                names[at] = names[child]
                at = child
            }
            heap[at] = score
            names[at] = Int32(first + t)
        }
    }

    /// Token ids, best first; the lower id wins a tie.
    func best(_ state: Int) -> [Int] {
        var found: [(score: Float, id: Int)] = []
        for k in (state * size)..<((state + 1) * size) where i[k] >= 0 { found.append((s[k], Int(i[k]))) }
        found.sort { $0.score > $1.score || ($0.score == $1.score && $0.id < $1.id) }
        return found.map(\.id)
    }
}

/// Weights in blocks of `block`: `bits` bits each, symmetric, with one scale to a block. Returns what a reader would get
/// back. Levels for 2 and 3 bits are the half steps (so that all codes are used); for 4 and 8 bits whole steps.
func quantized(_ values: UnsafeBufferPointer<Float>, block: Int, bits: Int, into out: UnsafeMutableBufferPointer<Float>) {
    if bits == 1 {
        // Signs, with the scale that is closest in the mean: the mean size of the block's weights.
        for start in stride(from: 0, to: values.count, by: block) {
            let range = start..<min(start + block, values.count)
            var total: Float = 0
            for j in range { total += abs(values[j]) }
            let scale = Float(Float16(total / Float(range.count)))
            for j in range { out[j] = values[j] < 0 ? -scale : scale }
        }
        return
    }
    let half = bits <= 3
    let limit = Float((1 << (bits - 1)) - (half ? 0 : 1)) - (half ? 0.5 : 0)
    for start in stride(from: 0, to: values.count, by: block) {
        let range = start..<min(start + block, values.count)
        var largest: Float = 0
        for j in range { largest = max(largest, abs(values[j])) }
        guard largest > 0 else {
            for j in range { out[j] = 0 }
            continue
        }
        var bestScale: Float = 0
        var bestError = Float.infinity
        // With few levels, clipping the largest values gives a smaller error.
        let shrinks: [Float] = bits == 8 ? [1] : bits == 4 ? [1, 0.9, 0.8] : [1, 0.85, 0.7, 0.55, 0.4]
        for shrink in shrinks {
            let scale = largest * shrink / limit
            var error: Float = 0
            for j in range {
                let x = values[j] / scale
                let code = half ? min(max(x.rounded(.down) + 0.5, -limit), limit) : min(max(x.rounded(), -limit), limit)
                let d = code * scale - values[j]
                error += d * d
            }
            if error < bestError { (bestError, bestScale) = (error, scale) }
        }
        let scale = Float(Float16(bestScale))
        for j in range {
            let x = values[j] / scale
            out[j] = (half ? min(max(x.rounded(.down) + 0.5, -limit), limit) : min(max(x.rounded(), -limit), limit)) * scale
        }
    }
}

private func buffer(_ count: Int) -> UnsafeMutableBufferPointer<Float> {
    let b = UnsafeMutableBufferPointer<Float>.allocate(capacity: count)
    b.initialize(repeating: 0)
    return b
}

private func int(_ x: Int) -> __LAPACK_int { __LAPACK_int(x) }

/// out (rows × columns) = a (rows × inner) · b (inner × columns), or · bᵀ; all row-major.
private func multiply(_ a: UnsafePointer<Float>, _ lda: Int, _ b: UnsafePointer<Float>, _ ldb: Int, transposeB: Bool,
                      rows: Int, inner: Int, columns: Int, into out: UnsafeMutablePointer<Float>, _ ldc: Int, add: Bool = false) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transposeB ? CblasTrans : CblasNoTrans, int(rows), int(columns), int(inner), 1, a,
                int(lda), b, int(ldb), add ? 1 : 0, out, int(ldc))
}

/// Eigenvalues (ascending) and eigenvectors (one after another) of a symmetric matrix: all, or the `top` largest.
private func eigen(_ matrix: [Float], top: Int?) throws -> (values: [Float], vectors: [Float]) {
    var a = matrix
    var n = __LAPACK_int(width)
    var lda = n
    var ldz = n
    var found = __LAPACK_int(0)
    var info = __LAPACK_int(0)
    var vl: Float = 0, vu: Float = 0, abstol: Float = 0
    var il = __LAPACK_int(width - (top ?? width) + 1)
    var iu = n
    var jobz = CChar(UInt8(ascii: "V")), range = CChar(UInt8(ascii: top == nil ? "A" : "I")), uplo = CChar(UInt8(ascii: "U"))
    var values = [Float](repeating: 0, count: width)
    var vectors = [Float](repeating: 0, count: width * (top ?? width))
    var support = [__LAPACK_int](repeating: 0, count: 2 * width)
    var work = [Float](repeating: 0, count: 64 * width)
    var lwork = __LAPACK_int(work.count)
    var iwork = [__LAPACK_int](repeating: 0, count: 20 * width)
    var liwork = __LAPACK_int(iwork.count)
    ssyevr_(&jobz, &range, &uplo, &n, &a, &lda, &vl, &vu, &il, &iu, &abstol, &found, &values, &vectors, &ldz, &support,
            &work, &lwork, &iwork, &liwork, &info)
    guard info == 0 else { throw CheckError("eigenvectors failed: \(info)") }
    return (Array(values.prefix(Int(found))), vectors)
}

/// The columns of `vectors`, largest first, as a row-major width × count matrix.
private func columns(_ vectors: [Float], count: Int) -> [Float] {
    let held = vectors.count / width
    var out = [Float](repeating: 0, count: width * count)
    for j in 0..<count {
        for i in 0..<width { out[i * count + j] = vectors[(held - 1 - j) * width + i] }
    }
    return out
}

/// An orthogonal matrix for each level of `size` components, so that the variance is spread within it and the first levels
/// still are a projection of that rank.
private func rotation(_ topRank: Int, level size: Int) -> [Float] {
    var generator = SystemSeeded(state: 20261224)
    var out = [Float](repeating: 0, count: topRank * topRank)
    for level in 0..<(topRank / size) {
        var basis: [[Float]] = []
        while basis.count < size {
            var v = (0..<size).map { _ in Float.random(in: -1...1, using: &generator) }
            for _ in 0..<2 {
                for b in basis {
                    var d: Float = 0
                    vDSP_dotpr(v, 1, b, 1, &d, vDSP_Length(size))
                    var minus = -d
                    vDSP_vsma(b, 1, &minus, v, 1, &v, 1, vDSP_Length(size))
                }
            }
            var norm: Float = 0
            vDSP_svesq(v, 1, &norm, vDSP_Length(size))
            basis.append(v.map { $0 / norm.squareRoot() })
        }
        for i in 0..<size {
            for j in 0..<size { out[(level * size + i) * topRank + level * size + j] = basis[j][i] }
        }
    }
    return out
}

private struct SystemSeeded: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// The output table, dequantised block by block.
struct Table {
    let data: Data
    let tokens: Int
    let rowBytes: Int
    let toFloat: @convention(c) (UnsafeRawPointer?, UnsafeMutablePointer<Float>?, Int64) -> Void

    init(_ file: ModelFile) throws {
        let info = try file.info("output.weight")
        guard info.ne.count == 2, info.ne[0] == width else { throw CheckError("output.weight has another shape") }
        tokens = info.ne[1]
        rowBytes = info.bytes / tokens
        data = try file.data("output.weight")
        toFloat = try require(ggml_get_type_traits(info.type)?.pointee.to_float, "no way to read this type")
    }

    func read(_ first: Int, _ count: Int, into out: UnsafeMutablePointer<Float>) {
        data.withUnsafeBytes { bytes in
            nonisolated(unsafe) let base = bytes.base
            nonisolated(unsafe) let target = out
            let convert = toFloat, rowBytes = rowBytes
            DispatchQueue.concurrentPerform(iterations: count) { r in
                convert(base + (first + r) * rowBytes, target + r * width, Int64(width))
            }
        }
    }
}

/// One candidate to measure: how the table's rows are reduced and what the state is turned into.
private struct Projection {
    let name: String
    /// width × 1024: the reduced table is (W − mean) · left.
    let left: [Float]
    /// states × 1024, row-major.
    var queries: [Float]
    let centred: Bool
}

/// The whole table at few bits a weight.
private struct Coarse {
    let name: String
    let bits: Int
    let block: Int
    let collector: Collector
    let centred: Bool
    let turned: Bool
    let stateBits: Int

    init(name: String, bits: Int, block: Int, kept: Int, states: Int, centred: Bool = false, turned: Bool = false, stateBits: Int = 0) {
        (self.name, self.bits, self.block, self.centred, self.turned, self.stateBits) = (name, bits, block, centred, turned, stateBits)
        collector = Collector(states: states, size: kept)
    }
}

/// A cheap orthogonal turn of a row or a state, which spreads a few large values over many: random signs, then a
/// Walsh-Hadamard transform, within each 256 values.
func turn(_ values: UnsafeMutablePointer<Float>) {
    var generator = SystemSeeded(state: 7)
    for start in stride(from: 0, to: width, by: 256) {
        for i in 0..<256 where generator.next() & 1 == 1 { values[start + i] = -values[start + i] }
        var h = 1
        while h < 256 {
            for block in stride(from: start, to: start + 256, by: 2 * h) {
                for i in block..<(block + h) {
                    let a = values[i], b = values[i + h]
                    (values[i], values[i + h]) = (a + b, a - b)
                }
            }
            h *= 2
        }
        for i in start..<(start + 256) { values[i] /= 16 }
    }
}

private struct Variant {
    let name: String
    let rank: Int
    let collector: Collector
}

private func seconds(_ start: Date) -> String { String(format: "%.1f s", -start.timeIntervalSinceNow) }

private func note(_ text: String) {
    fputs(text + "\n", stderr)
}

/// The saved rows and states, cut down to `perText` positions of each text, evenly spread: the candidate lists of every
/// variant are held at once, and this keeps them in memory.
private func quickRows(_ out: URL, perText: Int) throws -> (rows: [QuickRow], states: [Float]) {
    let all = try JSONDecoder().decode([QuickRow].self, from: Data(contentsOf: out.appendingPathComponent("rows.json")))
    let data = try Data(contentsOf: out.appendingPathComponent("states.f32"), options: .alwaysMapped)
    guard data.count == all.count * width * 4 else { throw CheckError("states.f32 does not match rows.json") }
    var keep: Set<[Int]> = []
    for (text, rows) in Dictionary(grouping: all, by: \.text) {
        let positions = Set(rows.map(\.position)).sorted()
        let count = min(perText, positions.count)
        for i in 0..<count { keep.insert([text, positions[i * positions.count / count]]) }
    }
    let chosen = all.indices.filter { keep.contains([all[$0].text, all[$0].position]) }
    var states = [Float](repeating: 0, count: chosen.count * width)
    data.withUnsafeBytes { bytes in
        let from = bytes.bindMemory(to: Float.self)
        for (to, row) in chosen.enumerated() {
            states.replaceSubrange((to * width)..<((to + 1) * width), with: from[(row * width)..<((row + 1) * width)])
        }
    }
    note("\(chosen.count) of \(all.count) rows, \(keep.count) positions")
    return (chosen.map { all[$0] }, states)
}

func quickEval(modelPath: String, out: URL, round: Int) throws {
    try requireStudyFile(modelPath)
    let plan = Plan(round: round)
    let more = plan.more
    let ranks = plan.ranks, topRank = plan.topRank
    let start = Date()
    let (rows, states) = try quickRows(out, perText: 170)
    let n = rows.count
    let table = try Table(ModelFile(modelPath))
    let v = table.tokens
    let block = buffer(blockTokens * width)
    let scores = buffer(n * blockTokens)
    defer { block.deallocate(); scores.deallocate() }

    func offer(_ collector: Collector, _ scores: UnsafeMutableBufferPointer<Float>, first: Int, count: Int) {
        nonisolated(unsafe) let base = UnsafePointer(scores.base)
        DispatchQueue.concurrentPerform(iterations: n) { s in
            collector.offer(state: s, row: base + s * blockTokens, count: count, first: first)
        }
    }

    // Pass 1: the full table (the truth), the whole table at 2 and 3 bits, the first 64K, and WᵀW.
    let exact = Collector(states: n, size: exactKept)
    let low = Collector(states: n, size: 1)
    var coarse: [Coarse] = []
    if round == 1 {
        coarse = [2, 3].flatMap { bits in
            [32, 64].map { size in Coarse(name: "table \(bits)-bit, blocks of \(size)", bits: bits, block: size, kept: 256, states: n) }
        }
    } else if round == 3 {
        /// Blocks, turned, bits of the state (0: as it is). Turned ones also have the mean row taken off.
        let wanted: [(Int, Bool, Int)] = [(64, false, 0), (64, false, 4), (32, true, 0), (64, true, 0), (256, true, 0), (64, true, 8), (64, true, 4), (256, true, 4)]
        coarse = wanted.map { size, turned, stateBits in
            let how = (turned ? ", less the mean row, turned" : "") + (stateBits > 0 ? ", \(stateBits)-bit state" : "")
            return Coarse(name: "table 1-bit, blocks of \(size)\(how)", bits: 1, block: size, kept: plan.kept, states: n,
                          centred: turned, turned: turned, stateBits: stateBits)
        }
    }
    var turnedStates = states
    if coarse.contains(where: \.turned) {
        turnedStates.withUnsafeMutableBufferPointer { all in
            nonisolated(unsafe) let base = all.base
            DispatchQueue.concurrentPerform(iterations: n) { s in turn(base + s * width) }
        }
    }
    /// The states a candidate is scored with: turned like its rows, and quantised in runs of 256 when it says so.
    var prepared: [[Float]] = coarse.map { $0.turned ? turnedStates : states }
    for (i, candidate) in coarse.enumerated() where candidate.stateBits > 0 {
        let from = prepared[i]
        from.withUnsafeBufferPointer { from in
            prepared[i].withUnsafeMutableBufferPointer { to in
                quantized(from, block: 256, bits: candidate.stateBits, into: to)
            }
        }
    }
    /// The mean row has to be known before the pass that quantises what is left of it.
    var rowMean = [Float](repeating: 0, count: width)
    if coarse.contains(where: \.centred) {
        for first in stride(from: 0, to: v, by: blockTokens) {
            let count = min(blockTokens, v - first)
            table.read(first, count, into: block.base)
            for c in 0..<width {
                var total: Float = 0
                vDSP_sve(block.base + c, width, &total, vDSP_Length(count))
                rowMean[c] += total / Float(v)
            }
        }
    }
    var gram = [Float](repeating: 0, count: width * width)
    var sum = [Float](repeating: 0, count: width)
    let reduced = buffer(blockTokens * width)
    var gramTime = 0.0
    // What building each low-bit table would take on the CPU: reading the full one, and making the rows.
    var readTime = 0.0
    var buildTimes = [Double](repeating: 0, count: coarse.count)
    for first in stride(from: 0, to: v, by: blockTokens) {
        let count = min(blockTokens, v - first)
        let reading = Date()
        table.read(first, count, into: block.base)
        readTime -= reading.timeIntervalSinceNow
        multiply(states, width, block.base, width, transposeB: true, rows: n, inner: width, columns: count,
                 into: scores.base, blockTokens)
        offer(exact, scores, first: first, count: count)
        if first < firstTokensCount { offer(low, scores, first: first, count: min(count, firstTokensCount - first)) }
        let began = Date()
        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, int(width), int(count), 1, block.base, int(width), 1, &gram, int(width))
        gramTime -= began.timeIntervalSinceNow
        for c in 0..<width {
            var total: Float = 0
            vDSP_sve(block.base + c, width, &total, vDSP_Length(count))
            sum[c] += total
        }
        for (number, candidate) in coarse.enumerated() {
            let bits = candidate.bits, size = candidate.block, centred = candidate.centred, turned = candidate.turned
            nonisolated(unsafe) let from = block, to = reduced
            let mean = rowMean
            let building = Date()
            DispatchQueue.concurrentPerform(iterations: count) { r in
                var row = [Float](repeating: 0, count: width)
                for c in 0..<width { row[c] = from[r * width + c] - (centred ? mean[c] : 0) }
                row.withUnsafeMutableBufferPointer { row in
                    if turned { turn(row.base) }
                    quantized(UnsafeBufferPointer(row), block: size, bits: bits,
                              into: UnsafeMutableBufferPointer(rebasing: to[(r * width)..<((r + 1) * width)]))
                }
            }
            buildTimes[number] -= building.timeIntervalSinceNow
            multiply(prepared[number], width, reduced.base, width, transposeB: true, rows: n, inner: width, columns: count,
                     into: scores.base, blockTokens)
            offer(candidate.collector, scores, first: first, count: count)
        }
    }
    reduced.deallocate()
    for (candidate, time) in zip(coarse, buildTimes) {
        note(String(format: "build of %@: reading the table %.1f s, making the rows %.1f s", candidate.name, readTime, time))
    }
    note("pass 1 (full, 2 and 3 bits, WᵀW) after \(seconds(start)); WᵀW alone \(String(format: "%.1f", gramTime)) s")
    for i in 0..<width { for j in 0..<i { gram[i * width + j] = gram[j * width + i] } }
    let mean = sum.map { $0 / Float(v) }
    var centredGram = gram
    for i in 0..<width { for j in 0..<width { centredGram[i * width + j] -= Float(v) * mean[i] * mean[j] } }

    // The truth, checked against llama.cpp's own picks: that the saved states are what its table saw.
    let truth = (0..<n).map { exact.best($0) }
    let same = (0..<n).filter { truth[$0][0] == rows[$0].top[0] }.count
    note("CPU full pick equals llama.cpp's: \(same) of \(n)")

    if round == 3 {
        try report(rows: rows, truth: truth, low: (0..<n).map { low.best($0)[0] }, coarse: coarse, variants: [], plan: plan, tokens: v, out: out)
        note("done after \(seconds(start))")
        return
    }
    var projections: [Projection] = []
    var began = Date()
    for (name, matrix, centred) in more ? [] : [("plain", gram, false), ("centred", centredGram, true)] {
        let left = columns(try eigen(matrix, top: topRank).vectors, count: topRank)
        var queries = [Float](repeating: 0, count: n * topRank)
        multiply(states, width, left, topRank, transposeB: false, rows: n, inner: width, columns: topRank, into: &queries, topRank)
        projections.append(Projection(name: name, left: left, queries: queries, centred: centred))
    }
    note("plain and centred eigenvectors: \(seconds(began))")

    // Weighted by the states' second moment, fitted on the texts of one half and used on the other.
    let fold = rows.map { $0.text % 2 }
    /// The table (W − mean) · l and the queries h · r for a weighting of the state space: `root`·`inverse` is one.
    func weighted(_ root: [Float], _ inverse: [Float]) throws -> (l: [Float], q: [Float]) {
        var half = [Float](repeating: 0, count: width * width)
        multiply(root, width, centredGram, width, transposeB: false, rows: width, inner: width, columns: width, into: &half, width)
        var both = [Float](repeating: 0, count: width * width)
        multiply(half, width, root, width, transposeB: false, rows: width, inner: width, columns: width, into: &both, width)
        let basis = columns(try eigen(both, top: topRank).vectors, count: topRank)
        var l = [Float](repeating: 0, count: width * topRank)
        multiply(root, width, basis, topRank, transposeB: false, rows: width, inner: width, columns: topRank, into: &l, topRank)
        var r = [Float](repeating: 0, count: width * topRank)
        multiply(inverse, width, basis, topRank, transposeB: false, rows: width, inner: width, columns: topRank, into: &r, topRank)
        var q = [Float](repeating: 0, count: n * topRank)
        multiply(states, width, r, topRank, transposeB: false, rows: n, inner: width, columns: topRank, into: &q, topRank)
        return (l, q)
    }
    // Weighted by the states' second moment, fitted on the texts of one half and used on the other. `most` limits the
    // states fitted on, to see how much calibration is needed.
    let fits: [(String, Float, Int)] = more ? [("weighted 0.01", 0.01, n), ("weighted 1000 states", 0.01, 1000)]
        : [("weighted 0.01", 0.01, n), ("weighted 0.1", 0.1, n)]
    for (name, ridge, most) in fits {
        for half in 0...1 {
            began = Date()
            var fit = (0..<n).filter { fold[$0] == half }
            if fit.count > most { fit = (0..<most).map { fit[$0 * fit.count / most] } }
            let h = fit.flatMap { states[($0 * width)..<(($0 + 1) * width)] }
            var moment = [Float](repeating: 0, count: width * width)
            cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, int(width), int(fit.count), 1 / Float(fit.count), h, int(width), 0, &moment, int(width))
            for i in 0..<width { for j in 0..<i { moment[i * width + j] = moment[j * width + i] } }
            var trace: Float = 0
            for i in 0..<width { trace += moment[i * width + i] }
            let lift = ridge * trace / Float(width)
            for i in 0..<width { moment[i * width + i] += lift }
            let (values, vectors) = try eigen(moment, top: nil)
            // root = E diag(√λ) Eᵀ and its inverse, with the eigenvectors as the rows of E.
            func power(_ p: Float) -> [Float] {
                var scaled = vectors
                for k in 0..<width {
                    var factor = powf(max(values[k], lift * 0.5), p)
                    scaled.withUnsafeMutableBufferPointer { b in
                        let row = b.base + k * width
                        vDSP_vsmul(row, 1, &factor, row, 1, vDSP_Length(width))
                    }
                }
                var result = [Float](repeating: 0, count: width * width)
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, int(width), int(width), int(width), 1, scaled, int(width), vectors, int(width), 0,
                            &result, int(width))
                return result
            }
            // A state of half 1 meets the table fitted on half 0, and the other way round.
            var (l, q) = try weighted(power(0.5), power(-0.5))
            for s in 0..<n where fold[s] == half { for c in 0..<topRank { q[s * topRank + c] = 0 } }
            projections.append(Projection(name: "\(name) fit \(half)", left: l, queries: q, centred: true))
            note("\(name), fitted on \(fit.count) states of half \(half): \(seconds(began))")
        }
    }
    if more {
        // No states at all: the layer's states end in a norm with these weights, which is their size by direction.
        began = Date()
        let norm = try ModelFile(modelPath).data("blk.64.nextn.shared_head_norm.weight").withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard norm.count == width else { throw CheckError("shared_head_norm has another shape") }
        var root = [Float](repeating: 0, count: width * width)
        var inverse = root
        let floor = 0.05 * norm.map(abs).reduce(0, +) / Float(width)
        for i in 0..<width {
            root[i * width + i] = max(abs(norm[i]), floor)
            inverse[i * width + i] = 1 / max(abs(norm[i]), floor)
        }
        let (l, q) = try weighted(root, inverse)
        projections.append(Projection(name: "head norm", left: l, queries: q, centred: true))
        note("head norm weighting: \(seconds(began))")
    }

    // Pass 2: the reduced tables. Weighted variants of the two halves share a collector: their states differ.
    let turn = rotation(topRank, level: ranks[0])
    var variants: [String: Variant] = [:]
    var order: [String] = []
    func variant(_ name: String, _ rank: Int) -> Variant {
        let key = "\(name), rank \(rank)"
        if let v = variants[key] { return v }
        let made = Variant(name: name, rank: rank, collector: Collector(states: n, size: plan.kept))
        variants[key] = made
        order.append(key)
        return made
    }
    /// Which states a projection is for: all, or those of the half it was not fitted on.
    let members: [[Int]] = projections.map { p in
        p.name.hasSuffix("fit 0") ? (0..<n).filter { fold[$0] == 1 } : p.name.hasSuffix("fit 1") ? (0..<n).filter { fold[$0] == 0 } : Array(0..<n)
    }
    let queries: [[Float]] = projections.indices.map { p in
        members[p].flatMap { projections[p].queries[($0 * topRank)..<(($0 + 1) * topRank)] }
    }
    let turned: [[Float]] = queries.indices.map { p in
        var out = [Float](repeating: 0, count: queries[p].count)
        multiply(queries[p], topRank, turn, topRank, transposeB: false, rows: members[p].count, inner: topRank, columns: topRank, into: &out, topRank)
        return out
    }
    let projected = buffer(blockTokens * topRank)
    let turnedTable = buffer(blockTokens * topRank)
    let stored = buffer(blockTokens * topRank)
    let centredBlock = buffer(blockTokens * width)
    for first in stride(from: 0, to: v, by: blockTokens) {
        let count = min(blockTokens, v - first)
        table.read(first, count, into: block.base)
        for r in 0..<count {
            vDSP_vsub(mean, 1, block.base + r * width, 1, centredBlock.base + r * width, 1, vDSP_Length(width))
        }
        for (p, projection) in projections.enumerated() {
            let m = members[p].count
            multiply(projection.centred ? centredBlock.base : block.base, width, projection.left, topRank, transposeB: false,
                     rows: count, inner: width, columns: topRank, into: projected.base, topRank)
            multiply(projected.base, topRank, turn, topRank, transposeB: false, rows: count, inner: topRank, columns: topRank,
                     into: turnedTable.base, topRank)
            let name = projection.name.components(separatedBy: " fit ")[0]
            var kinds: [(String, Int, Bool)] = more ? [("4-bit rotated", 4, true)] : [("8-bit", 8, false), ("4-bit", 4, false), ("4-bit rotated", 4, true)]
            if name == "centred" { kinds.append(("float", 32, false)) }
            for (label, bits, rotate) in kinds {
                let source = rotate ? turnedTable : projected
                if bits == 32 {
                    stored.base.update(from: source.base, count: count * topRank)
                } else {
                    nonisolated(unsafe) let from = source, to = stored
                    // 8 bits: one scale to a row (of each level of 256). 4 bits: one to 32 weights.
                    DispatchQueue.concurrentPerform(iterations: count) { r in
                        quantized(UnsafeBufferPointer(rebasing: from[(r * topRank)..<((r + 1) * topRank)]), block: bits == 8 ? 256 : 32, bits: bits,
                                  into: UnsafeMutableBufferPointer(rebasing: to[(r * topRank)..<((r + 1) * topRank)]))
                    }
                }
                let q = rotate ? turned[p] : queries[p]
                var done = 0
                for rank in ranks {
                    q.withUnsafeBufferPointer { q in
                        multiply(q.base + done, topRank, stored.base + done, topRank, transposeB: true, rows: m,
                                 inner: rank - done, columns: count, into: scores.base, blockTokens, add: done > 0)
                    }
                    done = rank
                    let collector = variant("\(name) \(label)", rank).collector
                    nonisolated(unsafe) let base = UnsafePointer(scores.base)
                    let list = members[p]
                    DispatchQueue.concurrentPerform(iterations: m) { s in
                        collector.offer(state: list[s], row: base + s * blockTokens, count: count, first: first)
                    }
                }
            }
        }
        if first % (blockTokens * 20) == 0 { note("pass 2: token \(first) after \(seconds(start))") }
    }
    projected.deallocate(); turnedTable.deallocate(); stored.deallocate(); centredBlock.deallocate()

    try report(rows: rows, truth: truth, low: (0..<n).map { low.best($0)[0] },
               coarse: coarse, variants: try order.map { try require(variants[$0], "no variant \($0)") }, plan: plan, tokens: v, out: out)
    note("done after \(seconds(start))")
}

/// Per state: how deep in a candidate list each of the exact best tokens sits.
private func picks(_ truth: [Int], _ candidates: [Int], _ candidateCounts: [Int]) -> [Int: Int] {
    var place: [Int: Int] = [:]
    for (i, id) in candidates.enumerated() { place[id] = i }
    let found = Dictionary(uniqueKeysWithValues: truth.enumerated().compactMap { i, id in place[id].map { (i, $0) } })
    // For each candidate count, the best exact token that is a candidate; -1 when none of the exact best 64 is.
    return Dictionary(uniqueKeysWithValues: candidateCounts.map { k in
        (k, found.filter { $0.value < k }.keys.min().map { truth[$0] } ?? -1)
    })
}

private struct Result: Codable {
    var name: String
    var rank: Int
    var candidates: Int
    var bytes: Int
    var memory: Int
    /// [kind or guess: [rows, same as full, rows on the text, pick is the text's token, full pick is the text's token]]
    var groups: [String: [Int]]
}

private func report(rows: [QuickRow], truth: [[Int]], low: [Int], coarse: [Coarse], variants: [Variant],
                    plan: Plan, tokens v: Int, out: URL) throws {
    let n = rows.count
    let rowBytes = 4200
    func groups(_ pick: (Int) -> Int) -> [String: [Int]] {
        var all: [String: [Int]] = [:]
        for s in 0..<n {
            let row = rows[s], p = pick(s), full = truth[s][0]
            for key in ["all", row.kind, "guess \(row.guess)"] {
                var c = all[key] ?? [0, 0, 0, 0, 0]
                c[0] += 1
                if p == full { c[1] += 1 }
                if row.onText {
                    c[2] += 1
                    if p == row.real { c[3] += 1 }
                    if full == row.real { c[4] += 1 }
                }
                all[key] = c
            }
        }
        return all
    }
    var results: [Result] = []
    results.append(Result(name: "full table", rank: 0, candidates: 0, bytes: v * rowBytes, memory: 0, groups: groups { truth[$0][0] }))
    results.append(Result(name: "first 64K ids", rank: 0, candidates: 0, bytes: firstTokensCount * rowBytes, memory: 0, groups: groups { low[$0] }))
    for candidate in coarse {
        let name = candidate.name, bits = candidate.bits, size = candidate.block, collector = candidate.collector
        let lists = (0..<n).map { collector.best($0) }
        let table = v * (width * bits / 8 + width / size * 2)
        results.append(Result(name: name, rank: 0, candidates: 0, bytes: table, memory: table, groups: groups { lists[$0][0] }))
        let chosen = (0..<n).map { picks(truth[$0], lists[$0], plan.counts) }
        for k in plan.counts {
            results.append(Result(name: name + " + exact", rank: 0, candidates: k, bytes: table + k * rowBytes, memory: table,
                                  groups: groups {
                                      guard let pick = chosen[$0][k] else { preconditionFailure("no pick for \(k) candidates") }
                                      return pick
                                  }))
        }
    }
    for variant in variants {
        let chosen = (0..<n).map { picks(truth[$0], variant.collector.best($0), plan.counts) }
        let r = variant.rank
        // The reduced table with its scales, and the projection that makes the query, held as f16.
        let table = variant.name.hasSuffix("8-bit") ? v * (r + r / 256 * 2) : variant.name.hasSuffix("float") ? v * r * 4 : v * (r / 2 + r / 32 * 2)
        let projection = width * r * 2
        // The weighted variants need a second projection, for the query.
        for k in plan.counts {
            results.append(Result(name: variant.name, rank: r, candidates: k, bytes: table + projection + k * rowBytes,
                                  memory: table + projection, groups: groups {
                                      guard let pick = chosen[$0][k] else { preconditionFailure("no pick for \(k) candidates") }
                                      return pick
                                  }))
        }
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(results).write(to: out.appendingPathComponent(plan.results))
}
