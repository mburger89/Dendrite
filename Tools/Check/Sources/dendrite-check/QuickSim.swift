import Accelerate
import Foundation

/// The quick head's candidates and pick worked out on the CPU, from ggml's own reading of the table and Accelerate's
/// products, for the GPU kernels to be checked against (`dendrite-proof quickhead --part check --sim`): one bit a weight
/// with a scale to 256, less the mean row, turned, a 4-bit state scaled so that nothing clips, the best 128.
func quickSim(modelPath: String, out: URL) throws {
    try requireStudyFile(modelPath)
    let width = 5120, blockTokens = 2048, kept = 128
    let states = try Data(contentsOf: out.appendingPathComponent("states.f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let n = states.count / width
    let table = try Table(ModelFile(modelPath))
    var block = [Float](repeating: 0, count: blockTokens * width)
    var reduced = block
    var mean = [Float](repeating: 0, count: width)
    for first in stride(from: 0, to: table.tokens, by: blockTokens) {
        let count = min(blockTokens, table.tokens - first)
        block.withUnsafeMutableBufferPointer { table.read(first, count, into: $0.baseAddress!) }
        for c in 0..<width {
            var total: Float = 0
            block.withUnsafeBufferPointer { vDSP_sve($0.baseAddress! + c, width, &total, vDSP_Length(count)) }
            mean[c] += total / Float(table.tokens)
        }
    }
    var queries = states
    queries.withUnsafeMutableBufferPointer { all in
        nonisolated(unsafe) let base = all.baseAddress!
        DispatchQueue.concurrentPerform(iterations: n) { s in
            turn(base + s * width)
            // As the kernel has it: in runs of 256, the largest value is code 7, and nothing is rounded but the codes.
            for start in stride(from: s * width, to: (s + 1) * width, by: 256) {
                var peak: Float = 0
                for i in start..<(start + 256) { peak = max(peak, abs(base[i])) }
                let scale = peak > 0 ? peak / 7 : 1
                for i in start..<(start + 256) { base[i] = (base[i] / scale).rounded(.toNearestOrEven) * scale }
            }
        }
    }
    let exact = Collector(states: n, size: 64), rough = Collector(states: n, size: kept)
    var scores = [Float](repeating: 0, count: n * blockTokens)
    for first in stride(from: 0, to: table.tokens, by: blockTokens) {
        let count = min(blockTokens, table.tokens - first)
        block.withUnsafeMutableBufferPointer { table.read(first, count, into: $0.baseAddress!) }
        func score(_ q: [Float], _ rows: [Float], _ collector: Collector) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, __LAPACK_int(n), __LAPACK_int(count), __LAPACK_int(width), 1,
                        q, __LAPACK_int(width), rows, __LAPACK_int(width), 0, &scores, __LAPACK_int(blockTokens))
            scores.withUnsafeBufferPointer { s in
                nonisolated(unsafe) let base = s.baseAddress!
                DispatchQueue.concurrentPerform(iterations: n) { i in
                    collector.offer(state: i, row: base + i * blockTokens, count: count, first: first)
                }
            }
        }
        score(states, block, exact)
        reduced.withUnsafeMutableBufferPointer { out in
            block.withUnsafeBufferPointer { from in
                nonisolated(unsafe) let to = out, from = from
                let mean = mean
                DispatchQueue.concurrentPerform(iterations: count) { r in
                    var row = [Float](repeating: 0, count: width)
                    for c in 0..<width { row[c] = from[r * width + c] - mean[c] }
                    row.withUnsafeMutableBufferPointer { row in
                        turn(row.baseAddress!)
                        quantized(UnsafeBufferPointer(row), block: 256, bits: 1,
                                  into: UnsafeMutableBufferPointer(rebasing: to[(r * width)..<((r + 1) * width)]))
                    }
                }
            }
        }
        score(queries, reduced, rough)
    }
    struct Simulated: Encodable {
        var pick: Int
        var candidates: [Int]
    }
    let results = (0..<n).map { s in
        let candidates = rough.best(s)
        let among = Set(candidates)
        return Simulated(pick: exact.best(s).first { among.contains($0) } ?? -1, candidates: candidates)
    }
    try JSONEncoder().encode(results).write(to: out.appendingPathComponent("sim.json"))
}
