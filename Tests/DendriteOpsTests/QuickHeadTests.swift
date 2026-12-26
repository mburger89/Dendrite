import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

/// A made-up table as a GGUF file: `outputs` rows of `inputs` weights, a common part in every row so that the mean
/// row matters. Q6_K or BF16.
private func madeUpTable(_ type: TensorType = .q6_K, inputs: Int, outputs: Int) throws -> (file: GGUFFile, rows: [[Float]]) {
    var random = SeededFloats(state: 11)
    var bytes: [UInt8] = []
    if type == .bf16 {
        let common = random.floats(inputs)
        for _ in 0..<outputs { bytes += bf16Bytes(common.map { $0 + random.next() }) }
    } else {
        for _ in 0..<(outputs * inputs / 256) {
            var block = [UInt8](repeating: 0, count: 210)
            for i in 0..<192 { block[i] = UInt8((random.next() + 1) * 127.9) }
            for i in 0..<16 { block[192 + i] = UInt8(bitPattern: Int8(random.next() * 100)) }
            let d = Float16(0.0004).bitPattern
            block[208] = UInt8(d & 255)
            block[209] = UInt8(d >> 8)
            bytes += block
        }
    }
    let file = try matrixFile(type, inputs: inputs, outputs: outputs, bytes: bytes)
    let values = unpack(type, bytes)
    return (file, stride(from: 0, to: values.count, by: inputs).map { Array(values[$0..<($0 + inputs)]) })
}

/// The upper halves of floats, as a file holds BF16.
private func bf16Bytes(_ values: [Float]) -> [UInt8] {
    values.flatMap { [UInt8(truncatingIfNeeded: $0.bitPattern >> 16), UInt8(truncatingIfNeeded: $0.bitPattern >> 24)] }
}

/// The turn, in plain Swift.
private func turned(_ values: [Float], _ signs: [UInt32]) -> [Float] {
    var v = values.enumerated().map { i, x in signs[i / 32] >> (i % 32) & 1 == 1 ? -x : x }
    for start in stride(from: 0, to: v.count, by: 256) {
        var h = 1
        while h < 256 {
            for from in stride(from: start, to: start + 256, by: 2 * h) {
                for i in from..<(from + h) { (v[i], v[i + h]) = (v[i] + v[i + h], v[i] - v[i + h]) }
            }
            h *= 2
        }
        for i in start..<(start + 256) { v[i] /= 16 }
    }
    return v
}

/// The reduced row the kernels should make: per block its scale and its signs.
private func reduced(_ row: [Float]) -> (scales: [Float], negative: [Bool]) {
    let block = 256
    var scales: [Float] = []
    for start in stride(from: 0, to: row.count, by: block) {
        scales.append(Float(Float16(row[start..<(start + block)].reduce(0) { $0 + abs($1) } / Float(block))))
    }
    return (scales, row.map { $0 < 0 })
}

@Test(arguments: [TensorType.q6_K, .bf16])
func quickHeadBuildAndGuessMatchPlainSwift(type: TensorType) throws {
    let inputs = 1024, outputs = 1000  // Not a multiple of 32: the last brick is part full.
    let (file, rows) = try madeUpTable(type, inputs: inputs, outputs: outputs)
    let gpu = try GPU()
    let weights = try WeightMatrix(gpu: gpu, file: file, name: "w")
    let head = try QuickHead(gpu: gpu, weights: weights)
    let block = 256, kept = QuickHead.kept

    var mean = [Float](repeating: 0, count: inputs)
    for row in rows { for i in 0..<inputs { mean[i] += row[i] / Float(outputs) } }
    let signs = QuickHead.signs(runs: inputs / 256)
    let want = rows.map { row in reduced(turned(zip(row, mean).map(-), signs)) }

    // The table: every sign but those of weights that are next to nothing, and every scale.
    let bytes = head.tableContents
    let steps = 2, blockBytes = 64 + 512 * steps, blocks = inputs / block
    var wrongSigns = 0, largestScaleError: Float = 0
    for t in 0..<outputs {
        for b in 0..<blocks {
            let start = (t / 32 * blocks + b) * blockBytes
            let scale = Float(bytes.loadUnaligned(fromByteOffset: start + 2 * (t % 32), as: Float16.self))
            largestScaleError = max(largestScaleError, abs(scale - want[t].scales[b]) / want[t].scales[b])
            for w in 0..<(4 * steps) {
                let word = bytes.loadUnaligned(fromByteOffset: start + 64 + w / 4 * 512 + 16 * (t % 32) + 4 * (w % 4), as: UInt32.self)
                for i in 0..<32 where (word >> i & 1 == 1) != want[t].negative[b * block + 32 * w + i] { wrongSigns += 1 }
            }
        }
    }
    #expect(largestScaleError < 2e-3)
    #expect(wrongSigns <= outputs * inputs / 100_000)

    // Guesses: the scores against plain Swift's, the candidates against its best, the pick against the exact rows.
    var random = SeededFloats(state: 5)
    let stream = try CommandStream(gpu: gpu)
    var normal: [Float] = []
    for _ in 0..<5 {
        let state = random.floats(inputs)
        let buffer = try floatBuffer(gpu, state)
        _ = try stream.run { try head.encode($0, state: buffer, offset: 0) }
        normal = state

        let turnedState = turned(state, signs)
        var codes: [Float] = []
        for start in stride(from: 0, to: inputs, by: 256) {
            let run = turnedState[start..<(start + 256)]
            let scale = run.map(abs).max()! / 7
            codes += run.map { ($0 / scale).rounded(.toNearestOrEven) * scale }
        }
        let scores = want.map { row in
            (0..<inputs).reduce(Float(0)) { $0 + (row.negative[$1] ? -1 : 1) * row.scales[$1 / block] * codes[$1] }
        }
        let got = head.approximateScores
        let spread = scores.map(abs).max()!
        #expect(zip(got, scores).allSatisfy { abs($0 - $1) < 2e-3 * spread })

        let candidates = Set(head.candidates)
        #expect(candidates.count == head.candidates.count && candidates.count >= kept)
        // Every one of the best by the plain scores, but for those level with the last.
        let ranked = scores.sorted(by: >)
        #expect((0..<outputs).allSatisfy { scores[$0] <= ranked[kept - 1] + 4e-3 * spread || candidates.contains($0) })
        let exact = rows.map { row in zip(row, state).reduce(Float(0)) { $0 + $1.0 * $1.1 } }
        #expect(head.pick == candidates.max { exact[$0] < exact[$1] })
    }

    // A state of zeros scores every token alike, so all of them are in the first bin: far more than there is room for.
    func guess(_ state: [Float]) throws -> (pick: Int, score: Float, candidates: Set<Int>) {
        let buffer = try floatBuffer(gpu, state)
        _ = try stream.run { try head.encode($0, state: buffer, offset: 0) }
        return (head.pick, head.pickScore, Set(head.candidates))
    }
    let before = try guess(normal)
    let zero = try guess([Float](repeating: 0, count: inputs))
    #expect(head.candidates.count == 4 * kept && zero.candidates.count == 4 * kept)
    #expect(zero.score == 0 && zero.candidates.contains(zero.pick))
    let after = try guess(normal)
    #expect(after.pick == before.pick && after.score == before.score && after.candidates == before.candidates)
}

/// The model keeps resident every buffer made through `gpu` while it collects: the head's own and no more.
@Test func quickHeadNotesOnlyWhatAGuessUses() throws {
    let (file, _) = try madeUpTable(inputs: 1024, outputs: 1000)
    let gpu = try GPU()
    let weights = try WeightMatrix(gpu: gpu, file: file, name: "w")
    gpu.startCollecting()
    let head = try QuickHead(gpu: gpu, weights: weights)
    let noted = gpu.stopCollecting()
    #expect(noted.map { ObjectIdentifier($0) }.sorted() == head.buffers.map { ObjectIdentifier($0) }.sorted(),
            "noted \(noted.map(\.length)), the head's \(head.buffers.map(\.length))")
}

/// BF16 has a float's range and the reduced table's scales are halves: a value beyond them must not become infinity
/// there, and the exact rows must take it as it is.
@Test func quickHeadTakesBF16ValuesBeyondAHalf() throws {
    let inputs = 1024, outputs = 1000, huge = 123
    var random = SeededFloats(state: 3)
    var rows = (0..<outputs).map { _ in random.floats(inputs) }
    rows[huge] = (0..<inputs).map { $0 % 2 == 0 ? 0x1p24 : -0x1p24 }
    let file = try matrixFile(.bf16, inputs: inputs, outputs: outputs, bytes: rows.flatMap(bf16Bytes))
    let gpu = try GPU()
    let head = try QuickHead(gpu: gpu, weights: WeightMatrix(gpu: gpu, file: file, name: "w"))

    let bytes = head.tableContents, blocks = inputs / 256, blockBytes = 64 + 1024
    let scales = (0..<outputs).flatMap { t in
        (0..<blocks).map { b in
            Float(bytes.loadUnaligned(fromByteOffset: (t / 32 * blocks + b) * blockBytes + 2 * (t % 32), as: Float16.self))
        }
    }
    #expect(scales.allSatisfy { $0.isFinite })

    // A state along the huge row, so that it is the best by far.
    let state = rows[huge].map { $0 * 0x1p-24 }
    let stream = try CommandStream(gpu: gpu)
    let buffer = try floatBuffer(gpu, state)
    _ = try stream.run { try head.encode($0, state: buffer, offset: 0) }
    #expect(head.approximateScores.allSatisfy { $0.isFinite })
    #expect(head.pick == huge)
    #expect(head.pickScore == Float(inputs) * 0x1p24)
}

/// Q6_K and BF16, in rows of a multiple of 1,024 weights.
@Test(arguments: [(TensorType.q6_K, 1024, true), (.bf16, 1024, true), (.bf16, 2560, false), (.q6_K, 256, false),
                  (.q8_0, 1024, false), (.f32, 1024, false)])
func quickHeadSaysWhatItTakes(type: TensorType, inputs: Int, taken: Bool) throws {
    let outputs = 64
    let bytes = [UInt8](repeating: 0, count: inputs / type.blockElements * type.blockBytes * outputs)
    let file = try matrixFile(type, inputs: inputs, outputs: outputs, bytes: bytes)
    let gpu = try GPU()
    let weights = try WeightMatrix(gpu: gpu, file: file, name: "w")
    #expect(QuickHead.takes(weights) == taken)
    if !taken { #expect(throws: MatMulError.self) { _ = try QuickHead(gpu: gpu, weights: weights) } }
}
