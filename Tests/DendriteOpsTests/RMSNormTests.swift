import Metal
import Testing
import DendriteMetal
import DendriteOps

private func referenceNorm(_ x: [Float], weight: [Float], rows: Int) -> [Float] {
    let width = weight.count
    var out = [Float](repeating: 0, count: rows * width)
    for r in 0..<rows {
        let row = x[r * width..<(r + 1) * width]
        let mean = row.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(width)
        let scale = Float(1 / (mean + 1e-6).squareRoot())
        for i in 0..<width { out[r * width + i] = x[r * width + i] * scale * weight[i] }
    }
    return out
}

@Suite struct RMSNormTests {
    @Test(arguments: [1, 5, 17], [256, 5120, 6148])
    func normMatchesSwift(rows: Int, width: Int) throws {
        let gpu = try GPU()
        let norm = try RMSNorm(gpu: gpu)
        var random = SeededFloats(state: 1)
        let x = random.floats(rows * width, scale: 3)
        let weight = random.floats(width, scale: 2)
        let input = try floatBuffer(gpu, x)
        let weights = try floatBuffer(gpu, weight)
        let output = try gpu.buffer(bytes: rows * width * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            norm.encode(e, input: input, weight: weights, output: output, rows: rows, width: width, epsilon: 1e-6)
        }
        #expect(relativeError(floats(output, count: rows * width), referenceNorm(x, weight: weight, rows: rows)) < 1e-5)
    }

    @Test func residualIsAddedFirstAndKept() throws {
        let gpu = try GPU()
        let norm = try RMSNorm(gpu: gpu)
        var random = SeededFloats(state: 2)
        let (rows, width) = (5, 5120)
        let x = random.floats(rows * width), r = random.floats(rows * width), weight = random.floats(width)
        let input = try floatBuffer(gpu, x), residual = try floatBuffer(gpu, r), weights = try floatBuffer(gpu, weight)
        let sum = try gpu.buffer(bytes: rows * width * 4)
        let output = try gpu.buffer(bytes: rows * width * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            norm.encode(e, input: input, adding: residual, sum: sum, weight: weights, output: output,
                        rows: rows, width: width, epsilon: 1e-6)
        }
        let added = zip(x, r).map(+)
        #expect(floats(sum, count: rows * width) == added)
        #expect(relativeError(floats(output, count: rows * width), referenceNorm(added, weight: weight, rows: rows)) < 1e-5)
    }
}
