import Accelerate
import DendriteOps

/// The delta-net step written out plainly on the CPU, one token at a time, to check the kernels against.
/// It only ever sees the rows that are given to it, so "what the state would be had the rejected rows never
/// existed" is a copy of it that was not given them.
struct DeltaNetReference {
    let shape: DeltaNetShape
    let weights: DeltaNetWeights
    var state: [Float]
    var history: [Float]  // oldest row first

    init(heads: HeadCounts, weights: DeltaNetWeights) {
        shape = DeltaNetShape(heads)
        self.weights = weights
        state = [Float](repeating: 0, count: shape.stateCount)
        history = [Float](repeating: 0, count: 3 * shape.channels)
    }

    struct Outputs {
        var delta: [Float] = []      // [rows][outputs], before norm and gate
        var normGated: [Float] = []  // [rows][outputs]
    }

    mutating func run(_ input: DeltaNetInput, rows: Range<Int>) -> Outputs {
        var outputs = Outputs()
        for t in rows { token(input, t, &outputs) }
        return outputs
    }

    private mutating func token(_ input: DeltaNetInput, _ t: Int, _ outputs: inout Outputs) {
        let channels = shape.channels, n = shape.headSize
        let new = Array(input.qkv[t * channels..<(t + 1) * channels])
        var x = [Float](repeating: 0, count: channels)
        for c in 0..<channels {
            var sum: Float = 0
            for j in 0..<3 { sum += history[j * channels + c] * weights.convolution[c * 4 + j] }
            sum += new[c] * weights.convolution[c * 4 + 3]
            x[c] = sum / (1 + exp(-sum))
        }
        history.removeFirst(channels)
        history.append(contentsOf: new)

        // q and k: each head divided by its length, the small number inside the root.
        for head in 0..<2 * shape.keyHeads {
            var squares: Float = 0
            for i in 0..<n { squares += x[head * n + i] * x[head * n + i] }
            let inverse = 1 / (squares + 1e-6).squareRoot()
            for i in 0..<n { x[head * n + i] *= inverse }
        }

        var delta = [Float](repeating: 0, count: shape.outputs)
        var gated = delta
        for h in 0..<shape.valueHeads {
            let key = h % shape.keyHeads
            let q = key * n, k = (shape.keyHeads + key) * n
            let v = (2 * shape.keyHeads + h) * n
            let raw = input.alpha[t * shape.valueHeads + h] + weights.dtBias[h]
            let softplus = raw > 20 ? raw : log1p(exp(raw))
            var decay = exp(softplus * weights.a[h])
            let beta = 1 / (1 + exp(-input.beta[t * shape.valueHeads + h]))
            state.withUnsafeMutableBufferPointer { state in
                x.withUnsafeBufferPointer { x in
                    let rows = state.baseAddress! + h * n * n
                    for j in 0..<n {
                        let row = rows + j * n
                        vDSP_vsmul(row, 1, &decay, row, 1, vDSP_Length(n))
                        var seen: Float = 0
                        vDSP_dotpr(row, 1, x.baseAddress! + k, 1, &seen, vDSP_Length(n))
                        var d = (x[v + j] - seen) * beta
                        vDSP_vsma(x.baseAddress! + k, 1, &d, row, 1, row, 1, vDSP_Length(n))
                        var y: Float = 0
                        vDSP_dotpr(row, 1, x.baseAddress! + q, 1, &y, vDSP_Length(n))
                        delta[h * n + j] = y / Float(n).squareRoot()
                    }
                }
            }
            var squares: Float = 0
            for j in 0..<n { squares += delta[h * n + j] * delta[h * n + j] }
            let inverse = 1 / (squares / Float(n) + 1e-6).squareRoot()
            for j in 0..<n {
                let z = input.z[t * shape.outputs + h * n + j]
                gated[h * n + j] = delta[h * n + j] * inverse * weights.norm[j] * (z / (1 + exp(-z)))
            }
        }
        outputs.delta += delta
        outputs.normGated += gated
    }
}

/// What the four projections give for some rows.
struct DeltaNetInput {
    var qkv, z, alpha, beta: [Float]
    var rows: Int

    /// The rows in `range` on their own.
    func rows(_ range: Range<Int>) -> DeltaNetInput {
        func part(_ all: [Float]) -> [Float] {
            let width = all.count / rows
            return Array(all[range.lowerBound * width..<range.upperBound * width])
        }
        return DeltaNetInput(qkv: part(qkv), z: part(z), alpha: part(alpha), beta: part(beta), rows: range.count)
    }
}

/// SplitMix64, so that a failure can be repeated.
struct Seeded: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func floats(_ count: Int, _ range: ClosedRange<Float>) -> [Float] {
        (0..<count).map { _ in .random(in: range, using: &self) }
    }

    mutating func weights(_ heads: HeadCounts) -> DeltaNetWeights {
        let shape = DeltaNetShape(heads)
        return DeltaNetWeights(convolution: floats(4 * shape.channels, -0.7...0.7),
                               a: floats(shape.valueHeads, -0.5...(-0.001)),
                               dtBias: floats(shape.valueHeads, -2...1),
                               norm: floats(shape.headSize, 0.5...1.5))
    }

    mutating func input(_ heads: HeadCounts, rows: Int) -> DeltaNetInput {
        let shape = DeltaNetShape(heads)
        return DeltaNetInput(qkv: floats(rows * shape.channels, -3...3), z: floats(rows * shape.outputs, -3...3),
                             alpha: floats(rows * shape.valueHeads, -3...3),
                             beta: floats(rows * shape.valueHeads, -3...3), rows: rows)
    }
}

/// ‖ours − reference‖ / ‖reference‖.
func deltaError(_ ours: [Float], _ reference: [Float]) -> Float {
    precondition(ours.count == reference.count, "\(ours.count) values against \(reference.count)")
    var difference: Float = 0, size: Float = 0
    for (a, b) in zip(ours, reference) {
        difference += (a - b) * (a - b)
        size += b * b
    }
    return size > 0 ? (difference / size).squareRoot() : difference.squareRoot()
}
