import Accelerate
import DendriteMetal
import DendriteModel
import Foundation
import Metal
@testable import DendriteLlama
@testable import DendriteOps

/// The queries or keys of `heads` heads, turned by angles worked out in `Double` from the model's definition.
func turnedInDouble(_ values: [Double], heads: Int, positions: Range<Int>, scaled: Bool,
                    configuration: LlamaConfiguration) -> [Double] {
    let shape = configuration.shape, width = shape.headWidth, pairs = shape.rotated / 2
    var divisors = [Double](repeating: 1, count: pairs), unstretched = [Double](repeating: 1, count: pairs)
    var factor = 1.0, magnitude = 1.0
    switch configuration.stretch {
    case .none:
        break
    case .factors(let factors):
        divisors = factors.map(Double.init)
    case .yarn(let by, let original, let betaFast, let betaSlow, let logMultiplier):
        let corner = PositionTable.correctionPairs(rotated: shape.rotated, base: configuration.base,
                                                   original: original, betaFast: betaFast, betaSlow: betaSlow)
        factor = Double(by)
        let low = Double(corner.low), high = Double(corner.high)
        unstretched = (0..<pairs).map { 1 - min(1, max(0, (Double($0) - low) / max(0.001, high - low))) }
        func mscale(_ x: Double) -> Double { factor <= 1 ? 1 : 0.1 * x * log(factor) + 1 }
        magnitude = mscale(1) / (logMultiplier != 0 ? mscale(Double(logMultiplier)) : 1)
    }
    var result = values
    for (row, position) in positions.enumerated() {
        var scale = magnitude
        if scaled, let query = configuration.queryScale {
            scale *= 1 + Double(query.scale) * log(Double(position / query.length) + 1)
        }
        for pair in 0..<pairs {
            var angle = Double(position) * pow(Double(configuration.base), -2 * Double(pair) / Double(shape.rotated))
            angle /= divisors[pair]
            angle = angle / factor * (1 - unstretched[pair]) + angle * unstretched[pair]
            let (cosine, sine) = (cos(angle), sin(angle))
            for head in 0..<heads {
                let start = (row * heads + head) * width
                let first = start + (shape.pairs == .neighbours ? 2 * pair : pair)
                let second = shape.pairs == .neighbours ? first + 1 : first + pairs
                let x = result[first], y = result[second]
                result[first] = (x * cosine - y * sine) * scale
                result[second] = (x * sine + y * cosine) * scale
            }
        }
    }
    return result
}

/// Each head over its RMS, as a norm whose weights are all one does it.
func normedInDouble(_ values: [Double], width: Int, epsilon: Double) -> [Double] {
    var result = values
    for start in stride(from: 0, to: result.count, by: width) {
        let head = start..<start + width
        let scale = 1 / (result[head].reduce(0) { $0 + $1 * $1 } / Double(width) + epsilon).squareRoot()
        for i in head { result[i] *= scale }
    }
    return result
}

/// Causal attention in `Double`: `queries` is [row][query head][width], `keys` and `values` are [token][key/value
/// head][width] and end with the rows' own.
func attendedInDouble(queries: [Double], keys: [Double], values: [Double], rows: Int,
                      shape: AttentionShape) -> [Double] {
    let width = shape.headWidth, kvWidth = shape.kvHeads * width, tokens = keys.count / kvWidth
    var output = [Double](repeating: 0, count: rows * shape.queryHeads * width)
    for head in 0..<shape.queryHeads {
        let kv = head / (shape.queryHeads / shape.kvHeads)
        for row in 0..<rows {
            let at = (row * shape.queryHeads + head) * width
            let query = queries[at..<at + width]
            var scores = (0...tokens - rows + row).map { token in
                let start = token * kvWidth + kv * width
                return vDSP.dot(query, keys[start..<start + width]) / Double(width).squareRoot()
            }
            let largest = vDSP.maximum(scores)
            scores = scores.map { exp($0 - largest) }
            let total = vDSP.sum(scores)
            for (token, score) in scores.enumerated() {
                let start = token * kvWidth + kv * width, weight = score / total
                for d in 0..<width { output[at + d] += weight * values[start + d] }
            }
        }
    }
    return output
}

/// The same attention in `Float`, every sum one value after the other: what `Float` gives when nothing is clever.
func attendedInFloat(queries: [Float], keys: [Float], values: [Float], rows: Int,
                     shape: AttentionShape) -> [Float] {
    let width = shape.headWidth, kvWidth = shape.kvHeads * width, tokens = keys.count / kvWidth
    let scale = 1 / Float(width).squareRoot()
    var output = [Float](repeating: 0, count: rows * shape.queryHeads * width)
    for head in 0..<shape.queryHeads {
        let kv = head / (shape.queryHeads / shape.kvHeads)
        for row in 0..<rows {
            let at = (row * shape.queryHeads + head) * width
            var scores = [Float](repeating: 0, count: tokens - rows + row + 1)
            for token in scores.indices {
                var sum: Float = 0
                for d in 0..<width { sum += queries[at + d] * keys[token * kvWidth + kv * width + d] }
                scores[token] = sum * scale
            }
            var largest = -Float.infinity, total: Float = 0
            for score in scores { largest = max(largest, score) }
            for token in scores.indices {
                scores[token] = exp(scores[token] - largest)
                total += scores[token]
            }
            for token in scores.indices {
                let weight = scores[token] / total
                for d in 0..<width { output[at + d] += weight * values[token * kvWidth + kv * width + d] }
            }
        }
    }
    return output
}

/// The largest `sum |q_i k_i| / sqrt(d)` over one row's heads and the keys each sees: a score's `Float` error is about
/// 2^-24 times this.
func largestScoreSum(queries: [Float], keys: [Float], row: Int, rows: Int, shape: AttentionShape) -> Float {
    let width = shape.headWidth, kvWidth = shape.kvHeads * width, tokens = keys.count / kvWidth
    var largest: Float = 0
    for head in 0..<shape.queryHeads {
        let at = (row * shape.queryHeads + head) * width
        let kv = head / (shape.queryHeads / shape.kvHeads)
        for token in 0...tokens - rows + row {
            var sum: Float = 0
            for d in 0..<width { sum += abs(queries[at + d] * keys[token * kvWidth + kv * width + d]) }
            largest = max(largest, sum / Float(width).squareRoot())
        }
    }
    return largest
}

/// How far apart neighbouring halves are at `value`: 2^-10 of its power of two, and 2^-24 below 2^-14.
func spacingOfHalves(at value: Double) -> Double { scalbn(1.0, Int(max(value.exponent, -14)) - 10) }

func largestPerRow(_ values: [Double], columns: Int) -> [Double] {
    stride(from: 0, to: values.count, by: columns).map { start in
        values[start..<start + columns].reduce(0) { max($0, abs($1)) }
    }
}

/// Whether a stored key is a `Float` turn rounded to half once. It may be off the `Double` value by what rounding
/// takes, half the spacing of halves at that value, and by what the `Float` turn itself can be off before it is
/// rounded: four times the error measured on the queries, 7e-8, of the row's largest value. The first term is all there
/// is for a large key; the second is for keys so small that the spacing of halves is finer than the turn of the row's
/// large values, where the neighbour after the next can be right.
func fitsRoundingOnce(_ key: Float, _ unrounded: Double, rowLargest: Double) -> Bool {
    abs(Double(key) - unrounded) <= spacingOfHalves(at: unrounded) / 2 + 4 * 7e-8 * rowLargest
}

/// `QueryKeyPrepare` alone on llama.cpp's own queries and keys before the turn, and the same turned in `Double`, all
/// [row][head][width]. The multiplies have the biases in these already, so ours are zero. A shape with norms gets
/// weights of one, and the `Double` side the same norm.
struct PreparedAlone {
    let queries, keys: [Float]
    let unroundedQueries, unroundedKeys: [Double]
}

func preparedAlone(_ capture: PlainCapture, layer index: Int, at depth: Int) throws -> PreparedAlone {
    guard let plainModel else { throw CocoaError(.fileNoSuchFile) }
    let configuration = plainModel.configuration
    let shape = configuration.shape
    let rows = capture.index.rows, width = shape.headWidth
    let gpu = try GPU()
    let workspace = try PlainWorkspace(gpu: gpu, configuration: configuration, maxTokens: depth + rows)
    let cache = try KVCache(gpu: gpu, shape: shape, maxTokens: depth + rows)
    let stream = try CommandStream(gpu: gpu)
    func buffer(_ values: [Float]) throws -> any MTLBuffer {
        try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
    }
    let q = try capture.floats("\(index).q_norm"), k = try capture.floats("\(index).k_norm")
    let keys = try buffer(k), from = try buffer(q)
    let ones = try buffer([Float](repeating: 1, count: width))
    let zeros = try buffer([Float](repeating: 0, count: shape.queryHeads * width))
    let biases = configuration.hasBiases ? QueryKeyPrepare.Biases(query: zeros, key: zeros, value: zeros) : nil
    let queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: shape))
    _ = try stream.run { e in
        workspace.prepare.encode(e, qg: from, k: keys, v: keys, queryWeight: shape.hasNorms ? ones : nil,
                                 keyWeight: shape.hasNorms ? ones : nil, epsilon: configuration.epsilon,
                                 biases: biases, queries: queries, cache: cache, rows: rows, position: depth)
    }
    var ourQueries: [Float] = [], ourKeys: [Float] = []
    for row in 0..<rows {
        for head in 0..<shape.queryHeads {
            ourQueries += values(queries, width,
                                 offset: workspace.prepare.queryOffset(head: head, row: row, rows: rows))
        }
        for head in 0..<shape.kvHeads { ourKeys += cache.keys(head: head, position: depth + row) }
    }
    func exact(_ raw: [Float], keys: Bool) -> [Double] {
        var values = raw.map(Double.init)
        if shape.hasNorms { values = normedInDouble(values, width: width, epsilon: Double(configuration.epsilon)) }
        return turnedInDouble(values, heads: keys ? shape.kvHeads : shape.queryHeads, positions: depth..<depth + rows,
                              scaled: !keys, configuration: configuration)
    }
    return PreparedAlone(queries: ourQueries, keys: ourKeys, unroundedQueries: exact(q, keys: false),
                         unroundedKeys: exact(k, keys: true))
}
