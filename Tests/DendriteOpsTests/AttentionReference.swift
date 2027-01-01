import Accelerate
import Foundation

/// The attention maths once more in plain Swift, as written in Tools/Check/CAPTURES.md and llama.cpp's qwen35 graph.
enum Reference {
    static let kvHeads = 4, width = 256, rotated = 64
    static let base: Float = 1e7, epsilon: Float = 1e-6

    /// RMS norm of one head times its weight.
    static func norm(_ x: [Float], _ weight: [Float]) -> [Float] {
        let scale = 1 / (vDSP.meanSquare(x) + epsilon).squareRoot()
        return vDSP.multiply(scale, vDSP.multiply(x, weight))
    }

    /// Text positions: dimension i and i + 32 turn by `position * base^(-2i/64)`; the last 192 stay.
    static func rotate(_ x: [Float], position: Int) -> [Float] {
        var out = x
        for i in 0..<rotated / 2 {
            let angle = Float(Double(position) * pow(Double(base), -2 * Double(i) / Double(rotated)))
            let (c, s) = (cos(angle), sin(angle))
            out[i] = x[i] * c - x[i + rotated / 2] * s
            out[i + rotated / 2] = x[i] * s + x[i + rotated / 2] * c
        }
        return out
    }

    /// Causal attention of one query head over the first `visible` stored keys, before the gate.
    /// `keys` and `values` are [kvHead][capacity][the query's length].
    static func attention(query: [Float], keys: [Float], values: [Float], capacity: Int, kvHead: Int,
                          visible: Int) -> [Float] {
        let width = query.count, scoreScale = Float(width).squareRoot()
        var scores = [Float](repeating: 0, count: visible)
        keys.withUnsafeBufferPointer { keys in
            for k in 0..<visible {
                let start = keys.baseAddress! + (kvHead * capacity + k) * width
                vDSP_dotpr(query, 1, start, 1, &scores[k], vDSP_Length(width))
                scores[k] /= scoreScale
            }
        }
        let largest = vDSP.maximum(scores)
        var weights = scores.map { exp($0 - largest) }
        vDSP.divide(weights, vDSP.sum(weights), result: &weights)
        var out = [Float](repeating: 0, count: width)
        values.withUnsafeBufferPointer { values in
            out.withUnsafeMutableBufferPointer { out in
                for k in 0..<visible {
                    var weight = weights[k]
                    let start = values.baseAddress! + (kvHead * capacity + k) * width
                    vDSP_vsma(start, 1, &weight, out.baseAddress!, 1, out.baseAddress!, 1, vDSP_Length(width))
                }
            }
        }
        return out
    }
}
