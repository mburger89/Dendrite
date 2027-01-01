// A plain model in plain Swift, written from its definition: RMS norm, three multiplies, biases, the norms of the heads,
// rotary positions, causal attention, the gated feed-forward part, the output table. Everything in Float, one value
// after another. Nothing here comes from the kernels.
import Accelerate
import DendriteTestSupport
import Foundation

struct PlainReference {
    let tiny: TinyLlama

    private func number(_ key: String) -> Float {
        guard case .float(let value) = tiny.metadata["\(tiny.kind.rawValue).\(key)"] else { return 0 }
        return value
    }

    private var neighbours: Bool { tiny.kind == .llama || tiny.kind == .mistral3 }

    /// `out[o] = Σ x[i] · w[o][i]`.
    private func multiply(_ weights: [Float], _ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: weights.count / x.count)
        vDSP_mmul(weights, 1, x, 1, &out, 1, vDSP_Length(out.count), 1, vDSP_Length(x.count))
        return out
    }

    private func norm(_ x: [Float], _ weight: [Float]) -> [Float] {
        let scale = 1 / (vDSP.meanSquare(x) + number("attention.layer_norm_rms_epsilon")).squareRoot()
        return vDSP.multiply(scale, vDSP.multiply(x, weight))
    }

    /// The head's values turned with the position.
    private func rotate(_ x: [Float], position: Int) -> [Float] {
        let n = x.count, base = number("rope.freq_base")
        let factors = tiny.values("rope_freqs.weight")
        var out = x
        for i in 0..<n / 2 {
            var angle = Float(position) * powf(base, -2 * Float(i) / Float(n))
            var magnitude: Float = 1
            if !factors.isEmpty { angle /= factors[i] }
            if tiny.kind == .mistral3 {
                // YaRN: the low pairs turn as they would without it, the high ones `factor` times slower.
                let factor = number("rope.scaling.factor")
                func corner(_ beta: Float) -> Float {
                    Float(n) * logf(32 / (beta * 2 * .pi)) / (2 * logf(base))
                }
                let low = max(0, floorf(corner(number("rope.scaling.yarn_beta_fast"))))
                let high = min(Float(n - 1), ceilf(corner(number("rope.scaling.yarn_beta_slow"))))
                let mix = 1 - min(1, max(0, (Float(i) - low) / max(0.001, high - low)))
                angle = angle / factor * (1 - mix) + angle * mix
                func m(_ x: Float) -> Float { 1 + 0.1 * x * logf(factor) }
                magnitude = m(1) / m(number("rope.scaling.yarn_log_multiplier"))
            }
            let (a, b) = neighbours ? (2 * i, 2 * i + 1) : (i, i + n / 2)
            let c = cosf(angle) * magnitude, s = sinf(angle) * magnitude
            out[a] = x[a] * c - x[b] * s
            out[b] = x[a] * s + x[b] * c
        }
        return out
    }

    private func queryScale(_ position: Int) -> Float {
        guard tiny.kind == .mistral3 else { return 1 }
        // The context of the training is the file's 32 tokens.
        return 1 + number("attention.temperature_scale") * logf(floorf(Float(position) / 32) + 1)
    }

    /// Each head's part of `values`, normed and turned. Keys (`scale` false) are not scaled.
    private func heads(_ values: [Float], normWeight: [Float], position: Int, scale: Bool) -> [[Float]] {
        let width = tiny.headWidth
        return stride(from: 0, to: values.count, by: width).map { first in
            var head = Array(values[first..<first + width])
            if !normWeight.isEmpty { head = norm(head, normWeight) }
            head = rotate(head, position: position)
            return scale ? vDSP.multiply(queryScale(position), head) : head
        }
    }

    private func attention(_ x: [[Float]], layer: String) -> [[Float]] {
        func tensor(_ name: String) -> [Float] { tiny.values(layer + name) }
        let attnNorm = tensor("attn_norm.weight"), width = tiny.headWidth
        let wq = tensor("attn_q.weight"), wk = tensor("attn_k.weight"), wv = tensor("attn_v.weight")
        let wo = tensor("attn_output.weight")
        let bq = tensor("attn_q.bias"), bk = tensor("attn_k.bias"), bv = tensor("attn_v.bias")
        let qNorm = tensor("attn_q_norm.weight"), kNorm = tensor("attn_k_norm.weight")
        var keys: [[[Float]]] = [], stored: [[Float]] = []
        return x.enumerated().map { position, row in
            let n = norm(row, attnNorm)
            var q = multiply(wq, n), k = multiply(wk, n), v = multiply(wv, n)
            if !bq.isEmpty { (q, k, v) = (vDSP.add(q, bq), vDSP.add(k, bk), vDSP.add(v, bv)) }
            keys.append(heads(k, normWeight: kNorm, position: position, scale: false))
            stored.append(v)
            var out: [Float] = []
            for (head, query) in heads(q, normWeight: qNorm, position: position, scale: true).enumerated() {
                let shared = head / (tiny.queryHeads / tiny.kvHeads)
                var scores = (0...position).map { vDSP.dot(query, keys[$0][shared]) / Float(width).squareRoot() }
                let highest = vDSP.maximum(scores)
                scores = scores.map { expf($0 - highest) }
                let total = vDSP.sum(scores)
                var sum = [Float](repeating: 0, count: width)
                for (token, score) in scores.enumerated() {
                    let value = stored[token][shared * width..<(shared + 1) * width]
                    vDSP.add(sum, vDSP.multiply(score / total, value), result: &sum)
                }
                out += sum
            }
            return multiply(wo, out)
        }
    }

    /// The scores after every token of a sequence that begins at position 0.
    func scores(_ tokens: [Int32]) -> [[Float]] {
        let table = tiny.values("token_embd.weight")
        var x = tokens.map { Array(table[Int($0) * tiny.width..<(Int($0) + 1) * tiny.width]) }
        for index in 0..<tiny.layers {
            let layer = "blk.\(index)."
            let ffnNorm = tiny.values(layer + "ffn_norm.weight")
            let gate = tiny.values(layer + "ffn_gate.weight"), up = tiny.values(layer + "ffn_up.weight")
            let down = tiny.values(layer + "ffn_down.weight")
            x = zip(x, attention(x, layer: layer)).map { input, attended in
                let residual = vDSP.add(input, attended)
                let p = norm(residual, ffnNorm)
                let swiglu = zip(multiply(gate, p), multiply(up, p)).map { g, u in g / (1 + expf(-g)) * u }
                return vDSP.add(multiply(down, swiglu), residual)
            }
        }
        let outputNorm = tiny.values("output_norm.weight")
        let output = tiny.tensors["output.weight"] == nil ? table : tiny.values("output.weight")
        return x.map { multiply(output, norm($0, outputNorm)) }
    }
}
