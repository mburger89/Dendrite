import DendriteOps
import Foundation

/// llama.cpp b13468's CPU code for the positions once more, in plain Swift (`ggml_rope_cache_init`, `rope_yarn` and
/// `ggml_rope_yarn_corr_dims`; MIT licensed, the ggml authors; the YaRN part after Quesnelle and Peng). Pair after
/// pair, in `Float`.
struct PositionReference {
    var rotated = 128
    var base: Float
    var stretch = PositionTable.Stretch.none

    /// The angle's cosine and sine for each pair, already times YaRN's factor on the values.
    func turns(_ position: Int) -> [(cos: Float, sin: Float)] {
        let pairs = rotated / 2
        let step = powf(base, -2 / Float(rotated))
        var theta = Float(position)
        return (0..<pairs).map { pair in
            var angle = theta, scale: Float = 1
            theta *= step
            switch stretch {
            case .none: break
            case .factors(let factors): angle /= factors[pair]
            case .yarn(let factor, let original, let betaFast, let betaSlow, let logMultiplier):
                let frequency = 1 / factor, whole = 1 / frequency
                func corner(_ beta: Float) -> Float {
                    Float(rotated) * logf(Float(original) / (beta * 2 * Float.pi)) / (2 * logf(base))
                }
                let low = max(0, floorf(corner(betaFast))), high = min(Float(rotated - 1), ceilf(corner(betaSlow)))
                func m(_ x: Float) -> Float { whole <= 1 ? 1 : 0.1 * x * logf(whole) + 1 }
                var values = logMultiplier != 0 ? m(1) / m(logMultiplier) : m(1)
                values *= 1 / (1 + 0.1 * logf(whole))
                let interpolated = frequency * angle
                let ramp = 1 - min(1, max(0, (Float(pair) - low) / max(0.001, high - low)))
                angle = interpolated * (1 - ramp) + angle * ramp
                scale = values * (1 + 0.1 * logf(1 / frequency))
            }
            return (cosf(angle) * scale, sinf(angle) * scale)
        }
    }

    /// Turns the rotated part of a head: neighbours (2i, 2i + 1), or i and i + half of the rotated part.
    func rotate(_ x: [Float], position: Int, pairs: AttentionShape.Pairs) -> [Float] {
        var out = x
        for (i, turn) in turns(position).enumerated() {
            let (first, second) = pairs == .neighbours ? (2 * i, 2 * i + 1) : (i, i + rotated / 2)
            out[first] = x[first] * turn.cos - x[second] * turn.sin
            out[second] = x[first] * turn.sin + x[second] * turn.cos
        }
        return out
    }
}

/// The settings of the files, as llama.cpp's loader has them.
enum ReferenceSettings {
    static let devstral = PositionReference(base: 1e8, stretch: .yarn(factor: 48, original: 8192, betaFast: 32,
                                                                      betaSlow: 1, logMultiplier: 1))
    /// Made-up factors: the real ones are in Llama's file.
    static let llama = PositionReference(base: 5e5, stretch: .factors((0..<64).map { 1 + Float($0 % 9) * 0.7 }))
    static let qwen = PositionReference(base: 1e6)
    static let devstralScale = PositionTable.QueryScale(scale: 0.1, length: 8192)
}
