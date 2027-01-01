// The positions of llama.cpp b13468 (`ggml_rope_yarn_corr_dims`, `rope_yarn` and `ggml_rope_cache_init`; MIT
// licensed), in the CPU code's `Float` steps or in `Double`. YaRN is after Quesnelle and Peng, MIT licensed, as llama.cpp names it.
import DendriteMetal
import Foundation
import Metal

/// The cos and sin of every position and rotated pair, made once when a model is opened: the GPU's fast sine is not
/// exact enough for large angles. Where the model scales queries by position, that factor for each position too.
public final class PositionTable {
    /// How the pairs turn differently from `position * base^(-2i/rotated)`.
    public enum Stretch: Sendable, Equatable {
        case none
        /// The angle of pair i is divided by the i-th factor.
        case factors([Float])
        /// Pairs from some on turn `factor` times slower, those before not, with a ramp between. `original` is the
        /// context the model was trained with.
        case yarn(factor: Float, original: Int, betaFast: Float, betaSlow: Float, logMultiplier: Float)
    }

    /// Queries are multiplied by `1 + scale * ln(floor(position / length) + 1)`.
    public struct QueryScale: Sendable, Equatable {
        public let scale: Float
        public let length: Int

        public init(scale: Float, length: Int) {
            self.scale = scale
            self.length = length
        }
    }

    /// How the angles are made. There are two ways because two things are asked of the table.
    ///
    /// Qwen3.5 was proved against readings and texts made with llama.cpp's steps, so its table must not change by a
    /// bit. Those steps drift: by position 20,000 they are 2.35e-3 from the exact angle for the base 1e6. The other
    /// models have no such history, and llama.cpp's Metal code, which makes their readings, takes a `pow` for each
    /// pair, so copying its CPU code brings them no nearer to the readings. Their angles are made as exact as can be.
    public enum Arithmetic: Sendable {
        /// As llama.cpp's CPU code does: in `Float`, pair after pair, the angle multiplied by the same step each time.
        case llamaSteps
        /// Rates, divisors, YaRN's blend and `position * rate` in `Double`, and their cos and sin, rounded to
        /// `Float` once at the end.
        case exact
    }

    public let maxTokens: Int
    /// The rotated values of a head.
    let rotated: Int
    /// [position][rotated / 2] of (cos, sin).
    let angles: any MTLBuffer
    /// [position], only where the queries are scaled.
    let scales: (any MTLBuffer)?

    private static func anglesBytes(shape: AttentionShape, maxTokens: Int) -> Int {
        maxTokens * (shape.rotated / 2) * MemoryLayout<SIMD2<Float>>.stride
    }
    private static func scalesBytes(maxTokens: Int) -> Int { maxTokens * MemoryLayout<Float>.stride }
    /// What the buffers of a table take, with the queries' scales where `scalesQueries`.
    package static func bytes(shape: AttentionShape, maxTokens: Int, scalesQueries: Bool) -> Int {
        anglesBytes(shape: shape, maxTokens: maxTokens) + (scalesQueries ? scalesBytes(maxTokens: maxTokens) : 0)
    }

    public init(gpu: GPU, shape: AttentionShape, base: Float, arithmetic: Arithmetic, maxTokens: Int,
                stretch: Stretch = .none,
                queryScale: QueryScale? = nil) throws(GPUError) {
        precondition(maxTokens > 0, "room for at least one token")
        self.maxTokens = maxTokens
        rotated = shape.rotated
        let pairs = shape.rotated / 2
        angles = try gpu.buffer(bytes: Self.anglesBytes(shape: shape, maxTokens: maxTokens))
        Self.fill(angles.contents().bindMemory(to: SIMD2<Float>.self, capacity: maxTokens * pairs),
                  rotated: shape.rotated, base: base, arithmetic: arithmetic, maxTokens: maxTokens,
                  stretch: stretch)
        guard let queryScale else {
            scales = nil
            return
        }
        precondition(queryScale.length > 0)
        let buffer = try gpu.buffer(bytes: Self.scalesBytes(maxTokens: maxTokens))
        let values = buffer.contents().bindMemory(to: Float.self, capacity: maxTokens)
        for position in 0..<maxTokens {
            // As llama.cpp: the division in Float, the logarithm in Double.
            let steps = floorf(Float(position) / Float(queryScale.length))
            values[position] = Float(log(Double(steps) + 1) * Double(queryScale.scale) + 1)
        }
        scales = buffer
    }

    /// The pairs from `low` to `high` are between turning as without YaRN and `factor` times slower.
    static func correctionPairs(rotated: Int, base: Float, original: Int, betaFast: Float,
                                betaSlow: Float) -> (low: Float, high: Float) {
        func corner(_ beta: Float) -> Float {
            Float(rotated) * logf(Float(original) / (beta * 2 * Float.pi)) / (2 * logf(base))
        }
        return (max(0, floorf(corner(betaFast))), min(Float(rotated - 1), ceilf(corner(betaSlow))))
    }

    /// What a stretch does to each pair, from the file's `Float` values.
    private struct Change {
        /// What a pair's angle is divided by.
        var divisors: [Float]
        /// YaRN: how much of each pair's angle turns unstretched, in the precision of each way, and how much slower
        /// the rest turns. Without YaRN all of it is unstretched.
        var unstretched: [Float]
        var exactUnstretched: [Double]
        var factor: Float = 1
        var isYaRN = false
        /// The factor on the cosines and sines.
        var magnitude: Float = 1
    }

    private static func change(_ stretch: Stretch, rotated: Int, base: Float) -> Change {
        let pairs = rotated / 2
        var change = Change(divisors: [Float](repeating: 1, count: pairs),
                            unstretched: [Float](repeating: 1, count: pairs),
                            exactUnstretched: [Double](repeating: 1, count: pairs))
        switch stretch {
        case .none:
            break
        case .factors(let factors):
            precondition(factors.count == pairs, "a factor for each pair")
            change.divisors = factors
        case .yarn(let factor, let original, let betaFast, let betaSlow, let logMultiplier):
            change.isYaRN = true
            change.factor = factor
            let frequency = 1 / factor, whole = 1 / frequency
            func mscale(_ x: Float) -> Float { whole <= 1 ? 1 : 0.1 * x * logf(whole) + 1 }
            var values = logMultiplier != 0 ? mscale(1) / mscale(logMultiplier) : mscale(1)
            values *= 1 / (1 + 0.1 * logf(whole))
            change.magnitude = values * (1 + 0.1 * logf(1 / frequency))
            let corner = correctionPairs(rotated: rotated, base: base, original: original, betaFast: betaFast,
                                         betaSlow: betaSlow)
            for pair in 0..<pairs {
                let along = (Float(pair) - corner.low) / max(0.001, corner.high - corner.low)
                change.unstretched[pair] = 1 - min(1, max(0, along))
                let low = Double(corner.low), high = Double(corner.high)
                change.exactUnstretched[pair] = 1 - min(1, max(0, (Double(pair) - low) / max(0.001, high - low)))
            }
        }
        return change
    }

    private static func fill(_ table: UnsafeMutablePointer<SIMD2<Float>>, rotated: Int, base: Float,
                             arithmetic: Arithmetic, maxTokens: Int, stretch: Stretch) {
        let change = change(stretch, rotated: rotated, base: base)
        switch arithmetic {
        case .llamaSteps: fillSteps(table, rotated: rotated, base: base, maxTokens: maxTokens, change: change)
        case .exact: fillExact(table, rotated: rotated, base: base, maxTokens: maxTokens, change: change)
        }
    }

    /// In `Float` and step by step, the way llama.cpp's CPU code makes them.
    private static func fillSteps(_ table: UnsafeMutablePointer<SIMD2<Float>>, rotated: Int, base: Float,
                                  maxTokens: Int, change: Change) {
        let pairs = rotated / 2, frequency = 1 / change.factor
        let step = powf(base, -2 / Float(rotated))
        for position in 0..<maxTokens {
            var theta = Float(position)
            for pair in 0..<pairs {
                var angle = theta / change.divisors[pair]
                if change.isYaRN {
                    angle = frequency * angle * (1 - change.unstretched[pair]) + angle * change.unstretched[pair]
                }
                table[position * pairs + pair] = SIMD2(cosf(angle) * change.magnitude, sinf(angle) * change.magnitude)
                theta *= step
            }
        }
    }

    /// In `Double` to the end, and rounded to `Float` once.
    private static func fillExact(_ table: UnsafeMutablePointer<SIMD2<Float>>, rotated: Int, base: Float,
                                  maxTokens: Int, change: Change) {
        let pairs = rotated / 2
        let rates = (0..<pairs).map { pow(Double(base), -2 * Double($0) / Double(rotated)) }
        let frequency = 1 / Double(change.factor), magnitude = Double(change.magnitude)
        for position in 0..<maxTokens {
            for pair in 0..<pairs {
                var angle = Double(position) * rates[pair] / Double(change.divisors[pair])
                if change.isYaRN {
                    let unstretched = change.exactUnstretched[pair]
                    angle = frequency * angle * (1 - unstretched) + angle * unstretched
                }
                table[position * pairs + pair] = SIMD2(Float(cos(angle) * magnitude), Float(sin(angle) * magnitude))
            }
        }
    }

    /// The (cos, sin) of one position, for tests.
    func turns(_ position: Int) -> [SIMD2<Float>] {
        precondition(position >= 0 && position < maxTokens)
        let pairs = rotated / 2
        let table = angles.contents().bindMemory(to: SIMD2<Float>.self, capacity: maxTokens * pairs)
        return (0..<pairs).map { table[position * pairs + $0] }
    }

    /// The query scale of one position, for tests; 1 where there is none.
    func scale(_ position: Int) -> Float {
        precondition(position >= 0 && position < maxTokens)
        return scales?.contents().load(fromByteOffset: position * MemoryLayout<Float>.stride, as: Float.self) ?? 1
    }
}
