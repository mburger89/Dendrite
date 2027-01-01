import Foundation

/// How the next token is chosen. A temperature of 0 takes the best one and ignores the rest. `topK` of 0 or less,
/// `topP` of 1 or more and `minP` of 0 or less are off. The same seed over the same scores gives the same tokens.
public struct SamplerSettings: Sendable, Equatable {
    public var temperature, topP, minP: Float
    public var topK: Int
    public var seed: UInt64

    public init(temperature: Float = 0.8, topK: Int = 40, topP: Float = 0.95, minP: Float = 0.05, seed: UInt64 = 0) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.seed = seed
    }

    /// Whether these can be sampled with; a caller can ask before it loads a model.
    public func validate() throws {
        guard temperature >= 0, temperature.isFinite, !topP.isNaN, !minP.isNaN else { throw SamplerError.badSettings }
    }
}

public enum SamplerError: Error, Equatable, CustomStringConvertible {
    case badSettings
    /// A score is NaN or infinitely large, or none is above minus infinity: the model's arithmetic went wrong.
    case badScores

    public var description: String {
        switch self {
        case .badSettings: "the temperature must be a finite number of 0 or more, and no sampling setting can be NaN"
        case .badScores: "the model's scores are not numbers"
        }
    }
}

/// Picks tokens from the scores of one step after another. Small on purpose: Bismuth's sampler takes its place later.
///
/// The order is llama.cpp's default chain: top-k, then top-p (of what top-k left), then min-p, then the temperature.
/// The temperature so changes only the chances within the set, never which tokens are in it.
/// Visible to the package for `dendrite-proof rounds`, which draws again at a place of a reply.
package struct Sampler {
    struct Candidate {
        let score: Float
        let token: Int32

        /// The order of the ranking: the higher score, and of equal ones the lower token.
        func beats(_ other: Candidate) -> Bool { score > other.score || (score == other.score && token < other.token) }
    }

    private let settings: SamplerSettings
    /// The state of the random numbers. Our own, so that a seed means the same text everywhere.
    private var state: UInt64

    package init(_ settings: SamplerSettings) throws {
        try settings.validate()
        self.settings = settings
        state = settings.seed
    }

    package mutating func pick(_ scores: UnsafeBufferPointer<Float>) throws -> Int32 {
        let temperature = Double(settings.temperature)
        guard temperature > 0 else {
            var best = Candidate(score: -.infinity, token: 0)
            for (token, score) in scores.enumerated() {
                guard !score.isNaN, score != .infinity else { throw SamplerError.badScores }
                if score > best.score { best = Candidate(score: score, token: Int32(token)) }
            }
            guard best.score > -.infinity else { throw SamplerError.badScores }
            return best.token
        }
        let kept = try kept(scores)
        let highest = kept.reduce(-Float.infinity) { max($0, $1.score) }
        let weights = kept.map { exp(Double($0.score - highest) / temperature) }
        var left = uniform() * weights.reduce(0, +)
        for (candidate, weight) in zip(kept, weights) {
            left -= weight
            if left < 0 { return candidate.token }
        }
        // Rounding can leave a hair over: it belongs to the last token that had a chance.
        guard let last = zip(kept, weights).reversed().first(where: { $0.1 > 0 }) else { throw SamplerError.badScores }
        return last.0.token
    }

    /// The tokens that top-k, top-p and min-p leave. One pass over the vocabulary, and no sort of all of it: with
    /// top-k only the best k are held in a heap; without it, top-p takes tokens off a heap until it has enough.
    func kept(_ scores: UnsafeBufferPointer<Float>) throws -> [Candidate] {
        // A top-k that leaves nothing out is off, so that nothing gets sorted for it.
        let topK = settings.topK < scores.count ? max(0, settings.topK) : 0
        let cutsByMass = settings.topP < 1
        // A token stays if its score is at most this far under the best: min-p as a distance between scores.
        let reach = settings.minP > 0 ? log(min(settings.minP, 1)) : -.infinity
        var highest = -Float.infinity
        /// The sum of exp(score - highest) over all scores, for top-p without top-k.
        var total = 0.0
        var list: [Candidate] = []
        list.reserveCapacity(topK)
        // The worst of the best k is at the root.
        let worstFirst: (Candidate, Candidate) -> Bool = { $1.beats($0) }
        for (token, score) in scores.enumerated() {
            guard !score.isNaN, score != .infinity else { throw SamplerError.badScores }
            let candidate = Candidate(score: score, token: Int32(token))
            if topK > 0 {
                if list.count < topK {
                    list.append(candidate)
                    if list.count == topK { Self.heapify(&list, worstFirst) }
                } else if candidate.beats(list[0]) {
                    list[0] = candidate
                    Self.sink(&list, from: 0, worstFirst)
                }
            } else if score > -.infinity {
                if score > highest {
                    total *= exp(Double(highest - score))
                    highest = score
                }
                if cutsByMass { total += exp(Double(score - highest)) }
                // The best only rises, so what is too far under it now stays too far.
                if score >= highest + reach { list.append(candidate) }
            }
        }
        if topK > 0 {
            list.sort { $0.beats($1) }
            highest = list.first?.score ?? -.infinity
        }
        guard highest > -.infinity else { throw SamplerError.badScores }

        if cutsByMass {
            if topK > 0 { total = list.reduce(0) { $0 + exp(Double($1.score - highest)) } }
            let enough = Double(settings.topP) * total
            var sum = 0.0
            var taken: [Candidate] = []
            if topK == 0 { Self.heapify(&list) { $0.beats($1) } }
            var next = 0
            while taken.isEmpty || sum < enough {
                let candidate: Candidate
                if topK > 0 {
                    guard next < list.count else { break }
                    candidate = list[next]
                    next += 1
                } else {
                    guard let first = list.first, let last = list.popLast() else { break }
                    if !list.isEmpty {
                        list[0] = last
                        Self.sink(&list, from: 0) { $0.beats($1) }
                    }
                    candidate = first
                }
                sum += exp(Double(candidate.score - highest))
                taken.append(candidate)
            }
            list = taken
        }
        if reach > -.infinity { list.removeAll { $0.score < highest + reach } }
        return list
    }

    private static func heapify(_ heap: inout [Candidate], _ before: (Candidate, Candidate) -> Bool) {
        for i in stride(from: heap.count / 2 - 1, through: 0, by: -1) { sink(&heap, from: i, before) }
    }

    private static func sink(_ heap: inout [Candidate], from start: Int, _ before: (Candidate, Candidate) -> Bool) {
        let item = heap[start]
        var i = start
        while true {
            var child = 2 * i + 1
            if child >= heap.count { break }
            if child + 1 < heap.count, before(heap[child + 1], heap[child]) { child += 1 }
            if !before(heap[child], item) { break }
            heap[i] = heap[child]
            i = child
        }
        heap[i] = item
    }

    /// A number from 0 up to but not 1 (SplitMix64).
    private mutating func uniform() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Double((z ^ (z >> 31)) >> 11) * 0x1p-53
    }
}
