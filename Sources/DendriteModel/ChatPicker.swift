/// What may be written next.
package protocol RowFilter: AnyObject {
    /// False while everything is allowed: then only `accept` is called.
    var isActive: Bool { get }
    /// Whether `token` may follow what was accepted so far. Changes nothing.
    func allows(_ token: Int32) -> Bool
    /// Sets the score of every token that may not follow to minus infinity. Changes nothing else.
    func mask(_ scores: UnsafeMutableBufferPointer<Float>)
    /// `token` is written and stays. Once for each written token, in order, before the next one is picked.
    func accept(_ token: Int32)
}

package enum PickError: Error {
    /// The filter leaves no token to write, and none that ends the reply.
    case nothingLeft
    /// The presence penalty is below 0 or no finite number.
    case badPenalty
}

/// The picker of a chat: a presence penalty, a ban on ending and a filter, then the sampler. A row is worked on only when
/// one of them is in the way, so that a reply without them never costs a pass over one.
package struct ChatPicker: RowPicker {
    private let temperature: Float
    private var sampler: Sampler
    private let penalty: Float
    /// How many of the last tokens are penalised; 0 without a penalty, and then none are kept.
    private let window: Int
    /// The last `window` tokens of the text, in a ring whose oldest is at `oldest` once it is full.
    private var recent: [Int32] = []
    private var oldest = 0
    /// How often each token is in the window.
    private var counts: [Int32: Int] = [:]
    /// The tokens that end a reply, where ending is banned; else none.
    private let banned: Set<Int32>
    private let filter: (any RowFilter)?

    /// `sequence` is the text so far, whose last tokens the penalty looks at.
    package init(settings: SamplerSettings, presencePenalty: Float, penaltyWindow: Int, ignoresEnd: Bool,
                 endOfText: Set<Int32>, filter: (any RowFilter)?, sequence: [Int32]) throws {
        guard presencePenalty >= 0, presencePenalty.isFinite else { throw PickError.badPenalty }
        temperature = settings.temperature
        sampler = try Sampler(settings)
        penalty = presencePenalty
        window = presencePenalty > 0 ? max(0, penaltyWindow) : 0
        banned = ignoresEnd ? endOfText : []
        self.filter = filter
        for token in sequence.suffix(window) { remember(token) }
    }

    package mutating func accept(_ token: Int32) {
        remember(token)
        filter?.accept(token)
    }

    package mutating func pick(_ step: some ScoredStep, row: Int) throws -> Int32 {
        let active = filter.flatMap { $0.isActive ? $0 : nil }
        // The GPU's best token stays the best under the penalty and the ban unless one of them lowers it.
        var refused = false
        if temperature == 0 {
            let top = step.topTokens[row]
            if counts[top] == nil, !banned.contains(top) {
                if active?.allows(top) ?? true { return top }
                refused = true
            }
        }
        return try withExtendedLifetime(step) {
            // The memory is the model's own and writable, and nothing reads the row once its token is picked: the
            // penalty, the ban and the mask are written straight into it.
            try pick(from: UnsafeMutableBufferPointer(mutating: step.scores(row: row)), active: active,
                     refused: refused)
        }
    }

    /// The pick from a row that has to be worked on. `active`: the filter, while it is one. `refused`: it has turned down
    /// the GPU's token already, so the row has not been looked at.
    private mutating func pick(from scores: UnsafeMutableBufferPointer<Float>, active: (any RowFilter)?,
                               refused: Bool) throws -> Int32 {
        /// The end tokens' scores as the ban found them.
        var taken: [(token: Int32, score: Float)] = []
        var masked = refused
        if !refused {
            taken = try work(scores)
            if let token = try draw(scores) {
                if active?.allows(token) ?? true { return token }
                masked = true
            }
        } else if scores.contains(where: { $0.isNaN || $0 == .infinity }) {
            // The mask could cover it.
            throw SamplerError.badScores
        }
        if masked {
            active?.mask(scores)
            // The penalty and the ban go in once: here, if the row was not worked on before the mask.
            if refused { taken = try work(scores) }
            if let token = try draw(scores) { return token }
        }
        // Nothing is left but what the ban took: of that, the best that the filter allows ends the reply.
        var best: (token: Int32, score: Float)?
        for end in taken where end.score > -.infinity && active?.allows(end.token) ?? true {
            if let so = best, so.score > end.score || (so.score == end.score && so.token < end.token) { continue }
            best = end
        }
        if let best { return best.token }
        // A row that had nothing from the start, which no mask explains, is the model's arithmetic gone wrong.
        if !masked, !taken.contains(where: { $0.score > -.infinity }) { throw SamplerError.badScores }
        throw PickError.nothingLeft
    }

    /// Puts the penalty and the ban into a row, once, and gives back the scores the ban took.
    private func work(_ scores: UnsafeMutableBufferPointer<Float>) throws -> [(token: Int32, score: Float)] {
        for token in counts.keys { scores[Int(token)] -= penalty }
        return try banned.map { token in
            let score = scores[Int(token)]
            // Minus infinity over it would hide that it is no number.
            guard !score.isNaN, score != .infinity else { throw SamplerError.badScores }
            scores[Int(token)] = -.infinity
            return (token, score)
        }
    }

    /// The sampler's pick, or nil where every score is minus infinity. No number is drawn then.
    private mutating func draw(_ scores: UnsafeMutableBufferPointer<Float>) throws -> Int32? {
        do {
            return try sampler.pick(UnsafeBufferPointer(scores))
        } catch SamplerError.badScores where scores.allSatisfy({ $0 == -.infinity }) {
            return nil
        }
    }

    private mutating func remember(_ token: Int32) {
        guard window > 0 else { return }
        if recent.count < window {
            recent.append(token)
        } else {
            let leaving = recent[oldest]
            recent[oldest] = token
            oldest = (oldest + 1) % window
            if let count = counts[leaving] { counts[leaving] = count > 1 ? count - 1 : nil }
        }
        counts[token, default: 0] += 1
    }
}
