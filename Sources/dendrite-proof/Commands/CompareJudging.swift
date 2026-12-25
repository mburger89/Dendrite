import Foundation

/// The judging of `compare`: our rows beside llama.cpp's two readings. Nothing here touches the GPU or a file.

/// Every limit of the check.
enum CompareLimits {
    /// The share of positions with the same top pick, against each reading.
    static let equalShare = 0.99
    /// Two scores this close, over the size of the best one, are a near tie (the plan's rule).
    static let nearTie = 1e-3
    /// How far the mean log-probability over all texts may be from that of the one-token-at-a-time reading.
    static let meanLogProbability = 1e-3
    /// A run that leaves any of these out cannot pass.
    static let steps = [512, 8, 1]
    static let texts = ["code", "english", "german", "data"]
    /// The length of a greedy text that the model did not end.
    static let greedyTokens = 300
    /// The length of every reference text.
    static let textTokens = 500
    /// The tokens a reference reading lists at each position, and those of a greedy text.
    static let listed = 5
    static let greedyListed = 2
    /// Of a long text, how many positions at its end are also read one token at a time.
    static let longSinglePositions = 200
}

/// The two ways llama.cpp read each text, and each greedy text.
let textReadings = [".512", ".1"]
let greedyReadings = ["written", "replayed"]

struct ScoredToken: Equatable {
    let id: Int
    let score: Float
}

/// A list as the reference files hold it: [id, score, id, score, ...], best first.
func tokenList(_ values: [Float]) throws -> [ScoredToken] {
    guard !values.isEmpty, values.count.isMultiple(of: 2) else {
        throw ProofFailure("a list of tokens and scores has \(values.count) values")
    }
    return stride(from: 0, to: values.count, by: 2).map { ScoredToken(id: Int(values[$0]), score: values[$0 + 1]) }
}

/// What is kept of one row of our scores.
struct PositionRow {
    /// Best first; the lower id wins a tie, as in llama.cpp's lists.
    let top: [ScoredToken]
    /// Our scores of the tokens in `top`, of those the readings list here, and of `gpuPick`.
    let scores: [Int: Float]
    /// The best token as the GPU found it, which is what writing goes on with.
    let gpuPick: Int

    init(top: [ScoredToken], scores: [Int: Float], gpuPick: Int) {
        self.top = top
        self.scores = scores
        self.gpuPick = gpuPick
    }

    init(scores all: UnsafeBufferPointer<Float>, wanted: [Int], gpuPick: Int) throws {
        var best: [ScoredToken] = []
        best.reserveCapacity(CompareLimits.listed + 1)
        var worst = -Float.infinity
        for (id, score) in all.enumerated() {
            guard score.isFinite else { throw ProofFailure("the score of token \(id) is \(score)") }
            if best.count == CompareLimits.listed, score <= worst { continue }
            let at = best.firstIndex { score > $0.score } ?? best.count
            best.insert(ScoredToken(id: id, score: score), at: at)
            if best.count > CompareLimits.listed { best.removeLast() }
            worst = best[best.count - 1].score
        }
        var scores: [Int: Float] = [:]
        for scored in best { scores[scored.id] = scored.score }
        for id in wanted + [gpuPick] {
            guard id >= 0, id < all.count else { throw ProofFailure("token \(id) is outside the vocabulary") }
            scores[id] = all[id]
        }
        self.init(top: best, scores: scores, gpuPick: gpuPick)
    }
}

/// The natural logarithm of the softmax, over the whole vocabulary and in Double, of `token`'s score.
func logProbability(_ scores: UnsafeBufferPointer<Float>, of token: Int) throws -> Double {
    guard token >= 0, token < scores.count else { throw ProofFailure("token \(token) is outside the vocabulary") }
    var top = -Float.infinity
    for score in scores where score > top { top = score }
    var sum = 0.0
    for score in scores { sum += exp(Double(score) - Double(top)) }
    let value = Double(scores[token]) - Double(top) - log(sum)
    guard value.isFinite else { throw ProofFailure("the log-probability of token \(token) is \(value)") }
    return value
}

struct ReferenceReading {
    let top: [[ScoredToken]]
    let logProbabilities: [Double]

    /// The positions from `first` on, with the log-probabilities of the tokens that came after them.
    func from(_ first: Int) -> ReferenceReading {
        ReferenceReading(top: Array(top.dropFirst(first)), logProbabilities: Array(logProbabilities.dropFirst(first)))
    }
}

struct OurReading {
    let rows: [PositionRow]
    let logProbabilities: [Double]
}

struct TextCase {
    let name: String
    let ours: OurReading
    let batched: ReferenceReading
    let single: ReferenceReading
}

/// A position where our pick is not the pick of both readings. The arrays with one entry to a reading are in the order
/// the readings were given.
struct PickDifference {
    let text: String
    var position: Int
    let ourToken: Int
    /// Each reading's pick.
    let picks: [Int]
    /// Our scores of our pick and then of each reading's pick.
    let ourScores: [Float]
    /// Each reading's score of our pick, if it lists it, and of its own.
    let theirScoresOfOurs: [Float?]
    let theirScoresOfPicks: [Float]
    /// How far behind its own pick each reading has ours, over the size of its best score. Nil: not listed, not known.
    let gaps: [Double?]
    let accepted: Bool

    /// The gap that speaks most for us; a token no reading lists is the furthest off.
    var smallestGap: Double { gaps.compactMap { $0 }.min() ?? .infinity }
}

/// `token` is our pick; without it, the best of our scores.
func pickDifference(_ text: String, _ position: Int, _ ours: PositionRow, _ readings: [[ScoredToken]],
                    token: Int? = nil) throws -> PickDifference? {
    guard let id = token ?? ours.top.first?.id else { throw ProofFailure("\(text) \(position): no scores of ours") }
    let best = try readings.map { list in
        guard let first = list.first else { throw ProofFailure("\(text) \(position): a reading lists no token") }
        return first
    }
    if best.allSatisfy({ $0.id == id }) { return nil }
    let theirs = readings.map { list in list.first { $0.id == id }?.score }
    let gaps = zip(best, theirs).map { first, score in
        score.map { (Double(first.score) - Double($0)) / abs(Double(first.score)) }
    }
    let ourScores = try ([id] + best.map(\.id)).map { id in
        guard let score = ours.scores[id] else { throw ProofFailure("\(text) \(position): our score of token \(id) is missing") }
        return score
    }
    let accepted = best.contains { $0.id == id } || gaps.contains { ($0 ?? .infinity) < CompareLimits.nearTie }
    return PickDifference(text: text, position: position, ourToken: id, picks: best.map(\.id), ourScores: ourScores,
                          theirScoresOfOurs: theirs, theirScoresOfPicks: best.map(\.score), gaps: gaps, accepted: accepted)
}

/// Score differences over a text's positions: at each the largest one among the tokens both sides list, over the size of
/// the first side's best score. As `dendrite-check reference-summary` counts them.
struct Spread {
    let median, percentile99, largest: Double
    /// The positions past the near-tie limit, and all positions.
    let over, positions: Int

    init(_ values: [Double]) {
        let sorted = values.sorted()
        median = sorted.isEmpty ? 0 : sorted[sorted.count / 2]
        percentile99 = sorted.isEmpty ? 0 : sorted[sorted.count * 99 / 100]
        largest = sorted.last ?? 0
        over = sorted.filter { $0 > CompareLimits.nearTie }.count
        positions = sorted.count
    }
}

private func largestDifference(_ reading: [ScoredToken], _ scores: [Int: Float]) -> Double? {
    guard let best = reading.first else { return nil }
    var largest = 0.0
    for scored in reading {
        guard let other = scores[scored.id] else { continue }
        largest = max(largest, abs(Double(scored.score) - Double(other)) / abs(Double(best.score)))
    }
    return largest
}

/// Our scores of every token a reading lists.
private func ourDifference(_ reading: [ScoredToken], _ ours: PositionRow, _ place: String) throws -> Double {
    guard reading.allSatisfy({ ours.scores[$0.id] != nil }), let largest = largestDifference(reading, ours.scores) else {
        throw ProofFailure("\(place): our score of a listed token is missing")
    }
    return largest
}

/// Ours against each reading, and llama.cpp's own two readings against each other.
struct ScoreDifferences {
    let name: String
    let batched, single, llama: Spread
}

struct MeanLogProbabilities {
    let name: String
    let ours, batched, single: Double
}

struct StepJudgement {
    let positions: Int
    /// The share of equal top picks against each of `textReadings`.
    let equalShares: [Double]
    var differences: [PickDifference]
    /// One for each text, then one over all of them; the same for the next.
    let scoreDifferences: [ScoreDifferences]
    let logProbabilities: [MeanLogProbabilities]
    let failures: [String]
}

private func mean(_ values: [Double]) -> Double { values.isEmpty ? 0 : values.reduce(0, +) / Double(values.count) }

/// One step size: every text at every position.
func judgeStep(_ texts: [TextCase]) throws -> StepJudgement {
    var differences: [PickDifference] = []
    var spreads: [ScoreDifferences] = []
    var means: [MeanLogProbabilities] = []
    var all: (batched: [Double], single: [Double], llama: [Double]) = ([], [], [])
    var logs: (ours: [Double], batched: [Double], single: [Double]) = ([], [], [])
    var positions = 0, wrong = 0
    var equal = [0, 0]
    for text in texts {
        let count = text.batched.top.count
        guard count > 0, text.single.top.count == count, text.ours.rows.count == count else {
            throw ProofFailure("\(text.name): \(text.ours.rows.count) rows of ours, \(count) and \(text.single.top.count) of llama.cpp's")
        }
        for values in [text.ours.logProbabilities, text.batched.logProbabilities, text.single.logProbabilities] {
            guard values.count == count - 1, values.allSatisfy(\.isFinite) else {
                throw ProofFailure("\(text.name): \(values.count) log-probabilities for \(count) positions, or one that is not a number")
            }
        }
        var batched: [Double] = [], single: [Double] = [], llama: [Double] = []
        for position in 0..<count {
            let ours = text.ours.rows[position], first = text.batched.top[position], second = text.single.top[position]
            let difference = try pickDifference(text.name, position, ours, [first, second])
            if let difference { differences.append(difference) }
            let pick = ours.top[0].id
            if ours.gpuPick != pick { wrong += 1 }
            if pick == first[0].id { equal[0] += 1 }
            if pick == second[0].id { equal[1] += 1 }
            batched.append(try ourDifference(first, ours, "\(text.name) \(position)"))
            single.append(try ourDifference(second, ours, "\(text.name) \(position)"))
            // Only the tokens both list are known on both sides of llama.cpp's own pair.
            let other = Dictionary(second.map { ($0.id, $0.score) }, uniquingKeysWith: { first, _ in first })
            llama.append(largestDifference(first, other) ?? 0)
        }
        positions += count
        spreads.append(ScoreDifferences(name: text.name, batched: Spread(batched), single: Spread(single), llama: Spread(llama)))
        means.append(MeanLogProbabilities(name: text.name, ours: mean(text.ours.logProbabilities),
                                          batched: mean(text.batched.logProbabilities), single: mean(text.single.logProbabilities)))
        all.batched += batched
        all.single += single
        all.llama += llama
        logs.ours += text.ours.logProbabilities
        logs.batched += text.batched.logProbabilities
        logs.single += text.single.logProbabilities
    }
    guard positions > 0 else { throw ProofFailure("no positions to judge") }
    spreads.append(ScoreDifferences(name: "all", batched: Spread(all.batched), single: Spread(all.single), llama: Spread(all.llama)))
    let total = MeanLogProbabilities(name: "all", ours: mean(logs.ours), batched: mean(logs.batched), single: mean(logs.single))
    means.append(total)

    let shares = equal.map { Double($0) / Double(positions) }
    var failures = wrongPicks(wrong)
    for (reading, share) in zip(textReadings, shares) where !(share >= CompareLimits.equalShare) {
        failures.append(String(format: "equal picks against %@: %.2f %%", reading, share * 100))
    }
    let unaccepted = differences.filter { !$0.accepted }.count
    if unaccepted > 0 { failures.append("\(unaccepted) different picks that are not accepted") }
    let off = abs(total.ours - total.single) / abs(total.single)
    if logs.single.count > 0, !(off <= CompareLimits.meanLogProbability) {
        failures.append(String(format: "mean log-probability %.6f, %.3f %% from the single reading's %.6f", total.ours, off * 100, total.single))
    }
    return StepJudgement(positions: positions, equalShares: shares, differences: differences, scoreDifferences: spreads,
                         logProbabilities: means, failures: failures)
}

// MARK: - Greedy

struct GreedyReference {
    let written: [Int]
    /// At each position the two best as llama.cpp wrote, and with the whole sequence read again.
    let top, replayedTop: [[ScoredToken]]
}

struct GreedyJudgement {
    /// The first of them whose token is not the written one is where our own writing leaves llama.cpp's.
    let differences: [PickDifference]
    let failures: [String]

    var first: PickDifference? { differences.first { $0.ourToken != $0.picks[0] } }
}

/// `rows[i]` is what we made of the prompt and llama.cpp's first `i` written tokens. Up to the first difference those are
/// our own tokens too, so these rows also say what we would have written.
func judgeGreedy(_ name: String, _ rows: [PositionRow], _ reference: GreedyReference) throws -> GreedyJudgement {
    let count = reference.written.count
    guard count > 0, rows.count == count, reference.top.count == count, reference.replayedTop.count == count else {
        throw ProofFailure("greedy \(name): \(rows.count) rows of ours for \(count) written tokens")
    }
    var differences: [PickDifference] = []
    for position in 0..<count {
        guard reference.top[position].first?.id == reference.written[position] else {
            throw ProofFailure("greedy \(name) \(position): the written token is not the listed pick")
        }
        let lists = [reference.top[position], reference.replayedTop[position]]
        if let difference = try pickDifference(name, position, rows[position], lists) { differences.append(difference) }
    }
    let unaccepted = differences.filter { !$0.accepted }.count
    var failures = wrongPicks(rows.filter { $0.gpuPick != $0.top.first?.id }.count).map { "greedy \(name), fed: \($0)" }
    if unaccepted > 0 { failures.append("greedy \(name), fed: \(unaccepted) different picks that are not accepted") }
    return GreedyJudgement(differences: differences, failures: failures)
}

private func wrongPicks(_ count: Int) -> [String] {
    count == 0 ? [] : ["\(count) rows where the GPU's top token is not the best of the row's scores"]
}

struct FreeJudgement {
    /// What we wrote: the GPU's pick at each position, fed back.
    let written: [Int]
    /// The first position where it leaves llama.cpp's text. After it the two texts have different pasts.
    let first: PickDifference?
    let failures: [String]
}

/// `rows[i]` is what we made of the prompt and our own first `i` written tokens.
func judgeFree(_ name: String, _ rows: [PositionRow], _ reference: GreedyReference, endOfText: Set<Int>) throws -> FreeJudgement {
    let count = reference.written.count
    guard count > 0, reference.top.count == count, reference.replayedTop.count == count else {
        throw ProofFailure("greedy \(name): the reference lists do not fit its \(count) written tokens")
    }
    let written = rows.map(\.gpuPick)
    guard let last = written.last, endOfText.contains(last) || written.count >= count,
          !written.dropLast().contains(where: endOfText.contains) else {
        throw ProofFailure("greedy \(name): \(written.count) tokens of our own, which is not where writing stops")
    }
    var first: PickDifference?
    if let position = zip(written, reference.written).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset {
        first = try pickDifference(name, position, rows[position], [reference.top[position], reference.replayedTop[position]],
                                   token: written[position])
    }
    var failures = wrongPicks(rows.filter { $0.gpuPick != $0.top.first?.id }.count).map { "greedy \(name), free: \($0)" }
    if let first, !first.accepted { failures.append("greedy \(name), free: the first difference is not accepted") }
    return FreeJudgement(written: written, first: first, failures: failures)
}

/// Why a run with these choices cannot pass, if it leaves something out.
func partialRun(steps: [Int], texts: [String]) -> String? {
    Set(CompareLimits.steps).isSubset(of: steps) && Set(CompareLimits.texts).isSubset(of: texts)
        ? nil : "a partial run: not every step size and text was compared"
}

// MARK: - Markdown

/// The rows of the results document, so that no figure is moved by hand.
let picksHeader = [
    "| step | equal to the batched reading | equal to the single reading | positions with another pick | not accepted |"
        + " mean log-probability, distance from the single reading |",
    "| --- | --- | --- | --- | --- | --- |",
]

func picksRow(_ step: Int, _ judged: StepJudgement) -> String {
    let total = judged.logProbabilities.last
    let off = total.map { $0.single == 0 ? 0 : abs($0.ours - $0.single) / abs($0.single) * 100 } ?? .nan
    let shares = judged.equalShares.map { String(format: "%.2f %%", $0 * 100) }.joined(separator: " | ")
    return "| \(step) | \(shares) | \(judged.differences.count) | \(judged.differences.filter { !$0.accepted }.count) | "
        + String(format: "%.3f %% |", off)
}

let meanHeader = ["| step | text | Dendrite | llama.cpp batched | llama.cpp single |", "| --- | --- | --- | --- | --- |"]

func meanRows(_ step: Int, _ judged: StepJudgement) -> [String] {
    judged.logProbabilities.map {
        String(format: "| \(step) | \($0.name) | %.6f | %.6f | %.6f |", $0.ours, $0.batched, $0.single)
    }
}

let spreadHeader = ["| text | what | median | 99th percentile | largest | over 1e-3 |", "| --- | --- | --- | --- | --- | --- |"]

/// Text by text: ours at each step size against both readings, then llama.cpp's readings against each other.
func spreadRows(_ steps: [(Int, StepJudgement)]) -> [String] {
    guard let first = steps.first?.1 else { return [] }
    func row(_ name: String, _ what: String, _ spread: Spread) -> String {
        String(format: "| \(name) | \(what) | %.1e | %.1e | %.1e | %d |", spread.median, spread.percentile99, spread.largest, spread.over)
    }
    return first.scoreDifferences.indices.flatMap { index in
        let name = first.scoreDifferences[index].name
        let ours = steps.flatMap { step, judged in
            let spreads = judged.scoreDifferences[index]
            return [row(name, "ours, \(step) to a step, against .512", spreads.batched),
                    row(name, "ours, \(step) to a step, against .1", spreads.single)]
        }
        return ours + [row(name, "llama.cpp against itself", first.scoreDifferences[index].llama)]
    }
}

/// `readings` names the two ways llama.cpp read, in the order the differences hold them.
func differenceHeader(_ readings: [String]) -> [String] {
    ["| step | text, position | Dendrite's pick | pick: \(readings.joined(separator: " / ")) |"
        + " Dendrite's scores: its pick / \(readings.map { "\($0)'s" }.joined(separator: " / ")) |"
        + readings.map { " \($0)'s scores: its pick / Dendrite's, gap |" }.joined() + " accepted |",
     String(repeating: "| --- ", count: 6 + readings.count) + "|"]
}

/// A token's number and text for a table cell.
func tokenCell(_ id: Int, _ bytes: [UInt8]) -> String {
    let text = String(decoding: bytes, as: UTF8.self).debugDescription.replacingOccurrences(of: "|", with: "\\|")
    let fence = text.contains("`") ? "``" : "`"
    return "\(id) \(fence)\(text)\(fence)"
}

/// In each reading's column its own pick's score comes first, then its score of ours, as the header says.
func differenceRows(_ differences: [PickDifference], step: String, token: (Int) -> String) -> [String] {
    differences.map { difference in
        let readings = difference.picks.indices.map { index in
            let ours = difference.theirScoresOfOurs[index].map { "\($0)" } ?? "not listed"
            let gap = difference.gaps[index].map { String(format: "%.2e", $0) } ?? "unknown"
            return "\(difference.theirScoresOfPicks[index]) / \(ours), \(gap)"
        }
        let cells = [step, "\(difference.text) \(difference.position)", token(difference.ourToken),
                     difference.picks.map(token).joined(separator: " / "),
                     difference.ourScores.map { "\($0)" }.joined(separator: " / ")]
            + readings + [difference.accepted ? "accepted" : "NOT ACCEPTED"]
        return "| " + cells.joined(separator: " | ") + " |"
    }
}

let greedyHeader = [
    "| text | run | positions | first difference from llama.cpp's text | positions with another pick | not accepted |",
    "| --- | --- | --- | --- | --- | --- |",
]

func greedyRows(_ name: String, free: FreeJudgement, fed: GreedyJudgement, positions: Int) -> [String] {
    func place(_ difference: PickDifference?) -> String { difference.map { "at position \($0.position)" } ?? "none" }
    let counted = free.first == nil ? "0" : "1 (the first difference)"
    return ["| \(name) | written freely by Dendrite | \(free.written.count) | \(place(free.first)) | \(counted) | "
                + "\(free.first.map { $0.accepted ? 0 : 1 } ?? 0) |",
            "| \(name) | fed llama.cpp's written tokens | \(positions) | \(place(fed.first)) | \(fed.differences.count) | "
                + "\(fed.differences.filter { !$0.accepted }.count) |"]
}

// MARK: - What must hold before anything is run

func requireNoRepeats<T: Hashable>(_ values: [T], in what: String) throws {
    guard Set(values).count == values.count else { throw ProofFailure("\(what): the same one twice") }
}

func requireGreedyNames(_ names: [String], prompts: [String]) throws {
    try requireNoRepeats(names, in: "greedy.json")
    try requireNoRepeats(prompts, in: "prompts.json")
    guard Set(names) == Set(prompts) else {
        throw ProofFailure("greedy.json has \(names.sorted()), prompts.json has \(prompts.sorted())")
    }
}

func requireTextLength(_ count: Int, of name: String) throws {
    guard count == CompareLimits.textTokens else {
        throw ProofFailure("\(name): \(count) tokens, not \(CompareLimits.textTokens)")
    }
}
