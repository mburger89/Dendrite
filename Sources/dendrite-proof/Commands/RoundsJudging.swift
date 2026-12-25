import DendriteQwen

/// The judging of `rounds`, and the reading again of one place of a reply that it needs. Nothing here touches the GPU:
/// the model is behind a protocol.

protocol ReplayStep {
    var topTokens: [Int32] { get }
    func scores(row: Int) -> UnsafeBufferPointer<Float>
}

protocol ReplayedModel: AnyObject {
    associatedtype Step: ReplayStep
    var maxRows: Int { get }
    func reset()
    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step
    func draft(after token: Int32, count: Int) throws -> [Int32]
    func keep(_ accepted: Int) throws
}

/// One place of a reply, read again.
struct Replayed {
    /// The scores the token at that place was picked from.
    let scores: [Float]
    let pick: Int32
    /// Every earlier pick came out as in the reply, so the place is the same one.
    let reproduced: Bool
}

struct PlaceVerdict {
    let passed: Bool
    let text: String
}

/// Reads a reply again up to the pick of `tokens[place]`, asking the model what the writing loop asked it: the prompt as
/// the loop reads it, then each of `rounds` (its rows are the last picked token and the guesses), drafting before it as
/// the loop did and keeping what the loop kept, with one draw of the sampler for every pick. Plain writing is rounds
/// without guesses. Nil: the rounds end before the place.
func replay(_ model: some ReplayedModel, prompt: [Int32], settings: SamplerSettings, tokens: [Int32], rounds: [[Int32]],
            at place: Int) throws -> Replayed? {
    var sampler = try Sampler(settings)
    model.reset()
    var first = 0
    while prompt.count - first > model.maxRows {
        _ = try model.step(Array(prompt[first..<first + model.maxRows]), scores: .none)
        first += model.maxRows
    }
    var step = try model.step(Array(prompt[first...]), scores: .last)
    var left = rounds[...]
    var rows: [Int32] = []
    var row = 0, out = 0
    var reproduced = true
    while true {
        // The scores point into the model's memory, good only while the step's result is kept.
        let (pick, scores) = try withExtendedLifetime(step) {
            let scores = step.scores(row: row)
            let pick = settings.temperature == 0 ? step.topTokens[row] : try sampler.pick(scores)
            return (pick, out == place ? Array(scores) : [])
        }
        if out == place { return Replayed(scores: scores, pick: pick, reproduced: reproduced) }
        if pick != tokens[out] { reproduced = false }
        out += 1
        if row + 1 < rows.count, pick == rows[row + 1] {
            row += 1
        } else {
            if row + 1 < rows.count { try model.keep(row + 1) }
            guard let next = left.popFirst() else { return nil }
            rows = next
            row = 0
            // The guesses are known already; asked for because the loop asked, and the step follows the draft.
            if rows.count > 1 { _ = try model.draft(after: rows[0], count: rows.count - 1) }
            step = try model.step(rows, scores: .all)
        }
    }
}

/// Where two replies first differ; a reply that stops while the other goes on differs there. Nil: they are equal.
func firstDifference(_ plain: [Int32], _ ours: [Int32]) -> Int? {
    if let place = zip(plain, ours).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset { return place }
    return plain.count == ours.count ? nil : min(plain.count, ours.count)
}

/// The tokens a pick can come from: the sampling settings keep 20.
private let sampled = 20

private func best(_ scores: [Float], _ count: Int) -> [Int] {
    var top: [Int] = []
    for (token, score) in scores.enumerated() {
        if top.count == count, let last = top.last, score <= scores[last] { continue }
        top.insert(token, at: top.firstIndex { score > scores[$0] } ?? top.count)
        if top.count > count { top.removeLast() }
    }
    return top
}

/// How far apart two rows of scores are where it can matter: over the 20 best of either, over the size of the first's best.
func rowDistance(_ a: [Float], _ b: [Float]) -> Double {
    let first = best(a, sampled)
    guard let top = first.first else { return .infinity }
    let tokens = Set(first).union(best(b, sampled))
    let largest = tokens.map { abs(Double(a[$0]) - Double(b[$0])) }.max() ?? .infinity
    return largest / abs(Double(a[top]))
}

/// Greedy: the difference passes only as a near tie of plain writing's two best tokens, and only if the rounds read again
/// give our token from scores that are close to plain's.
func judgeGreedyPlace(plain: Replayed, round: Replayed, plainToken: Int32, ourToken: Int32) -> PlaceVerdict {
    guard plain.reproduced, plain.pick == plainToken else {
        return PlaceVerdict(passed: false, text: "plain writing read again does not give its own tokens")
    }
    guard round.reproduced, round.pick == ourToken else {
        return PlaceVerdict(passed: false, text: "the rounds read again do not give their own tokens (\(round.pick) here)")
    }
    let top = best(plain.scores, 2)
    guard top.count == 2, top[0] == Int(plainToken) else {
        return PlaceVerdict(passed: false, text: "plain's token is not the best of its scores")
    }
    let gap = (Double(plain.scores[top[0]]) - Double(plain.scores[top[1]])) / abs(Double(plain.scores[top[0]]))
    let distance = rowDistance(plain.scores, round.scores)
    let near = top[1] == Int(ourToken) && gap < CompareLimits.nearTie && distance < CompareLimits.nearTie
    return PlaceVerdict(passed: near, text: (near ? "near tie" : "NOT a near tie")
        + ": plain's best \(top[0]) (\(plain.scores[top[0]])), second \(top[1]) (\(plain.scores[top[1]])), "
        + "ours \(ourToken), gap \(gap) of the best; the round's scores at most \(distance) of the best apart")
}

/// Sampled: both ways draw the same random number here, so both picks have to come back from their own scores, and the
/// scores have to be close.
func judgeSampledPlace(plain: Replayed, round: Replayed, plainToken: Int32, ourToken: Int32) -> PlaceVerdict {
    guard plain.reproduced, plain.pick == plainToken else {
        return PlaceVerdict(passed: false, text: "plain writing read again does not give its own tokens")
    }
    guard round.reproduced, round.pick == ourToken else {
        return PlaceVerdict(passed: false, text: "the rounds read again do not give their own tokens (\(round.pick) here)")
    }
    let distance = rowDistance(plain.scores, round.scores)
    let near = distance < CompareLimits.nearTie
    let both = [Int(plainToken), Int(ourToken)].map { "\($0): \(plain.scores[$0]) plain, \(round.scores[$0]) round" }
    return PlaceVerdict(passed: near, text: (near ? "near tie" : "NOT explained")
        + ": the same draw picks \(plainToken) alone and \(ourToken) in the round; scores at most \(distance) of the best "
        + "apart; \(both.joined(separator: "; "))")
}

/// Drafts at each position after reading just the tokens before it, the stretches between positions in one step each.
func draftedChains(_ text: String, tokens: [Int32], positions: [Int], depth: Int, read: ([Int32]) throws -> Void,
                   draft: (Int32, Int) throws -> [Int32]) rethrows -> [OurGuess] {
    var done = 0
    return try positions.map { position in
        if position > done {
            try read(Array(tokens[done..<position]))
            done = position
        }
        return OurGuess(text: text, position: position, guesses: try draft(tokens[position], depth))
    }
}

/// Judges the first difference of two replies, at `place`: plain writing is read again one token to a step, the guessed
/// reply by its rounds.
func judgePlace(_ model: some ReplayedModel, prompt: [Int32], settings: SamplerSettings, plain: [Int32], guessed: [Int32],
                rounds: [[Int32]], at place: Int) throws -> PlaceVerdict {
    guard place < plain.count, place < guessed.count else {
        return PlaceVerdict(passed: false, text: "one reply stops where the other goes on")
    }
    guard let first = try replay(model, prompt: prompt, settings: settings, tokens: plain,
                                 rounds: plain.prefix(place).map { [$0] }, at: place) else {
        return PlaceVerdict(passed: false, text: "plain writing cannot be read again up to here")
    }
    guard let second = try replay(model, prompt: prompt, settings: settings, tokens: guessed, rounds: rounds,
                                  at: place) else {
        return PlaceVerdict(passed: false, text: "the rounds cannot be read again up to here")
    }
    return settings.temperature == 0
        ? judgeGreedyPlace(plain: first, round: second, plainToken: plain[place], ourToken: guessed[place])
        : judgeSampledPlace(plain: first, round: second, plainToken: plain[place], ourToken: guessed[place])
}

/// How two replies with the same tokens can still differ: in why they ended, or in how much they wrote. Nil: in neither.
func endingDifference(_ plain: WriteStatistics, _ guessed: WriteStatistics) -> String? {
    plain.end == guessed.end && plain.writtenTokens == guessed.writtenTokens ? nil
        : "the same tokens, but plain ended \(plain.end) after \(plain.writtenTokens) written and guessing "
            + "\(guessed.end) after \(guessed.writtenTokens)"
}

/// The reply ended with a token the last round had guessed right, so the end was met inside a round: the reply ends with
/// that round's guesses up to an end token.
func endWasGuessed(tokens: [Int32], rounds: [[Int32]], endOfText: Set<Int32>) -> Bool {
    guard let rows = rounds.last else { return false }
    return rows.indices.dropFirst().contains { last in
        endOfText.contains(rows[last]) && tokens.suffix(last).elementsEqual(rows[1...last])
    }
}

/// What `--prompts` names, all of them without it.
func chosenPrompts(_ text: String?, of count: Int) throws -> [Int] {
    guard let text else { return Array(0..<count) }
    let chosen = try text.split(separator: ",").map { name in
        guard let index = Int(name), (0..<count).contains(index) else {
            throw ProofFailure("--prompts takes 0 to \(count - 1), not '\(name)'")
        }
        return index
    }
    guard !chosen.isEmpty else { throw ProofFailure("--prompts names no prompt") }
    return chosen
}

/// What the verdict on the whole run needs of one reply written both ways.
struct ReplyResult {
    let name: String
    /// Asked for an answer that the model should end by itself, well before the limit.
    let short: Bool
    /// Equal, or different only at a near tie.
    let passed: Bool
    /// Written with guessing.
    let tokens: Int
    let endedByItself: Bool
    let made, kept: Int
}

/// A reply of at most this many tokens may be over before a guess is made.
private let fewTokens = 8

/// Throws for a run that does not show the text to be the same: a reply differs, or what was to be tried never happened.
func requireRoundsPass(_ replies: [ReplyResult]) throws {
    var failures: [String] = []
    if replies.isEmpty { failures.append("nothing was compared") }
    let differing = replies.filter { !$0.passed }.count
    if differing > 0 { failures.append("\(differing) replies differ with no near tie") }
    let unguessed = replies.filter { $0.tokens > fewTokens && $0.made == 0 }.map(\.name)
    if !unguessed.isEmpty { failures.append("no guess was made in \(unguessed.joined(separator: "; "))") }
    if !replies.isEmpty, replies.allSatisfy({ $0.kept == 0 }) { failures.append("no guess was right in the whole run") }
    let short = replies.filter(\.short)
    if !short.isEmpty, !short.contains(where: \.endedByItself) {
        failures.append("no reply of the short prompts ended by itself")
    }
    guard failures.isEmpty else { throw ProofFailure(failures.joined(separator: "; ")) }
}
