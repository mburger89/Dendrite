import Foundation

/// The judging of our guesses against llama.cpp's (Tests/Fixtures/reference/guesses.json). Nothing here touches the GPU or
/// the model.

/// llama.cpp's chains of one text; `guesses[i]` starts at `positions[i]`, and `second`, `best` and `gap` go with it.
struct GuessReferenceText: Codable {
    var name: String
    let positions: [Int]
    let guesses, second: [[Int]]
    let best, gap: [[Double]]
}

struct GuessReference: Codable {
    let depth: Int
    let texts: [GuessReferenceText]

    /// Refuses a file whose lists do not fit each other, so that judging need not look again.
    static func decode(_ data: Data) throws -> GuessReference {
        let file = try JSONDecoder().decode(GuessReference.self, from: data)
        guard file.depth > 0, !file.texts.isEmpty else { throw ProofFailure("the guesses file holds nothing") }
        try requireNoRepeats(file.texts.map(\.name), in: "the guesses file's texts")
        for text in file.texts {
            try requireNoRepeats(text.positions, in: "\(text.name)'s positions")
            let lists = [text.guesses.map(\.count), text.second.map(\.count), text.best.map(\.count), text.gap.map(\.count)]
            let whole = Array(repeating: file.depth, count: text.positions.count)
            guard !text.positions.isEmpty, lists.allSatisfy({ $0 == whole }) else {
                throw ProofFailure("\(text.name): not \(file.depth) guesses, scores and gaps at each of its positions")
            }
        }
        return file
    }
}

/// Our chain at one position of a text.
struct OurGuess {
    let text: String
    let position: Int
    let guesses: [Int32]
}

struct GuessDifference {
    let position: Int
    /// From 1.
    let depth: Int
    let ours, theirs, second: Int
    /// llama.cpp's best score, and how far its second is behind.
    let gap, best: Double

    /// The rule of the whole-model comparison: our token is llama.cpp's second, so close behind its best that either could
    /// have come out. The reference holds no score of any other token, so no other is known to be close.
    var isNearTie: Bool { ours == second && gap < CompareLimits.nearTie * abs(best) }
}

struct GuessTally {
    let name: String
    var compared = 0
    var equal = 0
    var differences: [GuessDifference] = []
    /// Positions we have no chain for, and those where ours stops before the reference's depth.
    var missing: [Int] = []
    var short: [Int] = []

    var equalShare: Double { compared == 0 ? 0 : Double(equal) / Double(compared) }
}

struct GuessJudgement {
    let texts: [GuessTally]
    let all: GuessTally
    let failures: [String]

    var passed: Bool { failures.isEmpty }

    var lines: [String] {
        func counts(_ tally: GuessTally) -> String {
            String(format: "\(tally.name): guesses compared \(tally.compared), equal \(tally.equal) (%.2f %%), differences "
                + "\(tally.differences.count), positions missing \(tally.missing.count), chains short \(tally.short.count)",
                   tally.equalShare * 100)
        }
        let differences = texts.flatMap { text in
            text.differences.map {
                "  \(text.name) position \($0.position), depth \($0.depth): ours \($0.ours), llama.cpp's \($0.theirs) "
                    + "(its second \($0.second)), gap \($0.gap), best \($0.best)\($0.isNearTie ? ", near tie" : "")"
            }
        }
        return texts.map(counts) + [counts(all)] + differences + (passed ? ["passed"] : failures.map { "FAILED: \($0)" })
    }
}

/// A chain is compared up to and with its first difference: the guesses after it had other inputs on the two sides.
func judgeGuesses(_ ours: [OurGuess], against reference: GuessReference) throws -> GuessJudgement {
    var chains: [String: [Int: [Int32]]] = [:]
    for guess in ours {
        guard let text = reference.texts.first(where: { $0.name == guess.text }), text.positions.contains(guess.position) else {
            throw ProofFailure("\(guess.text) \(guess.position): the reference has no guesses there")
        }
        guard guess.guesses.count <= reference.depth else {
            throw ProofFailure("\(guess.text) \(guess.position): \(guess.guesses.count) guesses, the reference has \(reference.depth)")
        }
        guard chains[guess.text, default: [:]].updateValue(guess.guesses, forKey: guess.position) == nil else {
            throw ProofFailure("\(guess.text) \(guess.position): two chains")
        }
    }
    var all = GuessTally(name: "all")
    let texts = reference.texts.map { text in
        var tally = GuessTally(name: text.name)
        for (index, position) in text.positions.enumerated() {
            guard let chain = chains[text.name]?[position] else {
                tally.missing.append(position)
                continue
            }
            if chain.count < reference.depth { tally.short.append(position) }
            for (step, guess) in chain.enumerated() {
                tally.compared += 1
                let theirs = text.guesses[index][step]
                if Int(guess) == theirs {
                    tally.equal += 1
                    continue
                }
                tally.differences.append(GuessDifference(position: position, depth: step + 1, ours: Int(guess), theirs: theirs,
                                                         second: text.second[index][step], gap: text.gap[index][step],
                                                         best: text.best[index][step]))
                break
            }
        }
        all.compared += tally.compared
        all.equal += tally.equal
        all.differences += tally.differences
        all.missing += tally.missing
        all.short += tally.short
        return tally
    }
    var failures: [String] = []
    if all.compared == 0 { failures.append("no guess was compared") }
    if !all.missing.isEmpty { failures.append("\(all.missing.count) positions without our guesses") }
    // The committed texts are far from the end of the context, so every chain of ours has to be whole.
    if !all.short.isEmpty { failures.append("\(all.short.count) chains shorter than \(reference.depth)") }
    if all.compared > 0, all.equalShare < CompareLimits.equalShare {
        failures.append(String(format: "equal guesses: %.2f %%", all.equalShare * 100))
    }
    let far = all.differences.filter { !$0.isNearTie }.count
    if far > 0 { failures.append("\(far) differences that are not near ties") }
    return GuessJudgement(texts: texts, all: all, failures: failures)
}
