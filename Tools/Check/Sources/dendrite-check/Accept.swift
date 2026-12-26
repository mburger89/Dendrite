import Foundation
import llama

/// What one prompt's text gave: at each position, how many of the MTP layer's chain of guesses were right before the first
/// wrong one.
struct Acceptance: Codable {
    let kind: String
    let promptTokens: Int
    let written: Int
    /// The model ended the text itself; otherwise it was cut at the limit.
    let ended: Bool
    let depth: Int
    let right: [Int]
    /// The same, when the guess is the best token of a shorter list only; by the list's name.
    var lists: [String: [Int]] = [:]
}

/// The tokens a guess may be, under a name.
struct GuessList {
    let name: String
    let size: Int
    let ids: [Int]?
}

/// Writes each prompt's answer greedily, one token at a time, then goes through it again as Bismuth drives the MTP layer
/// (MTPDrafter): the layer's cache holds every token with the model's hidden state of the one before it, and at each
/// position a chain of guesses is made from the true state, each further one from the layer's own state, and removed again.
///
/// The guesses are made with the written tokens fed in. While a chain is right that is exactly what it would have fed itself,
/// so one set of logits per step serves the full vocabulary and every shorter list at once; a chain that has gone wrong is
/// not looked at again.
func accept(modelPath: String, indices: [Int], limit: Int, out: URL, sizes: [Int] = [], files: [(String, URL)] = [], depth: Int = 8) throws {
    // Before the model is loaded, so that a bad file costs no time.
    let listed = try files.map { name, url in (name, try tokenList(name, url)) }
    let model = try FullModel(path: modelPath, microBatch: 256, hostStates: true, guessing: true)
    let special = specialTokens(try require(llama_model_get_vocab(model.model), "no vocabulary"))
    var lists = [GuessList(name: "full", size: model.vocabSize, ids: nil)]
    lists += sizes.map { GuessList(name: "order-\($0)", size: $0, ids: firstTokens($0, special: special)) }
    lists += listed.map { name, ids in GuessList(name: name, size: ids.count, ids: ids) }
    for index in indices {
        let prompt = prompts[index]
        model.clear()
        var tokens = try model.tokenize(prompt.chat, parseSpecial: true)
        let promptTokens = tokens.count
        try model.decode(tokens, at: 0, allLogits: true)
        var states = try (0..<promptTokens).map { try model.hiddenState(row: $0) }
        var row = promptTokens - 1
        var ended = false
        while tokens.count - promptTokens < limit {
            let next = try model.best(model.target, row: row)
            tokens.append(next)
            if model.isEnd(next) { ended = true; break }
            try model.decode([next], at: tokens.count - 1, allLogits: true)
            states.append(try model.hiddenState(row: 0))
            row = 0
        }
        let answer = String(decoding: tokens[promptTokens...].flatMap { model.text($0) }, as: UTF8.self)
        try answer.write(to: out.appendingPathComponent("text-\(index).txt"), atomically: true, encoding: .utf8)

        // The state before token p; there is none before the first.
        let zeros = [Float](repeating: 0, count: model.width)
        func before(_ p: Int) -> [Float] { p == 0 ? zeros : states[p - 1] }
        let positions = try draftPositions(prompt.kind, promptTokens: promptTokens, tokens: tokens.count, depth: depth)
        let first = positions.lowerBound
        try model.draft(Array(tokens[0..<first]), states: (0..<first).map(before), at: 0, scores: false)
        var right = [[Int]](repeating: [], count: lists.count)
        for p in positions {
            var counts = [Int](repeating: 0, count: lists.count)
            var alive = Array(lists.indices)
            var state = before(p)
            for step in 0..<depth where !alive.isEmpty {
                try model.draft([tokens[p + step]], states: [state], at: p + step)
                let written = Int(tokens[p + step + 1])
                let scores = UnsafeBufferPointer(start: try model.logits(try model.drafter(), row: 0), count: model.vocabSize)
                alive = alive.filter { bestToken(scores, allowed: lists[$0].ids) == written }
                for i in alive { counts[i] += 1 }
                let pointer = try require(llama_get_embeddings_nextn_ith(try model.drafter(), 0), "no state from the MTP layer")
                state = Array(UnsafeBufferPointer(start: pointer, count: model.width))
            }
            guard llama_memory_seq_rm(llama_get_memory(try model.drafter()), 0, llama_pos(p), -1) else { throw CheckError("could not roll back MTP") }
            for i in lists.indices { right[i].append(counts[i]) }
            try model.draft([tokens[p]], states: [before(p)], at: p, scores: false)
        }
        let result = Acceptance(kind: prompt.kind, promptTokens: promptTokens, written: tokens.count - promptTokens, ended: ended,
                                depth: depth, right: right[0],
                                lists: Dictionary(uniqueKeysWithValues: zip(lists.dropFirst().map(\.name), right.dropFirst())))
        print(String(decoding: try JSONEncoder().encode(result), as: UTF8.self))
        fflush(stdout)
    }
}

/// The token ids of a list file, one to a line.
func tokenList(_ name: String, _ file: URL) throws -> [Int] {
    let ids = try String(contentsOf: file, encoding: .utf8).split(separator: "\n").map { try require(Int($0), "\(name): not a token id") }
    guard !ids.isEmpty else { throw CheckError("\(name): the list is empty") }
    return ids
}

/// The positions of a written text a chain of `depth` guesses starts at: from the prompt's last token to the last one with
/// `depth` written tokens after it.
func draftPositions(_ name: String, promptTokens: Int, tokens: Int, depth: Int) throws -> Range<Int> {
    let first = promptTokens - 1
    guard tokens - depth > first else {
        throw CheckError("\(name): \(tokens - promptTokens) tokens written, depth \(depth) needs at least \(depth)")
    }
    return first..<(tokens - depth)
}

/// Kinds that are not in English are summed up apart, so that the old mean stays comparable.
let otherLanguages: Set<String> = ["German", "Spanish", "Japanese"]

/// The measured times a cost table is made of, in ms: a check of 1, 2, … rows, one guess, and the output table for one row.
struct Costs {
    let checks: [Double]
    let guess: Double
    let output: Double
    let vocabulary: Int
    /// The MTP layer reading the kept tokens, once a round.
    var reading = 0.0
}

/// The shares by depth, kind and list from the lines `accept` printed; with `costs`, ms per written token too (an estimate).
func summarizeAcceptance(_ file: URL, depth: Int = 8, sizes: [String: Int] = [:], costs: Costs? = nil) throws {
    let results = try String(contentsOf: file, encoding: .utf8).split(separator: "\n").filter { $0.hasPrefix("{\"") }
        .map { try JSONDecoder().decode(Acceptance.self, from: Data($0.utf8)) }
    func show(_ values: [Double], _ digits: Int = 3) -> String { values.map { String(format: "%.\(digits)f", $0) }.joined(separator: " ") }
    let names = ["full"] + Set(results.flatMap(\.lists.keys)).sorted()
    /// The size of each list's output table, for the cost of a guess.
    var rows: [String: Int] = [:]
    for list in names {
        for r in results {
            guard let right = list == "full" ? r.right : r.lists[list] else { throw CheckError("\(r.kind): no result for list \(list)") }
            guard !right.isEmpty else { throw CheckError("\(r.kind) [\(list)]: the text is too short for the depth") }
        }
        guard let costs else { continue }
        let size = list == "full" ? costs.vocabulary : sizes[list] ?? list.split(separator: "-").last.flatMap { Int($0) }
        guard let size, (1...costs.vocabulary).contains(size) else { throw CheckError("\(list): no usable size, give --sizes \(list)=N") }
        rows[list] = size
    }
    func line(_ name: String, _ list: String, _ texts: [Acceptance]) {
        // Each text is its own walk: a round does not run from one answer into the next.
        let right = texts.map { list == "full" ? $0.right : $0.lists[list] ?? [] }
        let all = right.flatMap { $0 }
        let walked = (1...depth).map { tokensPerRound(right, depth: $0) }
        let pooled = texts.count > 1
        let shareList = shares(all, depths: depth)
        let expected = expectedTokens(right, depths: depth)
        print("\(name) [\(list)]: written \(texts.reduce(0) { $0 + $1.written }), positions \(all.count)")
        print("  share by depth   \(show(shareList))")
        print("  1 + sum          \(show(expected))\(pooled ? "  (pooled: all tokens / each text's tokens / (1 + its sum), added up)" : "")")
        print("  rounds in turn   \(show(walked))\(pooled ? "  (pooled: all tokens / all rounds)" : "")")
        guard let costs, let size = rows[list] else { return }
        let guess = guessCost(guess: costs.guess, output: costs.output, rows: size, of: costs.vocabulary)
        let deepest = min(depth, costs.checks.count - 1)
        func times(_ tokens: [Double]) -> String {
            show(costPerToken(checks: costs.checks, guess: guess, reading: costs.reading, tokens: Array(tokens.prefix(deepest))), 1)
        }
        let reading = costs.reading > 0
            ? "; this and in turn include \(String(format: "%.2f", costs.reading)) ms a round for the MTP layer reading kept tokens" : ""
        print("  ms/token est.    \(times(expected))  (guess \(String(format: "%.2f", guess)) ms\(reading))")
        print("  in turn est.     \(times(walked))")
    }
    let english = results.filter { !otherLanguages.contains($0.kind) }
    let others = results.filter { otherLanguages.contains($0.kind) }
    for list in names {
        for r in results { line(r.kind + (r.ended ? "" : " (cut)"), list, [r]) }
        if !english.isEmpty { line("all English", list, english) }
        if !others.isEmpty { line("all other languages", list, others) }
    }
}
