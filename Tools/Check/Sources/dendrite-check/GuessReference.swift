import Foundation
import llama

/// llama.cpp's guesses over the committed texts, which Dendrite's drafting is compared with. The file and its format are
/// described in Tests/Fixtures/reference/README.md.

/// As many as Bismuth drafts in a round of the usual length.
let referenceDepth = 4

struct LayerGuess {
    /// The two best tokens, best first.
    let best: [Scored]
    /// The layer's own state, which the next guess of a chain is made from.
    let state: [Float]
}

/// The MTP layer over one text. A protocol so that the order of what it is asked can be tested without the model.
protocol DraftingLayer {
    /// Takes the text's own tokens of `range` into the cache, each with the model's state of the token before it.
    func follow(_ range: Range<Int>) throws
    /// The guess after `token`, which is at `position`; without a state, the model's state of the token before it.
    func guess(_ token: Int, state: [Float]?, at position: Int) throws -> LayerGuess
    func forget(from position: Int) throws
}

/// `range` in the pieces llama.cpp is given: whole, or `rows` tokens at a time.
func pieces(_ range: Range<Int>, rows: Int?) -> [Range<Int>] {
    guard !range.isEmpty else { return [] }
    let size = rows ?? range.count
    return stride(from: range.lowerBound, to: range.upperBound, by: size).map { $0..<min($0 + size, range.upperBound) }
}

/// 0, 1, every 8th position from 8 on, and the last: the ends of the text, where the cache holds nothing or all of it.
func guessPositions(_ count: Int) -> [Int] {
    Set([0, 1, count - 1] + stride(from: 8, to: count, by: 8)).filter { (0..<count).contains($0) }.sorted()
}

struct GuessFileText: Codable {
    var name: String
    var positions: [Int]
    var guesses: [[Int]] = []
    var second: [[Int]] = []
    var best: [[Float]] = []
    var gap: [[Float]] = []
}

struct GuessFile: Codable {
    var depth: Int
    /// The file that guessed; nil in a file written before this was recorded.
    var model: ModelInfo?
    /// How many tokens llama.cpp took at once, in reading the text and in the layer's following of it: 1, or nil for the
    /// whole text to a decode. Said in the file, because many at once changes its scores for some weight formats.
    var rows: Int?
    var texts: [GuessFileText]
}

/// Drafts as Bismuth does: at each position the layer has followed the tokens before it, the first guess is made from the
/// picked token and the model's state, each further one from the guess before and the layer's own state, and the chain is
/// removed again.
func guessChains(_ layer: some DraftingLayer, name: String, tokens: [Int32], positions: [Int], depth: Int) throws -> GuessFileText {
    var text = GuessFileText(name: name, positions: positions)
    var followed = 0
    for position in positions {
        if position > followed {
            try layer.follow(followed..<position)
            followed = position
        }
        var token = Int(tokens[position])
        var state: [Float]?
        var chain: [LayerGuess] = []
        for step in 0..<depth {
            let guess = try layer.guess(token, state: state, at: position + step)
            chain.append(guess)
            token = guess.best[0].id
            state = guess.state
        }
        try layer.forget(from: position)
        text.guesses.append(chain.map { $0.best[0].id })
        text.second.append(chain.map { $0.best[1].id })
        text.best.append(chain.map { $0.best[0].score })
        text.gap.append(chain.map { $0.best[0].score - $0.best[1].score })
    }
    return text
}

/// The first guess at each position with the layer following one token at a time, as `accept` drives it, to hold against
/// the chains above, which follow up to eight at once.
func guessInTurn(_ layer: some DraftingLayer, tokens: [Int32], positions: [Int]) throws -> [[Scored]] {
    let asked = Set(positions)
    var first: [[Scored]] = []
    for position in tokens.indices {
        if asked.contains(position) {
            first.append(try layer.guess(Int(tokens[position]), state: nil, at: position).best)
            try layer.forget(from: position)
        }
        try layer.follow(position..<position + 1)
    }
    return first
}

private struct LlamaLayer: DraftingLayer {
    let model: FullModel
    let tokens: [Int32]
    /// The model's state after each token.
    let states: [[Float]]
    let rows: Int?

    /// There is no state before the first token.
    private func before(_ position: Int) -> [Float] {
        position == 0 ? [Float](repeating: 0, count: model.width) : states[position - 1]
    }

    func follow(_ range: Range<Int>) throws {
        for piece in pieces(range, rows: rows) {
            try model.draft(Array(tokens[piece]), states: piece.map(before), at: piece.lowerBound, scores: false)
        }
    }

    func guess(_ token: Int, state: [Float]?, at position: Int) throws -> LayerGuess {
        try model.draft([llama_token(token)], states: [state ?? before(position)], at: position)
        let drafter = try model.drafter()
        let scores = UnsafeBufferPointer(start: try model.logits(drafter, row: 0), count: model.vocabSize)
        let best = try bestTokens(scores, count: 2)
        let own = try require(llama_get_embeddings_nextn_ith(drafter, 0), "no state from the MTP layer")
        return LayerGuess(best: best, state: Array(UnsafeBufferPointer(start: own, count: model.width)))
    }

    func forget(from position: Int) throws {
        guard llama_memory_seq_rm(llama_get_memory(try model.drafter()), 0, llama_pos(position), -1) else {
            throw CheckError("could not roll back MTP")
        }
    }
}

/// Writes the guesses of the four texts whose token ids are in `directory`, and prints how far the first text's first
/// guesses agree with those of the layer driven one token at a time.
func guesses(modelPath: String, directory: URL, out: URL, rows: Int? = nil) throws {
    // Before the model, which takes long to load.
    let shape = try ModelShape(path: modelPath)
    let url = try fixtureInput("tokens.json", in: directory, for: shape)
    let tokens = try JSONDecoder().decode(TokensFile.self, from: Data(contentsOf: url))
    let texts = try textNames.map { name in (name, try require(tokens.texts[name], "no tokens for \(name)")) }
    let info = try modelInfo(path: modelPath, shape: shape)
    try requireRightModel(writingIn: out.deletingLastPathComponent(), info, shortName: shape.shortName, replacing: out)
    // Read as `accept` reads its prompts.
    let model = try FullModel(path: modelPath, microBatch: 256, hostStates: true, guessing: true)
    func layer(_ text: [Int32]) throws -> LlamaLayer {
        model.clear()
        var states: [[Float]] = []
        for piece in pieces(text.indices, rows: rows) {
            try watched("a decode", limit: 60) { try model.decode(Array(text[piece]), at: piece.lowerBound, allLogits: true) }
            states += try (0..<piece.count).map { try model.hiddenState(row: $0) }
        }
        return LlamaLayer(model: model, tokens: text, states: states, rows: rows)
    }
    var file = GuessFile(depth: referenceDepth, model: info, rows: rows, texts: [])
    for (name, text) in texts {
        let drafting = try layer(text)
        file.texts.append(try watched("the guesses", limit: 120) {
            try guessChains(drafting, name: name, tokens: text, positions: guessPositions(text.count), depth: referenceDepth)
        })
        print("\(name): \(file.texts.last?.positions.count ?? 0) positions")
        fflush(stdout)
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    try encoder.encode(file).write(to: out)

    let (name, text) = texts[0]
    let chains = file.texts[0]
    let drafting = try layer(text)
    let inTurn = try watched("the guesses in turn", limit: 120) {
        try guessInTurn(drafting, tokens: text, positions: chains.positions)
    }
    let equal = inTurn.indices.filter { inTurn[$0][0].id == chains.guesses[$0][0] }.count
    let apart = inTurn.indices.map { abs(inTurn[$0][0].score - chains.best[$0][0]) / abs(chains.best[$0][0]) }.max() ?? 0
    print("\(name), one token at a time: \(equal) of \(inTurn.count) first guesses equal, best scores at most "
        + String(format: "%.2e apart (share of the best)", apart))
}
