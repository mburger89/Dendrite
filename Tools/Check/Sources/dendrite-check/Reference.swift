import DendriteSpeed
import Foundation
import llama

/// llama.cpp's reference answers, which Dendrite's whole model is compared with. The files and their format are described
/// in Tests/Fixtures/reference/README.md.

struct Scored: Equatable {
    let id: Int
    let score: Float
}

/// The `count` best tokens, best first; the lower id wins a tie, as in `bestToken`. A score that is not a number is an
/// error: it has no place in any order, and every score of every reading passes through here.
func bestTokens(_ scores: UnsafeBufferPointer<Float>, count: Int) throws -> [Scored] {
    var best: [Scored] = []
    for (id, score) in scores.enumerated() {
        if score.isNaN { throw CheckError("the score of token \(id) is not a number") }
        if best.count == count, let last = best.last, score <= last.score { continue }
        let at = best.firstIndex { score > $0.score } ?? best.count
        best.insert(Scored(id: id, score: score), at: at)
        if best.count > count { best.removeLast() }
    }
    return best
}

/// The natural logarithm of the softmax of `token`'s score.
func logProbability(_ scores: UnsafeBufferPointer<Float>, of token: Int) -> Double {
    var top = -Float.infinity
    for score in scores where score > top { top = score }
    var sum = 0.0
    for score in scores { sum += exp(Double(score) - Double(top)) }
    return Double(scores[token]) - Double(top) - log(sum)
}

/// One way of reading a text: the best tokens after each position, and for all but the last the log-probability of the
/// token that really came next.
struct Reading {
    let top: [[Scored]]
    let logProbabilities: [Double]
}

/// The plan's limit: two picks are a near tie when their scores differ by less than this share of the best score's size.
private let nearTieLimit = 1e-3

/// An unknown gap is no near tie: nothing shows that it is small.
func isNearTie(_ gap: Double?) -> Bool { gap.map { $0 < nearTieLimit } ?? false }

struct Difference {
    let position: Int
    /// How far apart the first reading's scores of the two picks are, over the size of its best score; nil when it does not
    /// list the other reading's pick.
    let gap: Double?
    /// The same in the second reading.
    let otherGap: Double?
}

struct Comparison {
    let positions: Int
    let differences: [Difference]
    /// At each position, the largest difference between the two readings' scores of a token both list, over the size of the
    /// best score.
    let scoreDifferences: [Double]
    var largestScoreDifference: Double { scoreDifferences.max() ?? 0 }
    let meanLogProbability: Double
    let otherMeanLogProbability: Double
}

private func mean(_ values: [Double]) -> Double { values.reduce(0, +) / Double(max(1, values.count)) }

/// How far `pick` is behind the best of `row`, over the best score's size; nil when the row does not list it.
private func gap(to pick: Int, in row: [Scored]) -> Double? {
    guard let best = row.first, let other = row.first(where: { $0.id == pick }) else { return nil }
    return (Double(best.score) - Double(other.score)) / abs(Double(best.score))
}

func compareReadings(_ first: Reading, _ second: Reading) throws -> Comparison {
    guard first.top.count == second.top.count, first.logProbabilities.count == second.logProbabilities.count else {
        throw CheckError("""
            the readings disagree in length: \(first.top.count) and \(second.top.count) positions, \
            \(first.logProbabilities.count) and \(second.logProbabilities.count) log-probabilities
            """)
    }
    var differences: [Difference] = []
    var scoreDifferences: [Double] = []
    for (position, (a, b)) in zip(first.top, second.top).enumerated() {
        guard let best = a.first, let other = b.first else { throw CheckError("no scores at position \(position)") }
        let size = abs(Double(best.score))
        var largest = 0.0
        for scored in b {
            if let same = a.first(where: { $0.id == scored.id }) {
                largest = max(largest, abs(Double(same.score) - Double(scored.score)) / size)
            }
        }
        scoreDifferences.append(largest)
        if best.id != other.id {
            differences.append(Difference(position: position, gap: gap(to: other.id, in: a), otherGap: gap(to: best.id, in: b)))
        }
    }
    return Comparison(positions: first.top.count, differences: differences, scoreDifferences: scoreDifferences,
                      meanLogProbability: mean(first.logProbabilities), otherMeanLogProbability: mean(second.logProbabilities))
}

// MARK: - Files

let textTokens = 500
let textNames = ["code", "english", "german", "data"]
/// A text that is longer than the others and lies in a folder of its own, read when `--texts` names it.
let longName = "long"
let greedyLength = 300
/// Room for the long text of about 9,000 tokens, past the positions where Devstral changes its queries.
let longContextTokens = 9216

/// Which model file was read, without saying where it is.
struct ModelInfo: Codable, Equatable {
    var bytes: Int
    /// The file's `general.file_type`.
    var fileType: String
}

/// How llama.cpp read the text, which changes how it rounds.
struct How: Codable, Equatable {
    var llamaCpp = "b13468"
    var batch: Int
    var microBatch: Int
    var tokensPerDecode: Int
    var cacheType = "f16"
    var rollbackSnapshots = Int(FullModel.rollbackSnapshots)
    var contextLength: Int
    /// What llama.cpp said about flash attention, which was left to it ("auto").
    var flashAttention: [String]
    var model: ModelInfo?
    /// How many runs a reading of a long text took, each going on from the state the last one saved; else absent.
    var pieces: Int?

    /// Everything but how many tokens went into a decode, which is what two readings are meant to differ in.
    func sameSetup(as other: How) -> Bool {
        var this = self
        this.tokensPerDecode = other.tokensPerDecode
        this.pieces = other.pieces
        return this == other
    }
}

/// `top[i]` is [id, score, id, score, ...], best first.
struct ReadingFile: Codable {
    var how: How
    var top: [[Float]]
    var logProbabilities: [Float]

    var reading: Reading {
        Reading(top: top.map(scored), logProbabilities: logProbabilities.map(Double.init))
    }

    /// Refuses a file that is not a whole reading of a text, `perDecode` tokens at a time.
    func check(_ name: String, perDecode: Int) throws {
        guard top.count == textTokens, logProbabilities.count == textTokens - 1 else {
            throw CheckError("\(name): \(top.count) rows and \(logProbabilities.count) log-probabilities, not \(textTokens) and \(textTokens - 1)")
        }
        guard top.allSatisfy({ !$0.isEmpty && $0.count % 2 == 0 }) else { throw CheckError("\(name): a row is not pairs of id and score") }
        guard how.tokensPerDecode == perDecode else {
            throw CheckError("\(name): read \(how.tokensPerDecode) at a time, not \(perDecode)")
        }
    }
}

private func flat(_ scores: [Scored]) -> [Float] { scores.flatMap { [Float($0.id), $0.score] } }
private func scored(_ values: [Float]) -> [Scored] {
    stride(from: 0, to: values.count - 1, by: 2).map { Scored(id: Int(values[$0]), score: values[$0 + 1]) }
}

struct GreedyPrompt: Codable {
    var name: String
    var user: String
}

struct GreedyText: Codable {
    var name: String
    var promptTokens: [Int32]
    var written: [Int32]
    var ended: Bool
    var text: String
    /// The two best after the last prompt token and after each written token but the last, so `top[i]` chose `written[i]`.
    var top: [[Float]]
    /// The same positions, with the whole sequence read again in batches of 512.
    var replayedTop: [[Float]]
    /// Whether llama.cpp read the prompt one token at a time, so that what it wrote is its exact reading; absent in files
    /// written before this was recorded.
    var promptOneByOne: Bool?
    /// The share of `written` that stands in the prompt too (`copy-reference` only).
    var copied: Float?
}

struct GreedyFile: Codable {
    var how: How
    var texts: [GreedyText]
}

struct TokensFile: Codable {
    var texts: [String: [Int32]]
    var prompts: [String: [Int32]]
    /// The start token every text and prompt begins with; left out where the vocabulary adds none.
    var start: Int32?
}

/// The replies a file already holds. Only a file that is not there holds none: one that cannot be read must not be
/// written over.
func writtenTexts(in url: URL) throws -> [GreedyText] {
    guard FileManager.default.fileExists(atPath: url.path) else { return [] }
    return try read(GreedyFile.self, from: url).texts
}

func write<T: Encodable>(_ value: T, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    try encoder.encode(value).write(to: url)
}

func read<T: Decodable>(_ type: T.Type, from url: URL) throws -> T {
    try JSONDecoder().decode(type, from: Data(contentsOf: url))
}

// MARK: - Tokens

/// The first `count` tokens of `text`, and the text cut to them when it was longer. The cut is read back before anyone
/// writes it over the text: cutting can change how the last characters are split.
/// `start` is the vocabulary's start token, which stands in front and is one of the `count`.
func cutText(_ name: String, _ text: String, to count: Int, start: Int32? = nil, tokenize: (String) throws -> [Int32],
             piece: (Int32) -> [UInt8]) throws -> (text: String?, tokens: [Int32]) {
    func started(_ tokens: [Int32]) throws -> [Int32] {
        let all = start.map { [$0] + tokens } ?? tokens
        try requireStart(all, start, name)
        return all
    }
    let wanted = count - (start == nil ? 0 : 1)
    let tokens = try tokenize(text)
    guard tokens.count >= wanted else { throw CheckError("\(name): only \(tokens.count) tokens, not \(wanted)") }
    if tokens.count == wanted { return (nil, try started(tokens)) }
    let bytes = tokens.prefix(wanted).flatMap(piece)
    let cut = try require(String(bytes: bytes, encoding: .utf8), "\(name): the cut falls inside a character")
    let again = try tokenize(cut)
    guard again.count == wanted else { throw CheckError("\(name): \(again.count) tokens after the cut") }
    return (cut, try started(again))
}

/// A reference whose vocabulary wants a start token begins with exactly one.
func requireStart(_ tokens: [Int32], _ start: Int32?, _ name: String) throws {
    guard let start else { return }
    guard tokens.first == start, tokens.filter({ $0 == start }).count == 1 else {
        throw CheckError("\(name): the tokens do not begin with exactly one start token (\(start))")
    }
}

/// llama.cpp's rule for whether a vocabulary wants a start token. Dendrite's tokenizer has its own.
func startToken(_ vocabulary: OpaquePointer?) -> Int32? {
    llama_vocab_get_add_bos(vocabulary) ? llama_vocab_bos(vocabulary) : nil
}

/// Cuts each text to its first 500 tokens, so that the file holds exactly what was read, and writes the ids of the texts and
/// of the greedy prompts. With `long` it does that for the long text alone, cut to so many tokens. Reads the vocabulary
/// only.
func referenceTokens(modelPath: String, directory: URL, long: Int? = nil) throws {
    // The texts and their ids of a folder are shared by those beside it, so another model may not rewrite them either.
    let shape = try ModelShape(path: modelPath)
    try requireRightModel(writingIn: directory, modelInfo(path: modelPath, shape: shape), shortName: shape.shortName)
    llama_log_set({ _, _, _ in }, nil)
    llama_backend_init()
    defer { llama_backend_free() }
    var params = llama_model_default_params()
    params.vocab_only = true
    let model = try require(llama_model_load_from_file(modelPath, params), "could not load the vocabulary")
    defer { llama_model_free(model) }
    let vocabulary = try require(llama_model_get_vocab(model), "no vocabulary")

    func tokenize(_ text: String, special: Bool) throws -> [Int32] {
        var tokens = [llama_token](repeating: 0, count: text.utf8.count + 8)
        let count = llama_tokenize(vocabulary, text, Int32(text.utf8.count), &tokens, Int32(tokens.count), false, special)
        guard count > 0 else { throw CheckError("could not tokenize") }
        return Array(tokens[0..<Int(count)])
    }
    let start = startToken(vocabulary)
    var texts: [String: [Int32]] = [:]
    for name in long == nil ? textNames : [longName] {
        let url = directory.appendingPathComponent("\(name).txt")
        let result = try cutText(name, String(contentsOf: url, encoding: .utf8), to: long ?? textTokens, start: start,
                                 tokenize: { try tokenize($0, special: false) }) { token in
            var piece = [CChar](repeating: 0, count: 256)
            let count = llama_token_to_piece(vocabulary, token, &piece, Int32(piece.count), 0, true)
            return piece.prefix(Int(max(0, count))).map { UInt8(bitPattern: $0) }
        }
        try result.text?.write(to: url, atomically: true, encoding: .utf8)
        texts[name] = result.tokens
    }
    var prompts: [String: [Int32]] = [:]
    let asked = long == nil
        ? try read([GreedyPrompt].self, from: fixtureInput("prompts.json", in: directory, for: shape)) : []
    for prompt in asked {
        let chat = ReplyPrompt(kind: prompt.name, system: nil, user: prompt.user).chat(for: shape.architecture.chatFormat)
        let ids = (start.map { [$0] } ?? []) + (try tokenize(chat, special: true))
        try requireStart(ids, start, prompt.name)
        prompts[prompt.name] = ids
    }
    try write(TokensFile(texts: texts, prompts: prompts, start: start), to: directory.appendingPathComponent("tokens.json"))
    print("texts \(texts.mapValues(\.count)), prompts \(prompts.mapValues(\.count))")
}

// MARK: - Reading

private let batchSize = 512

/// Decodes `tokens` from an empty model, `perDecode` at a time, and hands each position's scores to `row`.
private func readThrough(_ model: FullModel, _ tokens: [Int32], perDecode: Int,
                         row: (Int, UnsafeBufferPointer<Float>) throws -> Void) throws {
    model.clear()
    for start in stride(from: 0, to: tokens.count, by: perDecode) {
        let end = min(start + perDecode, tokens.count)
        try watched("a decode", limit: 60) { try model.decode(Array(tokens[start..<end]), at: start, allLogits: true) }
        for position in start..<end {
            try row(position, UnsafeBufferPointer(start: try model.logits(model.target, row: position - start), count: model.vocabSize))
        }
    }
}

/// Read from the header alone, so that a wrong file is refused before it is loaded.
func modelInfo(path: String, shape: ModelShape) throws -> ModelInfo {
    // The path may be a link, whose own size says nothing.
    let file = URL(fileURLWithPath: path).resolvingSymlinksInPath()
    let bytes = try require(file.resourceValues(forKeys: [.fileSizeKey]).fileSize, "no size for the model file")
    return ModelInfo(bytes: bytes, fileType: String(shape.fileType))
}

/// Which model wrote a file: `how.model` in a reading or the greedy texts, `model` in the guesses; nil for any other file.
private func writer(of url: URL) -> ModelInfo? {
    struct Named: Decodable {
        struct How: Decodable { var model: ModelInfo? }
        var how: How?
        var model: ModelInfo?
    }
    guard let named = try? read(Named.self, from: url) else { return nil }
    return named.how?.model ?? named.model
}

/// Refuses to write answers where another model's are: into a folder named for another file, beside its answers, or over
/// `replacing`. Without this, one slip in a command line would put a model's answers in the place of another's.
func requireRightModel(writingIn folder: URL, _ model: ModelInfo, shortName: String, replacing: URL? = nil) throws {
    let folder = folder.standardizedFileURL
    // `reference` itself is the 27B IQ4_XS's. A folder named after none of the files (`reference-long`, scratch) is anyone's.
    let named = folder.lastPathComponent
    let owner = named == "reference" ? "27b-iq4"
        : ModelShape.shortNames.first { named == "reference-\($0)" }
    if let owner, owner != shortName {
        throw CheckError("the folder \(named) holds the answers of \(owner), and this model is \(shortName)")
    }
    let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
    for url in files.filter({ $0.pathExtension == "json" }) + (replacing.map { [$0] } ?? []) {
        if let other = writer(of: url), other != model {
            throw CheckError("\(url.lastPathComponent) holds another model's answers (\(other.bytes) bytes, file type "
                + "\(other.fileType)); this model has \(model.bytes) bytes, file type \(model.fileType)")
        }
    }
}

func how(_ model: FullModel, _ info: ModelInfo, perDecode: Int) -> How {
    How(batch: Int(llama_n_batch(model.target)), microBatch: Int(llama_n_ubatch(model.target)), tokensPerDecode: perDecode,
        contextLength: model.contextTokens, flashAttention: flashAttentionLog, model: info)
}

/// The rows of a reading file, filled position by position.
struct ReadingRows {
    let tokens: [Int32]
    private(set) var top: [[Float]] = []
    private(set) var logProbabilities: [Float] = []

    init(tokens: [Int32]) { self.tokens = tokens }

    /// `scores` are those after `position`, so they say how likely the token at `position + 1` was.
    mutating func add(_ position: Int, _ scores: UnsafeBufferPointer<Float>) throws {
        top.append(flat(try bestTokens(scores, count: 5)))
        if position + 1 < tokens.count { logProbabilities.append(Float(logProbability(scores, of: Int(tokens[position + 1])))) }
    }
}

enum Part: Equatable {
    case greedy
    case text(perDecode: Int)
}

func parseParts(_ parts: [String]) throws -> [Part] {
    guard !parts.isEmpty else { throw CheckError("--parts names nothing") }
    return try parts.map { part in
        if part == "greedy" { return .greedy }
        guard let perDecode = Int(part), perDecode > 0 else {
            throw CheckError("--parts takes greedy or how many tokens go into a decode, 1 or more, not \(part)")
        }
        return .text(perDecode: perDecode)
    }
}

/// The texts named in a comma-separated list, all of them without one.
func parseTexts(_ list: String?) throws -> [String] {
    guard let list else { return textNames }
    let names = list.split(separator: ",").map(String.init)
    guard !names.isEmpty, names.allSatisfy((textNames + [longName]).contains) else {
        throw CheckError("--texts takes names of \(textNames.joined(separator: ", ")), not \(list)")
    }
    return names
}

/// Reads `texts` as each part says (that many tokens at a time), or writes the greedy texts.
func reference(modelPath: String, directory: URL, parts: [String], texts list: String? = nil, context: Int? = nil,
               greedyNames: [String]? = nil) throws {
    // Before the model, which takes long to load.
    let parts = try parseParts(parts)
    let names = try parseTexts(list)
    let shape = try ModelShape(path: modelPath)
    let tokens = try read(TokensFile.self, from: fixtureInput("tokens.json", in: directory, for: shape))
    let prompts = parts.contains(.greedy)
        ? try read([GreedyPrompt].self, from: fixtureInput("prompts.json", in: directory, for: shape)) : []
    let info = try modelInfo(path: modelPath, shape: shape)
    try requireRightModel(writingIn: directory, info, shortName: shape.shortName)
    if let greedyNames, !greedyNames.allSatisfy({ name in prompts.contains { $0.name == name } }) {
        throw CheckError("--names takes names of \(prompts.map(\.name).joined(separator: ", ")), not "
            + greedyNames.joined(separator: ", "))
    }
    let contextTokens = context ?? (names.contains(longName) ? longContextTokens : Int(FullModel.contextLength))
    let model = try FullModel(path: modelPath, microBatch: UInt32(batchSize), hostStates: false,
                              contextTokens: UInt32(contextTokens))
    guard tokens.start == model.startToken else {
        throw CheckError("tokens.json has start token \(tokens.start.map(String.init) ?? "none"), and this vocabulary wants "
            + "\(model.startToken.map(String.init) ?? "none")")
    }
    for (name, ids) in Array(tokens.prompts) + names.compactMap({ name in tokens.texts[name].map { (name, $0) } }) {
        try requireStart(ids, tokens.start, name)
    }
    for part in parts {
        switch part {
        case .greedy:
            // The prompts can be shared among several runs, which keep what the others wrote.
            let url = directory.appendingPathComponent("greedy.json")
            var texts = try greedyNames == nil ? [] : writtenTexts(in: url)
            for prompt in prompts where greedyNames?.contains(prompt.name) != false {
                let ids = try require(tokens.prompts[prompt.name], "no tokens for \(prompt.name)")
                let text = try greedy(model, name: prompt.name, prompt: ids, oneByOne: shape.architecture != .qwen35)
                texts = texts.filter { $0.name != prompt.name } + [text]
                print("greedy \(prompt.name): \(text.written.count) tokens, prompt read "
                    + (text.promptOneByOne == true ? "one token at a time" : "in one decode"))
                fflush(stdout)
            }
            try write(GreedyFile(how: how(model, info, perDecode: 1), texts: texts), to: url)
        case .text(let perDecode):
            for name in names {
                let ids = try require(tokens.texts[name], "no tokens for \(name)")
                var rows = ReadingRows(tokens: ids)
                try readThrough(model, ids, perDecode: perDecode) { try rows.add($0, $1) }
                try write(ReadingFile(how: how(model, info, perDecode: perDecode), top: rows.top, logProbabilities: rows.logProbabilities),
                          to: directory.appendingPathComponent("\(name).\(perDecode).json"))
                print("\(name), \(perDecode) at a time: done")
                fflush(stdout)
            }
        }
    }
}

/// Reads the prompt, writes one token at a time, and reads the result again in batches of 512. The Qwen3.5 files read the
/// prompt in one batch; the others one token at a time, `oneByOne`, so that what is written is their exact reading.
func greedy(_ model: FullModel, name: String, prompt: [Int32], oneByOne: Bool,
            limit: Int = greedyLength) throws -> GreedyText {
    model.clear()
    let step = oneByOne ? 1 : prompt.count
    for start in stride(from: 0, to: prompt.count, by: step) {
        let chunk = Array(prompt[start..<min(start + step, prompt.count)])
        try watched("a decode", limit: 60) { try model.decode(chunk, at: start, allLogits: false) }
    }
    // Which row of the last decode holds the scores after the prompt.
    let afterPrompt = oneByOne ? 0 : prompt.count - 1
    var row = 0
    var written: [Int32] = []
    var top: [[Float]] = []
    var ended = false
    while written.count < limit && !ended {
        let scores = UnsafeBufferPointer(start: try model.logits(model.target, row: row == 0 ? afterPrompt : 0), count: model.vocabSize)
        let best = try bestTokens(scores, count: 2)
        top.append(flat(best))
        let next = Int32(best[0].id)
        written.append(next)
        ended = model.isEnd(next)
        if !ended && written.count < limit {
            try watched("a decode", limit: 60) { try model.decode([next], at: prompt.count + written.count - 1, allLogits: true) }
            row = 1
        }
    }
    var replayed: [[Float]] = []
    try readThrough(model, prompt + written.dropLast(), perDecode: batchSize) { position, scores in
        if position >= prompt.count - 1 { replayed.append(flat(try bestTokens(scores, count: 2))) }
    }
    let text = String(decoding: written.flatMap { model.text($0) }, as: UTF8.self)
    return GreedyText(name: name, promptTokens: prompt, written: written, ended: ended, text: text, top: top, replayedTop: replayed,
                      promptOneByOne: oneByOne)
}

// MARK: - The yardstick

/// How often llama.cpp disagrees with itself between its two ways of reading. No model needed.
func referenceSummary(directory: URL) throws {
    func line(_ name: String, _ c: Comparison) {
        func shown(_ gap: Double?) -> String { gap.map { String(format: "%.2e", $0) } ?? "unknown" }
        // The greedy texts carry no log-probabilities.
        let logs = c.meanLogProbability == 0 ? "" : String(format: ", mean log-probability %.6f / %.6f", c.meanLogProbability, c.otherMeanLogProbability)
        print(String(format: "%@: positions %d, different picks %d, largest score difference %.2e",
                     name, c.positions, c.differences.count, c.largestScoreDifference) + logs)
        let sorted = c.scoreDifferences.sorted()
        if !sorted.isEmpty {
            print(String(format: "  score differences: median %.1e, 99th percentile %.1e, over 1e-3 at %d positions",
                         sorted[sorted.count / 2], sorted[sorted.count * 99 / 100], sorted.filter { $0 > 1e-3 }.count))
        }
        if !c.differences.isEmpty {
            let gaps = c.differences.map { "\($0.position):\(shown($0.gap))/\(shown($0.otherGap))" }.joined(separator: " ")
            print("  position:gap in the first reading/in the second \(gaps)")
            print("  near ties among them: \(c.differences.filter { isNearTie($0.gap) }.count) by the first reading, "
                + "\(c.differences.filter { isNearTie($0.otherGap) }.count) by the second (an unknown gap is none)")
        }
    }
    func nearTies(_ tops: [[Scored]]) -> Int {
        tops.filter { $0.count > 1 && isNearTie(Double($0[0].score - $0[1].score) / abs(Double($0[0].score))) }.count
    }
    var setup: How?
    func sameSetup(_ how: How, _ name: String) throws {
        if let setup, !how.sameSetup(as: setup) { throw CheckError("\(name): made another way than the files before it (see `how`)") }
        setup = how
    }
    func reading(_ name: String, perDecode: Int) throws -> Reading {
        let file = try read(ReadingFile.self, from: directory.appendingPathComponent("\(name).\(perDecode).json"))
        try file.check("\(name).\(perDecode).json", perDecode: perDecode)
        try sameSetup(file.how, "\(name).\(perDecode).json")
        return file.reading
    }
    var all = (top: [[Scored]](), other: [[Scored]](), logs: [Double](), otherLogs: [Double]())
    for name in textNames {
        let batched = try reading(name, perDecode: batchSize)
        let single = try reading(name, perDecode: 1)
        line(name, try compareReadings(batched, single))
        all.top += batched.top
        all.other += single.top
        all.logs += batched.logProbabilities
        all.otherLogs += single.logProbabilities
    }
    line("all texts", try compareReadings(Reading(top: all.top, logProbabilities: all.logs),
                                          Reading(top: all.other, logProbabilities: all.otherLogs)))
    print("near ties between the best two (batched): \(nearTies(all.top)) of \(all.top.count)")
    let greedy = try read(GreedyFile.self, from: directory.appendingPathComponent("greedy.json"))
    try sameSetup(greedy.how, "greedy.json")
    for text in greedy.texts {
        guard text.top.count == text.written.count, text.replayedTop.count == text.written.count else {
            throw CheckError("greedy \(text.name): \(text.written.count) tokens, \(text.top.count) and \(text.replayedTop.count) rows")
        }
        let one = text.top.map(scored), replayed = text.replayedTop.map(scored)
        line("greedy \(text.name)\(text.ended ? " (ended)" : "")",
             try compareReadings(Reading(top: one, logProbabilities: []), Reading(top: replayed, logProbabilities: [])))
        print("  near ties \(nearTies(one)) of \(one.count)")
    }
}
