import CryptoKit
import Foundation
import llama

/// The long text one token at a time takes longer than the GPU may be held, so it is read in pieces: each leaves behind
/// llama.cpp's cache and the results so far, and the next goes on from them. Only a reading of the whole text is written
/// as `long.1.json`.

/// What is kept beside the cache's state between two pieces.
struct PieceState: Codable {
    /// The tokens read so far; the next piece begins with the one at this position.
    var position: Int
    var pieces: Int
    var tokens: String
    var how: How
    var stateBytes: Int
    var top: [[Float]]
    var logProbabilities: [Float]
    /// Of each position, a digest of all its scores, so that two readings can be held against each other bit for bit.
    var hashes: [String]
}

func tokenHash(_ tokens: [Int32]) -> String {
    tokens.withUnsafeBytes { digest($0) }
}

private func digest(_ bytes: UnsafeRawBufferPointer) -> String {
    SHA256.hash(data: Data(bytes)).map { String(format: "%02x", $0) }.joined()
}

/// Refuses a state that another reading left, naming what differs.
func requireFittingState(_ saved: PieceState, tokens: [Int32], how: How) throws {
    let rows = [saved.top.count, saved.logProbabilities.count, saved.hashes.count]
    let checks: [(String, Bool)] = [
        ("tokens", saved.tokens == tokenHash(tokens)),
        ("position", saved.position > 0 && saved.position < tokens.count && rows.allSatisfy { $0 == saved.position }),
        ("model", saved.how.model == how.model),
        ("context length", saved.how.contextLength == how.contextLength),
        ("batch sizes", saved.how.batch == how.batch && saved.how.microBatch == how.microBatch),
        ("flash attention", saved.how.flashAttention == how.flashAttention),
        ("llama.cpp, cache type or rollback", saved.how.sameBuild(as: how)),
    ]
    let differing = checks.filter { !$0.1 }.map(\.0)
    guard differing.isEmpty else {
        throw CheckError("the saved state does not fit this reading: \(differing.joined(separator: ", ")) differ")
    }
}

/// What can be told of a saved state before anything is loaded: that it is of this text and of this model file. The rest
/// of `requireFittingState` needs a decode.
func requireStateOfThisText(_ saved: PieceState, tokens: [Int32], model: ModelInfo?) throws {
    let checks = [("tokens", saved.tokens == tokenHash(tokens)), ("model", saved.how.model == model)]
    let differing = checks.filter { !$0.1 }.map(\.0)
    guard differing.isEmpty else {
        throw CheckError("the saved state does not fit this reading: \(differing.joined(separator: ", ")) differ")
    }
}

extension How {
    func sameBuild(as other: How) -> Bool {
        llamaCpp == other.llamaCpp && cacheType == other.cacheType && rollbackSnapshots == other.rollbackSnapshots
    }
}

/// The state holds cells as the cache does: f16 keys and values, with a little about each cell beside them.
func requireHalfPrecisionState(bytes: Int, positions: Int, layers: Int, heads: Int, width: Int) throws {
    let values = positions * layers * 2 * heads * width * 2
    guard bytes >= values, bytes <= values + positions * 64 + (1 << 16) else {
        throw CheckError("a state of \(positions) positions has \(bytes) bytes, not about the \(values) of f16 keys and values")
    }
}

/// Reads `directory`'s long text one token at a time from where `state` left off (from the start without a state), until
/// position `to`, the text's end or `seconds` have passed, and leaves the new state in `state`. A reading that reaches the
/// end writes `directory`/long.1.json and long.hashes.json in `state`.
func readLongPiece(modelPath: String, directory: URL, state folder: URL, to limit: Int?, seconds: Double) throws {
    guard seconds >= 1 else { throw CheckError("--seconds takes 1 or more: a piece that reads nothing checks nothing") }
    let shape = try ModelShape(path: modelPath)
    guard shape.architecture != .qwen35 else { throw CheckError("long-piece is for the files with one kind of layer") }
    let file = try read(TokensFile.self, from: fixtureInput("tokens.json", in: directory, for: shape))
    let tokens = try require(file.texts[longName], "tokens.json has no text \(longName)")
    let info = try modelInfo(path: modelPath, shape: shape)
    try requireRightModel(writingIn: directory, info, shortName: shape.shortName)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let note = folder.appendingPathComponent("state.json"), cache = folder.appendingPathComponent("state.bin")
    let saved = FileManager.default.fileExists(atPath: note.path) ? try read(PieceState.self, from: note) : nil
    if let saved { try requireStateOfThisText(saved, tokens: tokens, model: info) }
    let model = try FullModel(path: modelPath, microBatch: 512, hostStates: false, contextTokens: UInt32(longContextTokens))
    try requireStart(tokens, model.startToken, longName)
    model.clear()
    if let saved {
        let data = try Data(contentsOf: cache, options: .alwaysMapped)
        guard data.count == saved.stateBytes else { throw CheckError("state.bin is not the one state.json was written for") }
        let read = data.withUnsafeBytes { bytes in
            llama_state_seq_set_data(model.target, bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count, 0)
        }
        guard read == data.count, Int(llama_memory_seq_pos_max(llama_get_memory(model.target), 0)) == saved.position - 1 else {
            throw CheckError("llama.cpp did not take the state back")
        }
    }
    let start = saved?.position ?? 0, end = min(limit ?? tokens.count, tokens.count)
    guard start < end else { throw CheckError("the state is at position \(start) already") }
    var rows = ReadingRows(tokens: tokens)
    var hashes = saved?.hashes ?? []
    var position = start
    let began = Date()
    while position < end && Date().timeIntervalSince(began) < seconds {
        try watched("a decode", limit: 60) { try model.decode([tokens[position]], at: position, allLogits: true) }
        let scores = UnsafeBufferPointer(start: try model.logits(model.target, row: 0), count: model.vocabSize)
        // What llama.cpp says about flash attention is whole only once a graph has run.
        if position == start, let saved { try requireFittingState(saved, tokens: tokens, how: how(model, info, perDecode: 1)) }
        try rows.add(position, scores)
        hashes.append(digest(UnsafeRawBufferPointer(scores)))
        position += 1
        if position % 250 == 0 { print("\(position) of \(tokens.count)"); fflush(stdout) }
    }
    let pieces = (saved?.pieces ?? 0) + 1
    let top = (saved?.top ?? []) + rows.top
    let logs = (saved?.logProbabilities ?? []) + rows.logProbabilities
    var made = how(model, info, perDecode: 1)
    if position == tokens.count {
        made.pieces = pieces
        // The last position has no log-probability of a next token, as in every reading.
        try write(ReadingFile(how: made, top: top, logProbabilities: logs),
                  to: directory.appendingPathComponent("\(longName).1.json"))
        try write(hashes, to: folder.appendingPathComponent("long.hashes.json"))
        try? FileManager.default.removeItem(at: cache)
        try? FileManager.default.removeItem(at: note)
        print("\(longName), 1 at a time: done in \(pieces) pieces")
        return
    }
    let size = llama_state_seq_get_size(model.target, 0)
    try requireHalfPrecisionState(bytes: size, positions: position, layers: shape.layers, heads: shape.kvHeads,
                                  width: shape.headWidth)
    var data = Data(count: size)
    let written = data.withUnsafeMutableBytes { bytes in
        llama_state_seq_get_data(model.target, bytes.bindMemory(to: UInt8.self).baseAddress, size, 0)
    }
    guard written == size else { throw CheckError("llama.cpp wrote \(written) of the state's \(size) bytes") }
    // The note goes first and comes last: without it the state counts for nothing, so a stop in between leaves no half.
    try? FileManager.default.removeItem(at: note)
    try data.write(to: cache, options: .atomic)
    try write(PieceState(position: position, pieces: pieces, tokens: tokenHash(tokens), how: made, stateBytes: size,
                         top: top, logProbabilities: logs, hashes: hashes), to: note)
    print("position \(position) of \(tokens.count) after \(pieces) pieces, \(size) bytes of state")
}
