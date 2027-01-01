import Dendrite
import Foundation

/// A chat that was put away. The bytes fit only the model file they came from.
struct SavedChat: Codable {
    var model, format: String
    var tokens: [Int32]
    var rows, fixed: Data
}

/// A token can end inside a character, so its bytes wait here until the character is whole.
struct Joiner {
    var bytes: [UInt8] = []

    mutating func take() -> String {
        var end = bytes.count
        if let start = bytes.lastIndex(where: { $0 & 0xC0 != 0x80 }) {
            let first = bytes[start]
            let length = first >= 0xF0 ? 4 : first >= 0xE0 ? 3 : first >= 0xC0 ? 2 : 1
            if bytes.count - start < length { end = start }
        }
        defer { bytes.removeFirst(end) }
        return String(decoding: bytes[..<end], as: UTF8.self)
    }
}

/// Adds the person's message and writes the reply. Only what the session does not hold yet is passed.
func reply(to message: String, in session: any DendriteSession) throws {
    let words = session.vocabulary
    // These markers are Qwen's. Each model has its own chat format, which is yours to render.
    var new: [Int32] = []
    if session.tokens.isEmpty {
        if words.wantsStart, let start = words.bosToken { new.append(start) }
    } else {
        // The token that ended the last reply is not in the sequence.
        new += words.encode("<|im_end|>\n", readsControl: true)
    }
    new += words.encode("<|im_start|>user\n", readsControl: true)
    // What a person typed must not turn into control tokens.
    new += words.encode(message, readsControl: false)
    new += words.encode("<|im_end|>\n<|im_start|>assistant\n", readsControl: true)

    let settings = WriteSettings(temperature: 0.7, topK: 40, topP: 0.95, minP: 0.05,
                                 seed: .random(in: 0 ... .max), limit: 500)
    var joiner = Joiner()
    let result = try session.write(after: new, settings, filter: nil, onStep: { _ in true }, onToken: { token in
        words.appendBytes(of: token, to: &joiner.bytes)
        print(joiner.take(), terminator: "")
        return true  // false stops the reply
    })
    // Bytes of a character that the reply never finished show as a replacement character.
    print(String(decoding: joiner.bytes, as: UTF8.self))
    if result.end == .contextFull { print("The chat is full.") }
}

func save(_ session: any DendriteSession, of model: URL, to file: URL) throws {
    // The last token of a reply has not been read yet. Reading nothing new reads it.
    _ = try session.read([]) { _ in true }
    let count = session.readCount
    guard let fixedCount = session.fixedBytes(at: count) else { return }
    var rows = Data(count: count * session.rowBytes), fixed = Data(count: fixedCount)
    try rows.withUnsafeMutableBytes { try session.copyRows(0..<count, to: $0) }
    try fixed.withUnsafeMutableBytes { try session.copyFixed(at: count, to: $0) }
    let chat = SavedChat(model: model.lastPathComponent, format: session.stateFormat, tokens: session.tokens,
                         rows: rows, fixed: fixed)
    try PropertyListEncoder().encode(chat).write(to: file)
}

/// False where the saved chat is of another model, or of a version of Dendrite that laid it out differently.
func restore(_ session: any DendriteSession, of model: URL, from file: URL) throws -> Bool {
    let chat = try PropertyListDecoder().decode(SavedChat.self, from: Data(contentsOf: file))
    guard chat.model == model.lastPathComponent, chat.format == session.stateFormat else { return false }
    try chat.rows.withUnsafeBytes { rows in
        try chat.fixed.withUnsafeBytes { fixed in
            try session.restore(chat.tokens, rows: [rows], fixed: fixed)
        }
    }
    return true
}

func chat(model: URL, contextTokens: Int, saved: URL) throws {
    let engine = MetalEngine()
    let options = DendriteOptions(contextTokens: contextTokens)

    // From the file's header alone: whether it runs here, and what it takes.
    switch engine.check(model, options) {
    case .refused(let problem): throw problem
    case .runs(let memoryBytes, _): print("Needs about \(memoryBytes / 1_000_000) MB.")
    }

    let progress = { (part: Double) -> Bool in
        print("Loading, \(Int(part * 100)) %")
        return true  // false gives up
    }
    let first = try engine.open(model, options, onProgress: progress)
    defer { first.close() }
    try reply(to: "Why is the sky blue?", in: first)
    // The first message and its reply are not read again.
    try reply(to: "And why is it red in the evening?", in: first)
    try save(first, of: model, to: saved)
    first.close()

    let second = try engine.open(model, options, onProgress: progress)
    defer { second.close() }
    guard try restore(second, of: model, from: saved) else { return }
    try reply(to: "Say that in one sentence.", in: second)
}

func run(model: URL, saved: URL) {
    do {
        try chat(model: model, contextTokens: 8192, saved: saved)
    } catch let problem as DendriteProblem {
        // `reason` is a sentence for the person using the app.
        switch problem.kind {
        case .mac, .file, .memory, .context: print(problem.reason)
        case .gpu: print(problem.reason, "Close the session and open a new one.")
        case .stopped: break
        case .misuse: assertionFailure(problem.reason)  // a bug in the app
        }
    } catch {
        print("The saved chat could not be written or read.")
    }
}
