import DendriteGGUF
import DendriteLlama
import DendriteModel
import DendriteSpeed
import Foundation

/// How the commands take a file, so that none runs one wrongly in silence: it is run right, or refused by name.

/// The architecture a file names.
func architecture(of file: GGUFFile) throws -> String {
    guard case .string(let name)? = file.metadata["general.architecture"] else {
        throw ProofFailure("the model has no general.architecture")
    }
    return name
}

/// For the commands that were made for the Qwen3.5 and 3.8 files alone: any other is refused before it is loaded, and
/// before anything is taken from a reference folder that was made for those.
func requireQwen35(_ file: GGUFFile, for command: String) throws {
    let name = try architecture(of: file)
    guard name == "qwen35" else {
        throw ProofFailure("\(command) is for Qwen3.5 and 3.8 files only, not for this \(name) file")
    }
}

/// For `compare --without-query-scale`: on a file without the scale the option would change nothing.
func requireQueryScale(_ file: GGUFFile) throws {
    let name = try architecture(of: file)
    guard LlamaConfiguration.Architecture(rawValue: name) != nil,
          try LlamaConfiguration(file: file).queryScale != nil else {
        throw ProofFailure("--without-query-scale: this \(name) file has no query scale to leave out")
    }
}

/// The markers each format is written with.
private func markers(of format: ChatFormat) -> [String] {
    let qwen = ["<|im_start|>", "<|im_end|>"]
    return switch format {
    case .qwen35, .qwen3: qwen + ["<think>", "</think>"]
    case .qwen25: qwen
    case .llama31: ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
    case .mistral: ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]"]
    }
}

/// The chat format that fits a file. One architecture holds models of several formats, so the vocabulary has to have
/// the format's markers: written to another model they would be ordinary text.
func chatFormat(architecture: String, tokenizer: Tokenizer) throws -> ChatFormat {
    let format: ChatFormat = switch architecture {
    case "qwen35": .qwen35
    case "qwen3": .qwen3
    case "qwen2": .qwen25
    case "llama": .llama31
    case "mistral3": .mistral
    default: throw ProofFailure("no chat format is known for a \(architecture) file")
    }
    for marker in markers(of: format) where tokenizer.encode(marker, parsesSpecial: true).count != 1 {
        throw ProofFailure("this \(architecture) file's vocabulary has no token \(marker), which its chat format is written with")
    }
    return format
}

/// A made-up request as a file reads it: its markers as tokens, and the start token once where the vocabulary wants one.
func chatTokens(_ prompt: ReplyPrompt, _ format: ChatFormat, _ tokenizer: Tokenizer) throws -> [Int32] {
    let tokens = tokenizer.encode(prompt.chat(for: format), parsesSpecial: true, addsStart: true)
    try requireStart(tokens, tokenizer.startToken, of: prompt.kind)
    return tokens
}

/// One turn of what somebody typed, as `chatTokens` writes it, but for one thing: a marker they typed stays ordinary
/// text. The turn is cut at the format's own markers only, so their text is split together with the template's text
/// beside it, as in the whole turn. Not for Qwen3.5, which has `encodeChat`.
func typedTokens(_ message: String, _ format: ChatFormat, _ tokenizer: Tokenizer) throws -> [Int32] {
    // The template's text before and after the message: the format's turn around a stand-in, which no trimming takes.
    let standIn = "\u{0}message\u{0}"
    let around = ReplyPrompt(kind: "", system: nil, user: standIn).chat(for: format).components(separatedBy: standIn)
    guard around.count == 2 else { throw ProofFailure("this chat format has no one place for the message") }
    // Llama's template trims what it is given.
    let typed = format == .llama31 ? message.trimmingCharacters(in: .whitespacesAndNewlines) : message

    var tokens = tokenizer.startToken.map { [$0] } ?? []
    var text = ""
    func addText() {
        tokens += tokenizer.encode(text, parsesSpecial: false)
        text = ""
    }
    /// Takes a piece of the template: its markers as their tokens, the rest into the text that is still open.
    func addTemplate(_ piece: String) {
        var rest = piece[...]
        while let next = markers(of: format).compactMap({ rest.range(of: $0) }).min(by: { $0.lowerBound < $1.lowerBound }) {
            text += rest[..<next.lowerBound]
            addText()
            tokens += tokenizer.encode(String(rest[next]), parsesSpecial: true)
            rest = rest[next.upperBound...]
        }
        text += rest
    }
    addTemplate(around[0])
    text += typed
    addTemplate(around[1])
    addText()
    try requireStart(tokens, tokenizer.startToken, of: "--prompt")
    return tokens
}

/// What `--copy` asks for: `off`, `planned`, or a match and the most guesses of a round, as `6,15`.
func parseCopying(_ text: String) throws -> Copying {
    if text == "off" { return .off }
    if text == "planned" { return .planned }
    let numbers = text.split(separator: ",", omittingEmptySubsequences: false).map { Int($0) }
    let most = GuessPlan().copyGuesses
    guard numbers.count == 2, let match = numbers[0], let guesses = numbers[1], match >= 1,
          (0...most).contains(guesses) else {
        throw ProofFailure("--copy takes off, planned or MATCH,MOST (a match of 1 or more, 0 to \(most) guesses), "
            + "not '\(text)'")
    }
    return .fixed(match: match, most: guesses)
}

/// One way of copying as a command takes it: what `parseCopying` takes, or `planned:NEAR:ROWS`, planned copying with a
/// part of it left out or cut short (see `CopyTrial`). The name is how records call it; nil for none.
struct CopySetting {
    let name: String?
    private let make: () -> (any CopySource)?

    init(_ copying: Copying) {
        name = switch copying {
        case .off: nil
        case .planned: "planned"
        case .fixed(let match, let most): "\(match),\(most)"
        }
        make = { copying.source() }
    }

    init(_ text: String) throws {
        guard text.hasPrefix("planned:") else {
            self.init(try parseCopying(text))
            return
        }
        guard let parts = PlannedSetting(text) else {
            throw ProofFailure("a setting is off, planned, MATCH,MOST or planned:NEAR:ROWS (NEAR 0 or 16, ROWS 16 or 64), "
                + "not '\(text)'")
        }
        let trial = try CopyTrial(near: parts.near, rows: parts.rows)
        self.init(name: text) { trial.source() }
    }

    private init(name: String, make: @escaping () -> (any CopySource)?) {
        (self.name, self.make) = (name, make)
    }

    /// A new source every time: what one has learnt is not the next one's.
    func source() -> (any CopySource)? { make() }
}
