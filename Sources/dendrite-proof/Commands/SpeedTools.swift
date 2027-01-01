import DendriteGGUF
import DendriteModel
import DendriteSpeed
import Foundation

/// The rounds of copying on followed replies, without a model, for every setting: which of them can be told apart by
/// timing at all. No GPU and no weights.
enum CopyRounds: ProofCommand {
    static let name = "copy-rounds"
    static let usage = """
        copy-rounds --replies copy-replies.json,... --settings planned,planned:0:64,... [--prompts 8,9,10,11]
              [--copy-prompts Tests/Fixtures/copy-prompts.json]
          For each setting and file the rounds by their size and the share of copied tokens, and at the end one setting
          of each group whose rounds are the same on every reply. A setting is what guess-speed --copy takes.
        """
    static let valueOptions: Set<String> = ["--replies", "--settings", "--prompts", "--copy-prompts"]
    static let flags: Set<String> = []
    static let measuresSpeed = false

    static func run(_ arguments: [String]) throws {
        guard let replies = try option("replies", in: arguments), let settings = try option("settings", in: arguments) else {
            throw ProofFailure("--replies and --settings are needed")
        }
        let asked = try option("copy-prompts", in: arguments) ?? "Tests/Fixtures/copy-prompts.json"
        let numbers = try (option("prompts", in: arguments) ?? "8,9,10,11").split(separator: ",").map {
            guard let number = Int($0) else { throw ProofFailure("--prompts takes numbers") }
            return number
        }
        let files = try replies.split(separator: ",").map {
            (path: String($0), texts: try CopyingReplies.read(replies: String($0), prompts: asked).texts)
        }
        let lines = try CopyRoundsReport.lines(settings: settings.split(separator: ",").map(String.init), files: files,
                                               prompts: numbers) { setting, reply in
            try dryRounds(prompt: reply.promptTokens, given: reply.tokens, copies: CopySetting(setting).source())
                .map { [$0.guesses, $0.kept] }
        }
        for line in lines { print(line) }
    }
}

/// What opening a file's vocabulary costs, and the table of whole words in it. Reads the header only.
enum LoadTime: ProofCommand {
    static let name = "load-time"
    static let usage = """
        load-time --model PATH [--no-whole-words]
          Milliseconds to open the file, to make the tokenizer and to split a long made-up text, and the memory counted to
          the process. One run a process, so that each starts with nothing. --no-whole-words leaves out the table of the
          words that are tokens themselves, which llama-bpe and tekken have.
        """
    static let valueOptions: Set<String> = ["--model"]
    static let flags: Set<String> = ["--no-whole-words"]

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) else { throw ProofFailure("--model is needed") }
        let text = String(repeating: "The quick brown fox jumps over the lazy dog; 1234567 naïve Überraschungen.\n",
                          count: 2000)
        var file: GGUFFile?
        let opened = try milliseconds { file = try GGUFFile(url: URL(filePath: path)) }
        guard let file else { throw ProofFailure("nothing was opened") }
        let before = memoryHeld().footprint
        var tokenizer: Tokenizer?
        let made = try milliseconds {
            tokenizer = try Tokenizer(file: file, takesWholeWords: !arguments.contains("--no-whole-words"))
        }
        guard let tokenizer else { throw ProofFailure("no tokenizer") }
        let held = memoryHeld().footprint - before
        var count = 0
        let split = milliseconds { count = tokenizer.encode(text, parsesSpecial: false).count }
        print(String(format: "{\"splitting\":\"%@\",\"wholeWords\":%@,\"fileMs\":%.1f,\"tokenizerMs\":%.1f,"
                     + "\"tokenizerBytes\":%d,\"splitMs\":%.1f,\"splitTokens\":%d}", tokenizer.splitting.rawValue,
                     arguments.contains("--no-whole-words") ? "false" : "true", opened, made, held, split, count))
    }
}

/// The bytes of weights one token's step reads, from the file's table of tensors.
enum WeightBytes: ProofCommand {
    static let name = "weight-bytes"
    static let usage = "weight-bytes --model PATH"
    static let valueOptions: Set<String> = ["--model"]
    static let flags: Set<String> = []
    static let measuresSpeed = false

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) else { throw ProofFailure("--model is needed") }
        let file = try GGUFFile(url: URL(filePath: path))
        let name = try architecture(of: file)
        guard let layers = ownLayers(file.metadata, architecture: name) else {
            throw ProofFailure("the file has no \(name).block_count")
        }
        print(perToken(file.tensors.values.map { ($0.name, $0.byteCount) }, layers: layers))
    }

    /// The layers a step runs: the file's blocks without those of a guessing layer.
    static func ownLayers(_ metadata: [String: GGUFValue], architecture: String) -> Int? {
        guard case .int(let blocks) = metadata[architecture + ".block_count"] else { return nil }
        guard case .int(let guessing) = metadata[architecture + ".nextn_predict_layers"] else { return Int(blocks) }
        return Int(blocks) - Int(guessing)
    }

    /// Every tensor of the model's own layers and its output. Of the word table only one row is read, the position
    /// table is used at loading, and layers past `layers` are a guessing layer's.
    static func perToken(_ tensors: [(String, Int)], layers: Int) -> Int {
        let tied = !tensors.contains { $0.0 == "output.weight" }
        return tensors.reduce(0) { sum, tensor in
            let words = tensor.0.split(separator: ".")
            if tensor.0 == "rope_freqs.weight" || (tensor.0 == "token_embd.weight" && !tied) { return sum }
            if words.first == "blk", words.count > 1, let layer = Int(words[1]), layer >= layers { return sum }
            return sum + tensor.1
        }
    }
}

/// The choice from the raw files of the tuning prompts.
enum SettingsReport: ProofCommand {
    static let name = "settings-summary"
    static let usage = "settings-summary --files RAW,RAW,..."
    static let valueOptions: Set<String> = ["--files"]
    static let flags: Set<String> = []
    static let measuresSpeed = false

    static func run(_ arguments: [String]) throws {
        guard let files = try option("files", in: arguments) else { throw ProofFailure("--files is needed") }
        for line in SettingsSummary.lines(try texts(files)) { print(line) }
    }
}

/// Copying on against off, from the raw files of the ordinary replies.
enum OnOffReport: ProofCommand {
    static let name = "on-off-summary"
    static let usage = "on-off-summary --off RAW[,RAW...] --on RAW[,RAW...]   (the raw files of one model)"
    static let valueOptions: Set<String> = ["--off", "--on"]
    static let flags: Set<String> = []
    static let measuresSpeed = false

    static func run(_ arguments: [String]) throws {
        guard let off = try option("off", in: arguments), let on = try option("on", in: arguments) else {
            throw ProofFailure("--off and --on are needed")
        }
        let sides = try [off, on].map { try texts($0).joined(separator: "\n") }
        for line in OnOffSummary.lines(off: sides[0], on: sides[1]) { print(line) }
    }
}

private func texts(_ files: String) throws -> [String] {
    try files.split(separator: ",").map { try String(contentsOf: URL(filePath: String($0)), encoding: .utf8) }
}
