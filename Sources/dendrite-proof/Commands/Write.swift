import DendriteGGUF
import DendriteMetal
import DendriteQwen
import Foundation

/// Writes text with the whole model and prints it as it comes.
enum Write: ProofCommand {
    static let name = "write"
    static let usage = """
        write --prompt "..." [--chat yes [--think no]] [--limit 300] [--temperature 0.8] [--top-k 40] [--top-p 0.95]
          [--min-p 0.05] [--seed 0] [--guess no|auto|1...7] [--head quick|full]
          weights from $DENDRITE_MODEL; --chat yes asks it as one user turn
        """
    static let valueOptions: Set<String> = [
        "--prompt", "--chat", "--think", "--limit", "--temperature", "--top-k", "--top-p", "--min-p", "--seed",
        "--guess", "--head",
    ]
    static let flags: Set<String> = []

    /// What `--guess` asks for.
    static func guessing(_ text: String) throws -> Guessing {
        if text == "no" { return .off }
        if text == "auto" { return .planned }
        guard let count = (1...7).first(where: { String($0) == text }) else {
            throw ProofFailure("--guess takes no, auto or 1 to 7, not '\(text)'")
        }
        return .fixed(count)
    }

    /// What `--head` asks guesses to be scored with.
    static func head(_ arguments: [String]) throws -> GuessingHead {
        switch try option("head", in: arguments) ?? "quick" {
        case "quick": .quick
        case "full": .full
        case let other: throw ProofFailure("--head takes full or quick, not '\(other)'")
        }
    }

    /// The name that output and records give the head: of the one the model uses (its `guessingHead` after the load),
    /// not of the one asked for, as a table the quick head cannot reduce is scored with the full one. Comparing the two
    /// heads is refused there: it would report the same full scoring under two names.
    static func headName(asked: GuessingHead?, used: GuessingHead?, comparing: Bool = false) throws -> String? {
        if comparing, asked != used {
            throw ProofFailure("this model's output table can't be scored quickly: there are no two heads to compare")
        }
        return used.map { $0 == .quick ? "quick" : "full" }
    }

    static func run(_ arguments: [String]) throws {
        func value<T: LosslessStringConvertible>(_ name: String, _ standard: T) throws -> T {
            guard let text = try option(name, in: arguments) else { return standard }
            guard let value = T(text) else { throw ProofFailure("--\(name) cannot be '\(text)'") }
            return value
        }
        guard let prompt = try option("prompt", in: arguments) else { throw ProofFailure("--prompt is missing") }
        let chat = try value("chat", "no")
        guard chat == "yes" || chat == "no" else { throw ProofFailure("--chat takes yes or no") }
        let think = try value("think", "yes")
        guard think == "yes" || think == "no" else { throw ProofFailure("--think takes yes or no") }
        guard chat == "yes" || think == "yes" else { throw ProofFailure("--think needs --chat yes") }
        let limit = try value("limit", 300)
        guard (1...100_000).contains(limit) else { throw ProofFailure("--limit takes 1 to 100000") }
        let standard = SamplerSettings()
        let settings = SamplerSettings(temperature: try value("temperature", standard.temperature),
                                       topK: try value("top-k", standard.topK),
                                       topP: try value("top-p", standard.topP),
                                       minP: try value("min-p", standard.minP),
                                       seed: try value("seed", standard.seed))
        try settings.validate()
        let guessing = try guessing(value("guess", "no"))
        let head = try head(arguments)
        guard let path = ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("DENDRITE_MODEL does not name the model file")
        }
        let file = try GGUFFile(url: URL(filePath: path))
        let tokenizer = try Tokenizer(file: file)
        let tokens = chat == "yes"
            ? try tokenizer.encodeChat(prompt, think: think == "yes")
            : tokenizer.encode(prompt, parsesSpecial: false)
        guard !tokens.isEmpty else { throw ProofFailure("--prompt is empty") }
        // Only as much context as this one reply can use, and nothing for guesses when none are asked for.
        let model = try QwenModel(gpu: GPU(), file: file, contextTokens: tokens.count + limit,
                                  maxGuesses: guessing == .off ? 0 : 7, guessing: guessing == .off ? nil : head)
        let written = try TextGenerator(model: model, tokenizer: tokenizer, guessing: guessing)
            .write(prompt: tokens, settings: settings, limit: limit) { text in
                print(text, terminator: "")
                fflush(stdout)
                return true
            }
        // The first token comes out of the reading; at the end of a reply one more was picked to end it.
        let picks = max(0, written.writtenTokens - (written.end == .endOfText ? 0 : 1))
        func rate(_ tokens: Int, _ seconds: Double) -> String {
            seconds > 0 ? String(format: "%.1f tokens/s", Double(tokens) / seconds) : "-"
        }
        print("""

            [ended: \(written.end); read \(written.promptTokens) tokens in \
            \(String(format: "%.2f", written.readSeconds)) s (\(rate(written.promptTokens, written.readSeconds))), wrote \
            \(written.writtenTokens) in \(String(format: "%.2f", written.writeSeconds)) s after the first \
            (\(rate(picks, written.writeSeconds))); \(written.rounds) rounds, \(written.guessesMade) guesses made, \
            \(written.guessesKept) kept; speeds from one untimed run, only an indication]
            """)
    }
}
