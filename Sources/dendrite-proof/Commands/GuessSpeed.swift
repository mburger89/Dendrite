import Dendrite
import DendriteGGUF
import DendriteMetal
import DendriteQwen
import DendriteSpeed
import Foundation

/// Our side of the comparison of whole replies with guessing or copying. What is measured, and how, is
/// `DendriteSpeed`'s, and the writing loop is `FollowingWriter`'s; `dendrite-check guess-speed` drives llama.cpp through
/// both.
enum GuessSpeed: ProofCommand {
    static let name = "guess-speed"
    static let usage = """
        guess-speed --texts FILE --arm guess|plain|four|copy --mode greedy|sampled [--turn N] [--prompts 0,1,...]
              [--head quick|full] [--quick] [--model PATH (default: $DENDRITE_MODEL)]
              [--copy off|planned|MATCH,MOST|planned:NEAR:ROWS] [--rest SECONDS (default 5)]
              [--copy-prompts Tests/Fixtures/copy-prompts.json]
          One turn of the whole-reply comparison: follows the replies in FILE, one JSON line for each. Loads the whole
          model; with the guessing layer only for --arm guess and four, which are for Qwen3.5 files. --arm copy takes a
          file's copy-replies.json as FILE. --copy goes with --arm copy (planned unless said) and plain (off unless said).
        """
    static let valueOptions: Set<String> = ["--model", "--texts", "--arm", "--mode", "--turn", "--prompts", "--head",
                                            "--copy", "--copy-prompts", "--rest"]
    static let flags: Set<String> = ["--quick"]

    /// What `--copy` asks for in an arm: the arms that guess do not copy.
    static func copying(_ text: String?, arm: GuessArm, mode: ReplyMode) throws -> Copying {
        if arm == .copy, mode != .greedy { throw ProofFailure("--arm copy follows greedy replies only") }
        guard let text else { return arm == .copy ? .planned : .off }
        guard !arm.usesGuessingLayer else { throw ProofFailure("--copy goes with --arm copy or plain") }
        return try parseCopying(text)
    }

    /// `copying`, or `planned:NEAR:ROWS` where `planned` may be said.
    static func setting(_ text: String?, arm: GuessArm, mode: ReplyMode) throws -> CopySetting {
        guard let text, text.hasPrefix("planned:") else {
            return CopySetting(try copying(text, arm: arm, mode: mode))
        }
        _ = try copying("planned", arm: arm, mode: mode)
        return try CopySetting(text)
    }

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        guard let arm = GuessArm(rawValue: try option("arm", in: arguments) ?? "") else {
            throw ProofFailure("--arm takes guess, plain, four or copy")
        }
        guard let mode = ReplyMode(rawValue: try option("mode", in: arguments) ?? "") else {
            throw ProofFailure("--mode takes greedy or sampled")
        }
        guard let turn = Int(try option("turn", in: arguments) ?? "1") else { throw ProofFailure("--turn takes a number") }
        guard let textsPath = try option("texts", in: arguments) else { throw ProofFailure("--texts is needed") }
        let head = try Write.head(arguments)
        let copying = try setting(option("copy", in: arguments), arm: arm, mode: mode)
        if arm != .copy, try option("copy-prompts", in: arguments) != nil {
            throw ProofFailure("--copy-prompts goes with --arm copy")
        }
        let rest = try option("rest", in: arguments).map {
            guard let seconds = Double($0), seconds >= 0 else { throw ProofFailure("--rest takes seconds") }
            return seconds
        }
        let plan = GuessPlan(quick: arguments.contains("--quick"), rest: rest)
        let all: [ReplyPrompt], texts: GivenTexts
        var replies: CopyingReplies?
        if arm == .copy {
            let copyPrompts = try option("copy-prompts", in: arguments) ?? "Tests/Fixtures/copy-prompts.json"
            let copies = try CopyingReplies.read(replies: textsPath, prompts: copyPrompts)
            (all, texts, replies) = (copies.prompts, copies.texts, copies)
        } else {
            (all, texts) = (ReplyPrompt.all, try GivenTexts.read(textsPath, mode: mode))
        }
        let prompts = try option("prompts", in: arguments)?.split(separator: ",").map { text in
            guard let index = Int(text), all.indices.contains(index) else {
                throw ProofFailure("--prompts takes 0 to \(all.count - 1), not '\(text)'")
            }
            return index
        } ?? plan.prompts(arm)
        if let missing = prompts.first(where: { !all.indices.contains($0) }) {
            throw ProofFailure("there is no prompt \(missing): the prompts are 0 to \(all.count - 1)")
        }

        var loaded: (any LanguageModel, Tokenizer, ChatFormat)?
        let load = try milliseconds {
            let gpu = try GPU()
            let file = try GGUFFile(url: URL(filePath: path))
            try replies?.requireModel(bytes: file.mappingLength)
            let tokenizer = try Tokenizer(file: file)
            // Before the load: a file whose format is not known has no prompts to read.
            let format = try chatFormat(architecture: architecture(of: file), tokenizer: tokenizer)
            let guesses = arm.usesGuessingLayer ? plan.maxGuesses : copying.name != nil ? plan.copyGuesses : 0
            let model = try openModel(gpu: gpu, file: file, contextTokens: plan.contextTokens, maxRows: plan.stepTokens,
                                      maxGuesses: guesses, guessing: arm.usesGuessingLayer ? head : nil)
            _ = try model.step([0], scores: .last)
            loaded = (model, tokenizer, format)
        }
        guard let (model, tokenizer, format) = loaded else { throw ProofFailure("nothing was loaded") }
        let headName = try Write.headName(asked: head, used: (model as? QwenModel)?.guessingHead)
        // Every prompt is checked before the first is timed.
        let asked = try Dictionary(uniqueKeysWithValues: prompts.map { index in
            (index, try texts.reply(index, promptTokens: chatTokens(all[index], format, tokenizer)))
        })
        func writer() -> FollowingWriter {
            // Ours asks for at most 7 guesses in every arm that guesses: `four` caps llama.cpp only.
            FollowingWriter(guessing: arm.usesGuessingLayer, copies: copying.source())
        }

        func write(_ writer: FollowingWriter, _ index: Int, limit: Int) throws -> MeasuredReply {
            guard let given = asked[index] else { throw ProofFailure("prompt \(index) was not prepared") }
            let sampling = plan.sampling(mode, thinking: all[index].thinking)
            let settings = SamplerSettings(temperature: sampling.temperature, topK: sampling.topK, topP: sampling.topP,
                                           minP: 0, seed: UInt64(plan.timedSeed))
            let reply = try writer.write(model, prompt: given.promptTokens, settings: settings, limit: limit,
                                         given: given.tokens, bytes: tokenizer.bytes(of:),
                                         endOfText: tokenizer.endOfText)
            let expected = Array(given.tokens.prefix(limit))
            guard reply.tokens == expected else {
                throw ProofFailure("prompt \(index): wrote \(reply.tokens.count) tokens, not the given \(expected.count)")
            }
            return MeasuredReply(
                tokens: expected.count - 1, seconds: reply.statistics.writeSeconds,
                readSeconds: reply.statistics.readSeconds, promptTokens: given.promptTokens.count,
                differing: reply.differing,
                rounds: reply.rounds.map {
                    .init(guesses: $0.guesses, kept: $0.kept, draftMs: $0.draftMs, checkMs: $0.checkMs, ms: $0.ms)
                })
        }

        let run = GuessSpeedRun(engine: "ours", arm: arm, mode: mode, turn: turn, plan: plan, head: headName,
                                copying: copying.name, asked: all) {
            print($0.jsonLine)
            fflush(stdout)  // So that a run that is stopped keeps what it has measured.
        }
        let kept = writer()
        try run.run(prompts: prompts, loadSeconds: load / 1000, warmUp: {
            _ = try write(writer(), prompts[0], limit: plan.warmUpTokens)
        }, reply: { try write(kept, $0, limit: plan.limit(arm)) })
    }
}

/// The ratios from the raw file of `scripts/guess-compare.sh`.
enum GuessReport: ProofCommand {
    static let name = "guess-summary"
    static let usage = "guess-summary --file RAW"
    static let valueOptions: Set<String> = ["--file"]
    static let flags: Set<String> = []
    static let measuresSpeed = false

    static func run(_ arguments: [String]) throws {
        guard let path = try option("file", in: arguments) else { throw ProofFailure("--file is needed") }
        for line in GuessSummary.lines(try String(contentsOf: URL(filePath: path), encoding: .utf8)) { print(line) }
    }
}
