import DendriteGGUF
import DendriteMetal
import DendriteQwen
import DendriteSpeed
import Foundation

/// Our side of the comparison of whole replies with guessing. What is measured, and how, is `DendriteSpeed`'s, and the
/// writing loop is `FollowingWriter`'s; `dendrite-check guess-speed` drives llama.cpp through both.
enum GuessSpeed: ProofCommand {
    static let name = "guess-speed"
    static let usage = """
        guess-speed --texts FILE --arm guess|plain|four --mode greedy|sampled [--turn N] [--prompts 0,1,...]
              [--head quick|full] [--quick] [--model PATH (default: $DENDRITE_MODEL)]
          One turn of the whole-reply comparison: follows the replies in FILE, one JSON line for each. Loads the whole
          model; with --arm plain without the guessing layer.
        """
    static let valueOptions: Set<String> = ["--model", "--texts", "--arm", "--mode", "--turn", "--prompts", "--head"]
    static let flags: Set<String> = ["--quick"]

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        guard let arm = GuessArm(rawValue: try option("arm", in: arguments) ?? "") else {
            throw ProofFailure("--arm takes guess, plain or four")
        }
        guard let mode = ReplyMode(rawValue: try option("mode", in: arguments) ?? "") else {
            throw ProofFailure("--mode takes greedy or sampled")
        }
        guard let turn = Int(try option("turn", in: arguments) ?? "1") else { throw ProofFailure("--turn takes a number") }
        guard let textsPath = try option("texts", in: arguments) else { throw ProofFailure("--texts is needed") }
        let head = try Write.head(arguments)
        let headName = try option("head", in: arguments) ?? "quick"
        let plan = GuessPlan(quick: arguments.contains("--quick"))
        let prompts = try option("prompts", in: arguments)?.split(separator: ",").map { text in
            guard let index = Int(text), ReplyPrompt.all.indices.contains(index) else {
                throw ProofFailure("--prompts takes 0 to \(ReplyPrompt.all.count - 1), not '\(text)'")
            }
            return index
        } ?? plan.prompts(arm)
        let texts = try GivenTexts.read(textsPath, mode: mode)

        var loaded: (QwenModel, Tokenizer)?
        let load = try milliseconds {
            let gpu = try GPU()
            let file = try GGUFFile(url: URL(filePath: path))
            let tokenizer = try Tokenizer(file: file)
            let guesses = arm == .plain ? 0 : plan.maxGuesses
            let model = try QwenModel(gpu: gpu, file: file, contextTokens: plan.contextTokens, maxRows: plan.stepTokens,
                                      maxGuesses: guesses, guessing: arm == .plain ? nil : head)
            _ = try model.step([0], scores: .last)
            loaded = (model, tokenizer)
        }
        guard let (model, tokenizer) = loaded else { throw ProofFailure("nothing was loaded") }
        // Every prompt is checked before the first is timed.
        let asked = try Dictionary(uniqueKeysWithValues: prompts.map { index in
            let tokens = tokenizer.encode(ReplyPrompt.all[index].chat, parsesSpecial: true)
            return (index, try texts.reply(index, promptTokens: tokens))
        })

        func write(_ writer: FollowingWriter, _ index: Int, limit: Int) throws -> MeasuredReply {
            guard let given = asked[index] else { throw ProofFailure("prompt \(index) was not prepared") }
            let sampling = plan.sampling(mode, thinking: ReplyPrompt.all[index].thinking)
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

        let run = GuessSpeedRun(engine: "ours", arm: arm, mode: mode, turn: turn, plan: plan,
                                head: arm == .plain ? nil : headName) {
            print($0.jsonLine)
            fflush(stdout)  // So that a run that is stopped keeps what it has measured.
        }
        // Ours asks for at most 7 guesses in every arm: `four` caps llama.cpp only.
        let writer = FollowingWriter(guessing: arm != .plain)
        try run.run(prompts: prompts, loadSeconds: load / 1000, warmUp: {
            _ = try write(FollowingWriter(guessing: arm != .plain), prompts[0], limit: plan.warmUpTokens)
        }, reply: { try write(writer, $0, limit: plan.limit) })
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
