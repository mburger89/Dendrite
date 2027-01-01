import DendriteGGUF
import DendriteMetal
import DendriteQwen
import DendriteSpeed
import Foundation

extension StepResult: ReplayStep {}
extension QwenModel: ReplayedModel {}

/// The text with guessing beside the text without, on the whole model. The judging is in RoundsJudging.swift.
enum Rounds: ProofCommand {
    static let name = "rounds"
    static let usage = """
        rounds [--prompts 0,1,... (default: all)] [--limit 200] [--seed 1] [--head quick|full] [--guesses N]
              [--model PATH (default: $DENDRITE_MODEL)]
          Writes each prompt's reply without and with guessing, greedy and sampled. Fails unless the two are equal, or
          first differ at a near tie; also for a reply without a single guess, for a run without a right one, and when no
          reply to the short prompts ends by itself. The planner drafts by what rounds cost, so only a fixed count
          (--guesses) gives shares of kept guesses that two heads can be compared by.
        """
    static let valueOptions: Set<String> = ["--model", "--prompts", "--limit", "--seed", "--head", "--guesses"]
    static let flags: Set<String> = []

    /// Room for the longest prompt and its reply.
    private static let contextTokens = 2048

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let head = try Write.head(arguments)
        guard let limit = Int(try option("limit", in: arguments) ?? "200"), (1...1000).contains(limit) else {
            throw ProofFailure("--limit takes 1 to 1000")
        }
        guard let seed = UInt64(try option("seed", in: arguments) ?? "1") else { throw ProofFailure("--seed takes a number") }
        var guessing = Guessing.planned
        if let text = try option("guesses", in: arguments) {
            guard let count = Int(text), (1...7).contains(count) else { throw ProofFailure("--guesses takes 1 to 7") }
            guessing = .fixed(count)
        }
        // The long ones first, then the two short ones, which only this command asks.
        let all = ReplyPrompt.all.map { (kind: $0.kind, chat: $0.chat, thinking: $0.thinking, short: false) }
            + shortPrompts.map { (kind: $0.kind, chat: $0.chat, thinking: false, short: true) }
        let chosen = try chosenPrompts(option("prompts", in: arguments), of: all.count).map { all[$0] }

        let file = try GGUFFile(url: URL(filePath: path))
        try requireQwen35(file, for: name)
        let tokenizer = try Tokenizer(file: file)
        // One model for both: a plain reply is one whose writer makes no guesses.
        let model = try QwenModel(gpu: GPU(), file: file, contextTokens: contextTokens, guessing: head)
        // The head asked for may not be what the model can use, and the figures are of the one it uses.
        print("guesses scored with the \(model.guessingHead == .quick ? "quick" : "full") head")
        let plainWriter = try TextGenerator(model: model, tokenizer: tokenizer, guessing: .off)
        let guessingWriter = try TextGenerator(model: model, tokenizer: tokenizer, guessing: guessing)

        var replies: [ReplyResult] = []
        var equal = 0, nearTies = 0
        var totals = (rounds: 0, made: 0, kept: 0, tokens: 0)
        for prompt in chosen {
            // The prompts are made up here, so their markers can be read as markers.
            let ids = tokenizer.encode(prompt.chat, parsesSpecial: true)
            let sampled = SamplerSettings(temperature: prompt.thinking ? 0.6 : 0.7, topK: 20,
                                          topP: prompt.thinking ? 0.95 : 0.8, minP: 0, seed: seed)
            for (mode, settings) in [("greedy", SamplerSettings(temperature: 0)), ("sampled", sampled)] {
                let plain = try plainWriter.trace(prompt: ids, settings: settings, limit: limit)
                let guessed = try guessingWriter.trace(prompt: ids, settings: settings, limit: limit)
                let written = guessed.statistics
                totals.rounds += written.rounds
                totals.made += written.guessesMade
                totals.kept += written.guessesKept
                totals.tokens += guessed.tokens.count - 1
                func rate(_ statistics: WriteStatistics) -> String {
                    // The first token comes out of the reading; at the end of a reply one more was picked to end it.
                    let picks = max(0, statistics.writtenTokens - (statistics.end == .endOfText ? 0 : 1))
                    return statistics.writeSeconds > 0
                        ? String(format: "%.1f", Double(picks) / statistics.writeSeconds) : "-"
                }
                let perRound = written.rounds > 0
                    ? String(format: "%.2f", Double(guessed.tokens.count - 1) / Double(written.rounds)) : "-"
                print("\(prompt.kind), \(mode): prompt \(ids.count), tokens \(plain.tokens.count) plain "
                    + "\(guessed.tokens.count) guessing, rounds \(written.rounds), guesses made \(written.guessesMade) "
                    + "kept \(written.guessesKept), tokens a round \(perRound), tokens/s \(rate(plain.statistics)) plain "
                    + "\(rate(written)) guessing (untimed, an indication)")
                print("  ended \(plain.statistics.end) plain, \(written.end) guessing"
                    + (endWasGuessed(tokens: guessed.tokens, rounds: guessed.rounds, endOfText: tokenizer.endOfText)
                        ? ", at a right guess inside a round" : ""))
                func record(passed: Bool) {
                    replies.append(ReplyResult(name: "\(prompt.kind), \(mode)", short: prompt.short, passed: passed,
                                               tokens: written.writtenTokens,
                                               endedByItself: plain.statistics.end == .endOfText && written.end == .endOfText,
                                               made: written.guessesMade, kept: written.guessesKept))
                }
                guard let place = firstDifference(plain.tokens, guessed.tokens) else {
                    let ending = endingDifference(plain.statistics, written)
                    if ending == nil { equal += 1 }
                    record(passed: ending == nil)
                    print("  \(ending ?? "equal")")
                    continue
                }
                let verdict = try judgePlace(model, prompt: ids, settings: settings, plain: plain.tokens,
                                             guessed: guessed.tokens, rounds: guessed.rounds, at: place)
                if verdict.passed { nearTies += 1 }
                record(passed: verdict.passed)
                print("  first difference at token \(place): \(verdict.text)")
                print("  plain \(plain.tokens)\n  guessing \(guessed.tokens)")
            }
        }
        print("replies \(replies.count): equal \(equal), near ties \(nearTies), failures \(replies.count - equal - nearTies); "
            + "guessing: rounds \(totals.rounds), guesses made \(totals.made) kept \(totals.kept), tokens a round "
            + String(format: "%.2f", Double(totals.tokens) / Double(max(1, totals.rounds))))
        try requireRoundsPass(replies)
    }
}

/// Requests with a short answer, so that the end of a reply is met while guessing.
private let shortPrompts: [(kind: String, chat: String)] = [
    ("short English", "Give three tips for keeping a house plant alive, each as one short sentence."),
    ("short German", "Nenne drei Tipps, wie Brot länger frisch bleibt, jeden in einem kurzen Satz."),
].map { kind, user in
    (kind, "<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}
