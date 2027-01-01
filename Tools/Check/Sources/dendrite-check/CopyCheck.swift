import DendriteQwen
import DendriteSpeed
import Foundation

/// How far a pick may lie from the plain reply's token and still be a near tie, as a part of the best score.
let nearTieGap: Float = 1e-3

/// How far the score of `token` lies below that of `picked`, as a part of the latter.
func scoreGap(_ scores: UnsafeBufferPointer<Float>, picked: Int32, token: Int32) -> Float {
    (scores[Int(picked)] - scores[Int(token)]) / abs(scores[Int(picked)])
}

/// Writes each prompt's greedy reply plainly with llama.cpp, then follows it once with each way of copying: the copying
/// must pick the plain reply's tokens, but for near ties. Follows, so that one near tie does not hide what comes after.
/// No time is measured.
func copyCheck(modelPath: String, prompts file: URL, names: [String]?, methods: [CopyingMethod], limit: Int) throws {
    try requireGPULock()
    let all = try read(CopyPrompts.self, from: file).all
    let asked = names ?? all.map(\.name)
    guard asked.allSatisfy({ name in all.contains { $0.name == name } }) else {
        throw CheckError("--names takes names of \(all.map(\.name).joined(separator: ", "))")
    }
    let plan = GuessPlan()
    let model = try watched("the load", limit: 120) {
        try LlamaGuessingModel(path: modelPath, plan: plan, guesses: plan.copyGuesses, copying: methods.first)
    }
    try model.sample(plan.sampling(.greedy, thinking: false), seed: plan.timedSeed)
    var beyond = 0
    for (name, user) in all where asked.contains(name) {
        let prompt = try model.promptTokens(ReplyPrompt(kind: name, system: nil, user: user))
        func write(_ copies: (any CopySource)?, given: [Int32]?) throws -> FollowedReply {
            try watched("a reply to \(name)", limit: 250) {
                try FollowingWriter(guessing: false, copies: copies)
                    .write(model, prompt: prompt, settings: SamplerSettings(temperature: 0), limit: limit,
                           given: given, bytes: model.bytes(of:), endOfText: model.endOfText)
            }
        }
        let plain = try write(nil, given: nil).tokens
        print("\(name): prompt \(prompt.count) tokens, plain reply \(plain.count)")
        for method in methods {
            var picked = 0
            var gaps: [(at: Int, gap: Float)] = []
            model.onPick = { token, scores in
                if token != plain[picked] { gaps.append((picked, scoreGap(scores, picked: token, token: plain[picked]))) }
                picked += 1
            }
            let reply = try write(method.source(), given: plain)
            model.onPick = nil
            guard reply.tokens == plain else { throw CheckError("\(name), \(method.name): the reply was not followed") }
            beyond += gaps.filter { $0.gap > nearTieGap }.count
            let worst = gaps.max { $0.gap < $1.gap }
            print("  \(method.name): \(reply.statistics.rounds) rounds, \(reply.statistics.guessesMade) drafted, "
                + "\(reply.statistics.guessesKept) kept, \(picked) picks, \(gaps.count) not the plain token"
                + (worst.map { String(format: ", widest gap %.2g at token %d", $0.gap, $0.at) } ?? ""))
            fflush(stdout)
        }
    }
    guard beyond == 0 else { throw CheckError("\(beyond) picks were further from the plain token than a near tie") }
    print("every pick is the plain reply's token or a near tie (a gap of at most \(nearTieGap) of the best score)")
}
