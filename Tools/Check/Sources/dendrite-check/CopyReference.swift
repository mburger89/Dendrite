import DendriteSpeed
import Foundation

/// llama.cpp's greedy replies to the prompts that change a given text (Tests/Fixtures/copy-prompts.json): the fixed texts
/// that both engines follow when copying is timed, and how much of each was copied.

struct CopyPrompts: Codable {
    var prompts, tuning: [GreedyPrompt]

    /// The prompts by the name a reply is kept under; the tuning ones are kept apart by theirs.
    var all: [(name: String, user: String)] {
        prompts.map { ($0.name, $0.user) } + tuning.map { ("tuning: \($0.name)", $0.user) }
    }
}

private let replyLimit = 900
/// Tokens in a row that the prompt holds too, from which on they count as copied.
private let copiedRun = 8

/// The share of `reply`'s tokens that lie in a stretch of at least `run` tokens which also stands in `given`.
func copiedShare(of reply: [Int32], from given: [Int32], run: Int = copiedRun) -> Float {
    guard reply.count >= run, given.count >= run else { return 0 }
    let runs = Set((0...(given.count - run)).map { Array(given[$0..<$0 + run]) })
    var copied = [Bool](repeating: false, count: reply.count)
    for start in 0...(reply.count - run) where runs.contains(Array(reply[start..<start + run])) {
        for i in start..<start + run { copied[i] = true }
    }
    return Float(copied.filter { $0 }.count) / Float(reply.count)
}

/// Writes the replies to the named prompts (all without names) into `directory`/copy-replies.json, beside those already
/// there, so that the prompts can be shared among several runs.
func copyReference(modelPath: String, directory: URL, prompts file: URL, names: [String]?) throws {
    let prompts = try read(CopyPrompts.self, from: file).all
    let asked = names ?? prompts.map(\.name)
    guard asked.allSatisfy({ name in prompts.contains { $0.name == name } }) else {
        throw CheckError("--names takes names of \(prompts.map(\.name).joined(separator: ", "))")
    }
    let shape = try ModelShape(path: modelPath)
    let info = try modelInfo(path: modelPath, shape: shape)
    let out = directory.appendingPathComponent("copy-replies.json")
    try requireRightModel(writingIn: directory, info, shortName: shape.shortName)
    let model = try FullModel(path: modelPath, microBatch: 512, hostStates: false)
    var texts = try writtenTexts(in: out)
    for (name, user) in prompts where asked.contains(name) {
        let chat = ReplyPrompt(kind: name, system: nil, user: user).chat(for: shape.architecture.chatFormat)
        let ids = (model.startToken.map { [$0] } ?? []) + (try model.tokenize(chat, parseSpecial: true))
        try requireStart(ids, model.startToken, name)
        var text = try greedy(model, name: name, prompt: ids, oneByOne: shape.architecture != .qwen35, limit: replyLimit)
        // What the user gave, not the format's own tokens around it, is what can be copied.
        text.copied = copiedShare(of: text.written, from: try model.tokenize(user, parseSpecial: false))
        texts = texts.filter { $0.name != name } + [text]
        try write(GreedyFile(how: how(model, info, perDecode: 1), texts: texts), to: out)
        print("\(name): prompt \(ids.count) read one token at a time: \(text.promptOneByOne == true), reply \(text.written.count)\(text.ended ? "" : " (cut)"), "
            + String(format: "copied %.0f %%", (text.copied ?? 0) * 100))
        fflush(stdout)
    }
}
