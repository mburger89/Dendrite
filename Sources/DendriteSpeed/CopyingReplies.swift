import Foundation

/// What the copying arm follows: the prompts that ask for a changed copy of a text, and one engine's plain greedy
/// replies to them, as `dendrite-check copy-reference` writes them.
public struct CopyingReplies: Sendable {
    /// The prompts by number, each with its name as `kind`: the measured ones, then those for trying settings.
    public let prompts: [ReplyPrompt]
    /// The replies to follow, numbered as the prompts. A prompt whose reply the file lacks has none.
    public let texts: GivenTexts

    /// The model file that wrote the replies, where the file records it.
    private let model: Writer?

    /// Refuses replies of another model file than the one of `bytes` bytes: a relative with the same chat format and
    /// vocabulary reads the prompts as the same tokens, and would follow them without a word.
    public func requireModel(bytes: Int) throws {
        guard let model, model.bytes != bytes else { return }
        throw GuessSpeedError.wrongTexts("they were written by another model (a file of \(model.bytes) bytes) than the "
            + "one being run (\(bytes) bytes)")
    }

    private struct PromptFile: Decodable {
        struct Prompt: Decodable { let name, user: String }
        let prompts, tuning: [Prompt]
    }

    /// The size alone tells the files apart.
    private struct Writer: Decodable, Sendable { let bytes: Int }

    private struct ReplyFile: Decodable {
        struct Text: Decodable {
            let name: String
            let promptTokens, written: [Int32]
        }
        struct How: Decodable { let model: Writer? }
        let how: How?
        let texts: [Text]
    }

    /// `replies` is a model's copy-replies.json, `prompts` the copy-prompts.json they answer.
    public static func read(replies: String, prompts: String) throws -> CopyingReplies {
        func decode<File: Decodable>(_ path: String) throws -> File {
            try JSONDecoder().decode(File.self, from: Data(contentsOf: URL(filePath: path)))
        }
        let asked: PromptFile = try decode(prompts)
        let answered: ReplyFile = try decode(replies)
        // A tuning prompt may share its name with a measured one, so the replies keep it apart by a mark.
        let all = asked.prompts.map { ($0.name, $0.user) } + asked.tuning.map { ("tuning: \($0.name)", $0.user) }
        let found = all.enumerated().compactMap { index, prompt in
            answered.texts.first { $0.name == prompt.0 }
                .map { GivenReply(prompt: index, promptTokens: $0.promptTokens, tokens: $0.written) }
        }
        return CopyingReplies(prompts: all.map { ReplyPrompt(kind: $0.0, system: nil, user: $0.1) },
                              texts: GivenTexts(mode: .greedy, replies: found), model: answered.how?.model)
    }
}
