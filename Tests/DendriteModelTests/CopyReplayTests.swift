import Foundation
import Testing
@testable import DendriteModel

/// A file's replies to the copy prompts, as `Tests/Fixtures` keeps them: the tokens, without the rest.
private struct Replies: Decodable {
    struct Reply: Decodable {
        let promptTokens, written: [Int32]
    }

    let texts: [Reply]
}

struct CopyReplayTests {
    /// The rounds that the rule takes on the four tuning prompts, 8 to 11, of each file with one kind of layer, counted
    /// without a model: the rounds depend on the text alone.
    @Test(arguments: [
        ("coder7b-q4", [74, 127, 68, 13]), ("llama8b-q4", [57, 84, 35, 11]),
        ("qwen3-8b-q4", [81, 140, 31, 15]), ("devstral-q4", [48, 142, 125, 13]),
    ])
    func theTuningRepliesTakeTheRoundsOfTheReference(file: String, rounds: [Int]) throws {
        let url = URL(filePath: #filePath).deletingLastPathComponent()
            .appending(path: "../Fixtures/reference-\(file)/copy-replies.json")
        let replies = try JSONDecoder().decode(Replies.self, from: Data(contentsOf: url)).texts
        let counted = try replies[8..<12].map {
            try dryRounds(prompt: $0.promptTokens, given: $0.written, copies: CopyPlanner()).count
        }
        #expect(counted == rounds)
    }
}
