import Foundation
import Testing
@testable import dendrite_check

/// A header of one of the four plain architectures, as `ModelShape` asks for it.
private func plain(_ architecture: String, width: Int, heads: Int, kv: Int, headLength: Int? = nil, layers: Int,
                   vocabulary: Int, fileType: Int = 15) throws -> ModelShape {
    var keys = ["\(architecture).embedding_length": width, "\(architecture).attention.head_count": heads,
                "\(architecture).attention.head_count_kv": kv, "\(architecture).block_count": layers, "general.file_type": fileType]
    keys["\(architecture).attention.key_length"] = headLength
    return try ModelShape(architecture: architecture, vocabulary: vocabulary) { keys[$0] }
}

private let tried = [
    ("devstral-q4", "mistral3", 5120, 32, 8, 40, 131_072),
    ("llama8b-q4", "llama", 4096, 32, 8, 32, 128_256),
    ("qwen3-8b-q4", "qwen3", 4096, 32, 8, 36, 151_936),
    ("coder7b-q4", "qwen2", 3584, 28, 4, 28, 152_064),
]

@Suite struct PlainModelTests {
    @Test func theFourFilesOpenWithTheirNames() throws {
        for (name, architecture, width, heads, kv, layers, vocabulary) in tried {
            let shape = try plain(architecture, width: width, heads: heads, kv: kv, layers: layers, vocabulary: vocabulary)
            #expect(shape.shortName == name)
            #expect(shape.layers == layers && shape.queryHeads == heads && shape.kvHeads == kv)
            // A head's width follows from the width where the header does not give it.
            #expect(shape.headWidth == width / heads)
            #expect(shape.guessingLayer == nil)
        }
        #expect(try plain("llama", width: 4096, heads: 32, kv: 8, headLength: 64, layers: 32, vocabulary: 1).headWidth == 64)
        // The same width and file type as another file does not make it that file.
        #expect(try plain("llama", width: 4096, heads: 32, kv: 8, layers: 36, vocabulary: 128_256).shortName == "unknown")
    }

    @Test func anotherArchitectureIsRefusedByName() {
        #expect { try plain("gemma4", width: 3840, heads: 16, kv: 16, layers: 48, vocabulary: 1) } throws: {
            "\($0)".contains("gemma4")
        }
    }

    @Test(arguments: ["time", "guess-speed", "baseline", "rounds", "accept", "guesses", "guess-texts", "quick-write"])
    func commandsThatNeedTheDeltaNetRefuseAPlainFileByName(command: String) throws {
        for (name, architecture, width, heads, kv, layers, vocabulary) in tried {
            let shape = try plain(architecture, width: width, heads: heads, kv: kv, layers: layers, vocabulary: vocabulary)
            #expect { try requireDeltaNet(shape, for: command) } throws: {
                "\($0)".contains(name) && "\($0)".contains(command)
            }
        }
    }

    @Test func tokensOfReferenceAreNotTakenForAnotherArchitectureOrVocabulary() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-check-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for folder in ["reference", "other"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        try "a".write(to: root.appendingPathComponent("reference/tokens.json"), atomically: true, encoding: .utf8)
        let other = root.appendingPathComponent("other")
        var shapes = [try ModelShape(architecture: "qwen35", vocabulary: 151_936) { key in
            ["qwen35.embedding_length": 4096, "qwen35.attention.head_count": 16, "qwen35.ssm.time_step_rank": 32,
             "qwen35.block_count": 32, "general.file_type": 7][key]
        }]
        shapes += try tried.map { try plain($0.1, width: $0.2, heads: $0.3, kv: $0.4, layers: $0.5, vocabulary: $0.6) }
        for shape in shapes {
            #expect { try fixtureInput("tokens.json", in: other, for: shape) } throws: { "\($0)".contains("tokens.json") }
        }
    }

    @Test func aTextThatNeedsAStartTokenHasExactlyOne() throws {
        try requireStart([1, 5, 6], 1, "code")
        try requireStart([5, 6], nil, "code")
        for bad in [[5, 6], [1, 1, 5], [1, 5, 1], []] as [[Int32]] {
            #expect(throws: CheckError.self) { try requireStart(bad, 1, "code") }
        }
    }

    @Test func theStartTokenIsCountedInTheTextsLength() throws {
        // One token to a letter; the start token is 0.
        func tokenize(_ text: String) -> [Int32] { text.utf8.map(Int32.init) }
        func piece(_ token: Int32) -> [UInt8] { [UInt8(token)] }
        let cut = try cutText("t", "aaaaaa", to: 4, start: 0, tokenize: tokenize, piece: piece)
        #expect(cut.tokens == [0, 97, 97, 97] && cut.text == "aaa")
        // A tokenizer that writes a start token of its own would give two.
        #expect(throws: CheckError.self) {
            try cutText("t", "aaaa", to: 4, start: 0, tokenize: { [0] + tokenize($0) }, piece: piece)
        }
    }
}
