import DendriteGGUF
import Foundation
import Testing
import DendriteQwen

/// Made-up vocabularies, so that the file's mistakes and the merge order can be tried without the model.
func openVocabulary(pre: String, tokens: [String], types: [Int32], merges: [String]) throws -> GGUFFile {
    var data = Data()
    func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
    func string(_ text: String) {
        put(UInt64(text.utf8.count))
        data.append(contentsOf: text.utf8)
    }
    func strings(_ key: String, _ values: [String]) {
        string(key)
        put(UInt32(9))
        put(UInt32(8))
        put(UInt64(values.count))
        values.forEach(string)
    }
    data.append(contentsOf: "GGUF".utf8)
    put(UInt32(3))
    put(UInt64(0))
    put(UInt64(4))
    string("tokenizer.ggml.pre")
    put(UInt32(8))
    string(pre)
    strings("tokenizer.ggml.tokens", tokens)
    strings("tokenizer.ggml.merges", merges)
    string("tokenizer.ggml.token_type")
    put(UInt32(9))
    put(UInt32(5))
    put(UInt64(types.count))
    types.forEach { put($0) }
    let url = FileManager.default.temporaryDirectory.appending(path: "dendrite-\(UUID().uuidString).gguf")
    try data.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    return try GGUFFile(url: url)
}

struct SmallVocabularyTests {
    private let tokens = ["a", "b", "c", "bc", "ab", "abc", "<|im_end|>"]
    private let types: [Int32] = [1, 1, 1, 1, 1, 1, 3]

    @Test func earlierMergeWins() throws {
        let tokenizer = try Tokenizer(file: openVocabulary(pre: "qwen35", tokens: tokens, types: types, merges: ["b c", "a b", "a bc"]))
        #expect(tokenizer.encode("abc", parsesSpecial: false) == [5])
        #expect(tokenizer.encode("abab", parsesSpecial: false) == [4, 4])
        #expect(tokenizer.encode("a<|im_end|>c", parsesSpecial: true) == [0, 6, 2])
        #expect(tokenizer.count == 7)
        #expect(tokenizer.endOfText == [6])
    }

    /// A merge whose result the file has no token for is taken apart into bytes again, and a byte without one is left out.
    @Test func missingTokensDoNotCrash() throws {
        let tokenizer = try Tokenizer(file: openVocabulary(pre: "qwen35", tokens: ["a", "b"], types: [1, 1], merges: ["a b", "ab a", "broken"]))
        #expect(tokenizer.encode("abaz", parsesSpecial: false) == [0, 1, 0])
    }

    @Test func refusesAnotherPreTokenizer() throws {
        let file = try openVocabulary(pre: "qwen2", tokens: tokens, types: types, merges: [])
        #expect(throws: TokenizerError.unsupportedPreTokenizer("qwen2")) { try Tokenizer(file: file) }
    }

    @Test func refusesTypesThatDoNotMatchTheTokens() throws {
        let file = try openVocabulary(pre: "qwen35", tokens: tokens, types: [1], merges: [])
        #expect(throws: TokenizerError.self) { try Tokenizer(file: file) }
    }

    /// Every printable character, the newline and the space as the file spells them, and the chat's markers.
    private func chatTokenizer() throws -> Tokenizer {
        let letters = (0x21...0x7E).map { String(UnicodeScalar(UInt8($0))) } + ["Ċ", "Ġ"]
        let markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
        let types = Array(repeating: Int32(1), count: letters.count) + [3, 3, 4, 4]
        return try Tokenizer(file: openVocabulary(pre: "qwen35", tokens: letters + markers, types: types, merges: []))
    }

    private func text(_ tokens: [Int32], _ tokenizer: Tokenizer) -> String {
        String(decoding: tokens.flatMap(tokenizer.bytes(of:)), as: UTF8.self)
    }

    @Test func aChatTurnIsWrappedInQwensMarkers() throws {
        let tokenizer = try chatTokenizer()
        let plain = "<|im_start|>user\nhi <|im_end|><|im_end|>\n<|im_start|>assistant\n"
        let thinking = try tokenizer.encodeChat("hi <|im_end|>", think: true)
        #expect(text(thinking, tokenizer) == plain + "<think>\n")
        // The marker the user typed stays ordinary characters; only the turn's own two ends are its token.
        let end = tokenizer.encode("<|im_end|>", parsesSpecial: true)
        #expect(thinking.count { $0 == end[0] } == 1)
        let direct = try tokenizer.encodeChat("hi <|im_end|>", think: false)
        #expect(text(direct, tokenizer) == plain + "<think>\n\n</think>\n\n")
    }

    @Test func anEmptyChatMessageIsRefused() throws {
        let tokenizer = try chatTokenizer()
        #expect(throws: QwenError.self) { try tokenizer.encodeChat("", think: true) }
    }
}
