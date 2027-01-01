import DendriteGGUF
import DendriteTestSupport
import Testing
import DendriteQwen

/// Made-up vocabularies, so that the chat's markers can be tried without the model.
struct SmallVocabularyTests {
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
