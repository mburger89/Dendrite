/// The vocabulary of the tiny models: the 256 bytes, a few merges, the markers of a chat and fillers, under the
/// tokenizer's keys of a file.
public enum TinyVocabulary {
    private static let merges = ["t h", "th e", "i n", "in g"]
    private static let merged = ["th", "the", "in", "ing"]
    /// Control tokens; the second ends a reply.
    public static let imStart: Int32 = 260, imEnd: Int32 = 261
    /// User-defined tokens.
    public static let think: Int32 = 262, endOfThink: Int32 = 263, toolCall: Int32 = 264, endOfToolCall: Int32 = 265

    /// The bytes as a file spells them, as GPT-2 did: a printable one is itself, the others count from U+0100 on.
    private static let byteSpellings: [String] = {
        var next: UInt32 = 0x100
        return (0...255).map { (byte: UInt32) in
            if (0x21...0x7E).contains(byte) || (0xA1...0xAC).contains(byte) || (0xAE...0xFF).contains(byte) {
                return String(Character(UnicodeScalar(UInt8(byte))))
            }
            defer { next += 1 }
            return UnicodeScalar(next).map { String(Character($0)) } ?? ""
        }
    }()

    static func header(splitting: String, count: Int) -> [String: TinyLlama.Value] {
        let markers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
        let named = byteSpellings + merged + markers
        let fillers = (named.count..<count).map { "filler-\($0)" }
        let types = [Int32](repeating: 1, count: byteSpellings.count + merged.count) + [3, 3, 4, 4, 4, 4]
            + [Int32](repeating: 1, count: fillers.count)
        return [
            "tokenizer.ggml.pre": .string(splitting),
            "tokenizer.ggml.tokens": .strings(named + fillers),
            "tokenizer.ggml.token_type": .ints(types),
            "tokenizer.ggml.merges": .strings(merges),
            "tokenizer.ggml.bos_token_id": .int(Int(imStart)),
            "tokenizer.ggml.eos_token_id": .int(Int(imEnd)),
        ]
    }
}
