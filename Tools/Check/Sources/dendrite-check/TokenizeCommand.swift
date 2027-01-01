import Foundation
import llama

/// What llama.cpp makes of each text, for Dendrite's tokenizer tests to compare with.
struct TokenizeReference: Encodable {
    struct Entry: Encodable {
        /// Special markers read as ordinary text.
        let plain: [Int32]
        /// Special markers read as their tokens; left out when that changes nothing.
        let parsed: [Int32]?
    }
    let count: Int
    let endOfText: [Int32]
    /// The token llama.cpp puts before a text when asked to add the special ones; left out when it adds none.
    let startToken: Int32?
    /// The first text encoded that way, markers read as their tokens.
    let added: [Int32]
    /// In the order of the texts.
    let texts: [Entry]
}

/// Reads the vocabulary only: no weights, no GPU.
func tokenize(modelPath: String, file: URL, out: URL) throws {
    llama_log_set({ _, _, _ in }, nil)
    llama_backend_init()
    defer { llama_backend_free() }
    var params = llama_model_default_params()
    params.vocab_only = true
    let model = try require(llama_model_load_from_file(modelPath, params), "could not load the vocabulary")
    defer { llama_model_free(model) }
    let vocabulary = try require(llama_model_get_vocab(model), "no vocabulary")
    let texts = try JSONDecoder().decode([String].self, from: Data(contentsOf: file))

    func encode(_ text: String, parsesSpecial: Bool, addsSpecial: Bool = false) throws -> [Int32] {
        // The length is passed, so a zero byte in the text does not end it.
        let bytes = text.utf8.map { CChar(bitPattern: $0) } + [0]
        var ids = [llama_token](repeating: 0, count: bytes.count + 8)
        let n = bytes.withUnsafeBufferPointer {
            llama_tokenize(vocabulary, $0.baseAddress, Int32(bytes.count - 1), &ids, Int32(ids.count), addsSpecial, parsesSpecial)
        }
        guard n >= 0 else { throw CheckError("llama_tokenize failed") }
        return Array(ids[0..<Int(n)])
    }

    let entries = try texts.map { text in
        let plain = try encode(text, parsesSpecial: false)
        let parsed = try encode(text, parsesSpecial: true)
        return TokenizeReference.Entry(plain: plain, parsed: parsed == plain ? nil : parsed)
    }
    let count = llama_vocab_n_tokens(vocabulary)
    let reference = TokenizeReference(count: Int(count), endOfText: (0..<count).filter { llama_vocab_is_eog(vocabulary, $0) },
                                      startToken: llama_vocab_get_add_bos(vocabulary) ? llama_vocab_bos(vocabulary) : nil,
                                      added: try encode(texts.first ?? "", parsesSpecial: true, addsSpecial: true),
                                      texts: entries)
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    try encoder.encode(reference).write(to: out)
    print("texts \(entries.count), tokens \(entries.reduce(0) { $0 + $1.plain.count })")
}
