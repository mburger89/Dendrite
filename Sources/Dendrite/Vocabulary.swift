import DendriteGGUF
import DendriteInterface
import DendriteModel

/// A file's tokens, apart from its model: it holds the tokenizer and two numbers of the header, not the file.
struct FileVocabulary: DendriteVocabulary {
    private let tokenizer: Tokenizer
    let bosToken, eosToken: Int32?

    init(_ tokenizer: Tokenizer, file: GGUFFile) {
        self.tokenizer = tokenizer
        func token(_ name: String) -> Int32? {
            guard case .int(let id) = file.metadata["tokenizer.ggml.\(name)_token_id"], id >= 0,
                  id < tokenizer.count else { return nil }
            return Int32(id)
        }
        bosToken = token("bos")
        eosToken = token("eos")
    }

    var count: Int { tokenizer.count }
    var wantsStart: Bool { tokenizer.startToken != nil }

    func encode(_ text: String, readsControl: Bool) -> [Int32] {
        tokenizer.encode(text, parsesSpecial: readsControl)
    }

    func appendBytes(of token: Int32, to bytes: inout [UInt8]) {
        bytes += tokenizer.bytes(of: token)
    }

    // A number that is no token is in none of these sets.
    func isControl(_ token: Int32) -> Bool { tokenizer.controlTokens.contains(token) }
    func isUserDefined(_ token: Int32) -> Bool { tokenizer.userDefinedTokens.contains(token) }
    func ends(_ token: Int32) -> Bool { tokenizer.endOfText.contains(token) }
}
