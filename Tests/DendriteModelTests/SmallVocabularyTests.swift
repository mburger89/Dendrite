import DendriteGGUF
import DendriteTestSupport
import Testing
import DendriteModel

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
        let file = try openVocabulary(pre: "made-up", tokens: tokens, types: types, merges: [])
        #expect(throws: TokenizerError.unsupportedPreTokenizer("made-up")) { try Tokenizer(file: file) }
    }

    @Test func refusesTypesThatDoNotMatchTheTokens() throws {
        let file = try openVocabulary(pre: "qwen35", tokens: tokens, types: [1], merges: [])
        #expect(throws: TokenizerError.self) { try Tokenizer(file: file) }
    }

    // MARK: - Words that are tokens already

    /// "abc" is a token, but the merges alone would not arrive at it.
    private func wordTokenizer(pre: String, type: Int32 = 1) throws -> Tokenizer {
        try Tokenizer(file: openVocabulary(pre: pre, tokens: ["a", "b", "c", "bc", "abc", "<s>"],
                                           types: [1, 1, 1, 1, type, 3], merges: ["b c"], numbers: [startKey: 5]))
    }

    @Test(arguments: ["llama-bpe", "tekken"])
    func aWordThatIsATokenIsTakenWhole(pre: String) throws {
        // Ordinary, control and unused: the type makes no difference to the merging.
        for type: Int32 in [1, 3, 5] {
            #expect(try wordTokenizer(pre: pre, type: type).encode("abc", parsesSpecial: false) == [4], "type \(type)")
        }
    }

    @Test(arguments: ["qwen35", "qwen2"])
    func aWordThatIsATokenIsMergedAllTheSame(pre: String) throws {
        #expect(try wordTokenizer(pre: pre).encode("abc", parsesSpecial: false) == [0, 3])
    }

    /// For measuring what the table of whole words costs: without it the word is merged.
    @Test func theTableOfWholeWordsCanBeLeftOut() throws {
        let file = try openVocabulary(pre: "llama-bpe", tokens: ["a", "b", "c", "bc", "abc", "<s>"],
                                      types: [1, 1, 1, 1, 1, 3], merges: ["b c"], numbers: [startKey: 5])
        #expect(try Tokenizer(file: file).encode("abc", parsesSpecial: false) == [4])
        #expect(try Tokenizer(file: file, takesWholeWords: false).encode("abc", parsesSpecial: false) == [0, 3])
    }

    /// "abc" is only on the way to "abcd" here and has no token of its own, so the word is merged like any other.
    @Test func aMiddleStepOfMergingIsNoWholeWord() throws {
        let tokenizer = try Tokenizer(file: openVocabulary(pre: "llama-bpe", tokens: ["a", "b", "c", "bc", "abcd", "<s>"],
                                                           types: [1, 1, 1, 1, 1, 3],
                                                           merges: ["b c", "a b", "ab c", "abc d"], numbers: [startKey: 5]))
        #expect(tokenizer.encode("abc", parsesSpecial: false) == [0, 3])
    }

    // MARK: - The start token

    private let startKey = "tokenizer.ggml.bos_token_id"

    private func startTokenizer(pre: String, adds: Bool? = nil, start: UInt32? = 1) throws -> Tokenizer {
        try Tokenizer(file: openVocabulary(pre: pre, tokens: ["a", "<s>"], types: [1, 3], merges: [],
                                           numbers: start.map { [startKey: $0] } ?? [:],
                                           flags: adds.map { ["tokenizer.ggml.add_bos_token": $0] } ?? [:]))
    }

    @Test(arguments: [("llama-bpe", true), ("tekken", true), ("qwen2", false), ("qwen35", false)])
    func theSplittingDecidesWhetherATextStartsWithTheStartToken(pre: String, adds: Bool) throws {
        let tokenizer = try startTokenizer(pre: pre)
        #expect(tokenizer.startToken == (adds ? 1 : nil))
        #expect(tokenizer.encode("a", parsesSpecial: false, addsStart: true) == (adds ? [1, 0] : [0]))
        #expect(tokenizer.encode("", parsesSpecial: false, addsStart: true) == (adds ? [1] : []))
        // Only when asked for.
        #expect(tokenizer.encode("a", parsesSpecial: false) == [0])
    }

    @Test func theFilesSettingOverridesTheSplitting() throws {
        #expect(try startTokenizer(pre: "llama-bpe", adds: false).startToken == nil)
        #expect(try startTokenizer(pre: "tekken", adds: false).startToken == nil)
        #expect(try startTokenizer(pre: "qwen2", adds: true).startToken == 1)
        // A number alone adds nothing, and nothing is missing where none is to be added.
        #expect(try startTokenizer(pre: "llama-bpe", adds: false, start: nil).startToken == nil)
    }

    @Test(arguments: [nil, 2] as [UInt32?])
    func refusesAStartTokenThatIsNotThere(start: UInt32?) {
        let error = #expect(throws: TokenizerError.self) { _ = try startTokenizer(pre: "llama-bpe", start: start) }
        #expect(error?.description.contains(startKey) == true)
    }

    // MARK: - The end token at the end of a text

    private func endAddingTokenizer(adds: Bool) throws -> Tokenizer {
        try Tokenizer(file: openVocabulary(pre: "llama-bpe", tokens: ["a", "<s>"], types: [1, 3], merges: [],
                                           numbers: [startKey: 1], flags: ["tokenizer.ggml.add_eos_token": adds]))
    }

    /// llama.cpp would put the end token after every text, which this tokenizer does not do.
    @Test func refusesAFileThatEndsTextsWithTheEndToken() {
        let error = #expect(throws: ModelError.self) { _ = try endAddingTokenizer(adds: true) }
        #expect(error?.description.contains("tokenizer.ggml.add_eos_token") == true)
    }

    @Test func aFileThatSaysItAddsNoEndTokenOpens() throws {
        #expect(try endAddingTokenizer(adds: false).encode("a", parsesSpecial: false, addsStart: true) == [1, 0])
    }

    // MARK: - End tokens

    private func endTokens(_ names: [String], numbers: [String: UInt32] = [:]) throws -> Set<Int32> {
        try Tokenizer(file: openVocabulary(pre: "qwen2", tokens: names, types: names.map { _ in 1 }, merges: [],
                                           numbers: numbers)).endOfText
    }

    @Test func endTokensAreKnownByName() throws {
        let names = ["<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>", "<|eot_id|>",
                     "<|eom_id|>", "<|end_of_text|>", "</s>", "<EOT>", "[EOT]", "[EOS]"]
        #expect(try endTokens(["a"] + names + ["<s>"]) == Set(1...Int32(names.count)))
    }

    @Test(arguments: ["eos_token_id", "eot_token_id", "eom_token_id", "fim_pad_token_id", "fim_rep_token_id",
                      "fim_sep_token_id"])
    func endTokensAreNamedByTheHeader(key: String) throws {
        #expect(try endTokens(["a", "b"], numbers: ["tokenizer.ggml.\(key)": 1]) == [1])
    }

    @Test func aPaddingNameEndsAReplyOnlyWhereTheFillingTokenIsNotNamed() throws {
        #expect(try endTokens(["a", "<PAD>"]) == [1])
        #expect(try endTokens(["a", "[PAD]"]) == [1])
        #expect(try endTokens(["a", "<PAD>", "[PAD]"]) == [1])
        #expect(try endTokens(["a", "<PAD>"], numbers: ["tokenizer.ggml.fim_pad_token_id": 0]) == [0])
        #expect(try endTokens(["a", "<|fim_pad|>", "<PAD>"]) == [1])
    }
}
