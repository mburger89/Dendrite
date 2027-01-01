import Testing
@testable import DendriteModel

/// The words each splitting cuts a text into, on cases where they differ. The tokenizer tests compare whole texts with
/// llama.cpp; these need no vocabulary.
struct SplittingTests {
    private func words(_ text: String, _ splitting: Splitting) -> [String] {
        var text = text
        return text.withUTF8 { bytes in
            var words: [String] = []
            PreTokenizer.split(bytes, splitting) { words.append(String(decoding: bytes[$0], as: UTF8.self)) }
            return words
        }
    }

    @Test func aMarkEndsAWordOutsideQwen35() {
        #expect(words("e\u{301}a", .qwen35) == ["e\u{301}a"])
        #expect(words("e\u{301}a", .qwen2) == ["e", "\u{301}a"])
        #expect(words("e\u{301}a", .llamaBPE) == ["e", "\u{301}a"])
        #expect(words("e\u{301}a", .tekken) == ["e\u{301}a"])
    }

    @Test func digits() {
        #expect(words("a 1234567", .qwen2) == ["a", " ", "1", "2", "3", "4", "5", "6", "7"])
        #expect(words("a 1234567", .llamaBPE) == ["a", " ", "123", "456", "7"])
        #expect(words("a 1234567", .tekken) == ["a", " ", "1", "2", "3", "4", "5", "6", "7"])
    }

    @Test(arguments: [("éB", ["é", "B"]), ("éBa", ["éBa"]), ("HTTPServer", ["HTTPServer"]), ("fooBar", ["foo", "Bar"]),
                      ("ПриВет", ["ПриВет"]), ("straßeSTRASSE", ["straße", "STRASSE"]), ("ABC", ["ABC"]),
                      (" Ébc(Def", [" Ébc", "(Def"]), ("é AB", ["é", " AB"])])
    func tekkenWords(text: String, expected: [String]) {
        #expect(words(text, .tekken) == expected)
    }

    @Test func tekkenPunctuationTakesLineBreaksAndSlashes() {
        #expect(words("a//\nb", .tekken) == ["a", "//\n", "b"])
        #expect(words(" .\n/\r/x", .tekken) == [" .\n/\r/", "x"])
        #expect(words(" .\n/", .qwen2) == [" .\n", "/"])
    }

    @Test func spaces() {
        for splitting in Splitting.allCases {
            #expect(words("a   b \n\n  ", splitting) == ["a", "  ", " b", " \n\n", "  "], "\(splitting)")
        }
    }
}
