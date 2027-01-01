/// How a file's pre-tokenizer cuts text into words. The raw values are the names in `tokenizer.ggml.pre`.
public enum Splitting: String, CaseIterable, Sendable {
    case qwen35, qwen2, llamaBPE = "llama-bpe", tekken

    /// Whether a word that is a token already is still built up by merging. Where it isn't, it is taken whole.
    public var mergesWholeWords: Bool { self == .qwen35 || self == .qwen2 }
}

/// Cuts text into the words that are merged into tokens, each on its own.
///
/// These are llama.cpp's splitters in b13468, written again in Swift: `unicode_regex_split_custom_qwen35`, `_qwen2` and
/// `_llama3` in `unicode.cpp`, and for `tekken` the two patterns `llama-vocab.cpp` gives it, one of which has no code of
/// its own there and is run as a regular expression. Where a splitter and the pattern it stands for disagree, the
/// splitter is what the model is run with, so it is what is followed here. The text is not normalised.
enum PreTokenizer {
    /// Calls `word` with the byte range of each word, in order. The words cover the whole text.
    static func split(_ text: UnsafeBufferPointer<UInt8>, _ splitting: Splitting, _ word: (Range<Int>) -> Void) {
        let characters = Characters(text)
        var pos = 0
        while pos < characters.count {
            let start = pos
            switch splitting {
            // `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|...`
            case .qwen35: pos = characters.word(at: pos, letters: .wordPart, digits: 1)
            // The same, but a mark is no part of a word.
            case .qwen2: pos = characters.word(at: pos, letters: .letter, digits: 1)
            // The same as `qwen2`, but `\p{N}{1,3}`.
            case .llamaBPE: pos = characters.word(at: pos, letters: .letter, digits: 3)
            case .tekken: pos = characters.tekkenWord(at: pos)
            }
            word(characters.starts[start]..<characters.starts[pos])
        }
    }

    /// The Unicode classes the patterns name.
    struct CharacterClass: OptionSet {
        let rawValue: UInt8
        static let letter = CharacterClass(rawValue: 1)
        static let mark = CharacterClass(rawValue: 2)
        static let number = CharacterClass(rawValue: 4)
        static let whitespace = CharacterClass(rawValue: 8)
        /// Every character that exists, so that only the end of the text has no class.
        static let present = CharacterClass(rawValue: 16)
        static let wordPart: CharacterClass = [.letter, .mark]

        static let ascii: [CharacterClass] = (0..<128).map { CharacterClass(Unicode.Scalar(UInt8($0))) }

        init(rawValue: UInt8) { self.rawValue = rawValue }

        init(_ scalar: Unicode.Scalar) {
            let properties = scalar.properties
            var result = CharacterClass.present
            if properties.isWhitespace { result.insert(.whitespace) }
            // llama.cpp's tables are those of Unicode 15.1, so a character added later has no class there.
            if let age = properties.age, age.major < 15 || (age.major == 15 && age.minor <= 1) {
                switch properties.generalCategory {
                case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                    result.insert(.letter)
                case .nonspacingMark, .spacingMark, .enclosingMark: result.insert(.mark)
                case .decimalNumber, .letterNumber, .otherNumber: result.insert(.number)
                default: break
                }
            }
            self = result
        }
    }

    /// The text as characters. Past the end there is nothing: no class and no character.
    private struct Characters {
        private var classes: [CharacterClass] = []
        /// The byte itself if the character is ASCII, else 0xFF.
        private var ascii: [UInt8] = []
        /// Where each character starts, and where the text ends.
        private(set) var starts: [Int] = []

        var count: Int { classes.count }

        init(_ text: UnsafeBufferPointer<UInt8>) {
            classes.reserveCapacity(text.count)
            ascii.reserveCapacity(text.count)
            starts.reserveCapacity(text.count + 1)
            var i = 0
            while i < text.count {
                let lead = text[i]
                starts.append(i)
                if lead < 0x80 {
                    classes.append(CharacterClass.ascii[Int(lead)])
                    ascii.append(lead)
                    i += 1
                    continue
                }
                // The text comes from a Swift string, so it is UTF-8. The limits only keep a cut-off end inside the buffer.
                let length = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2
                var value = UInt32(lead) & (0x7F >> length)
                for j in (i + 1)..<min(i + length, text.count) { value = value << 6 | UInt32(text[j] & 0x3F) }
                classes.append(CharacterClass(Unicode.Scalar(value) ?? "\u{FFFD}"))
                ascii.append(0xFF)
                i += length
            }
            starts.append(text.count)
        }

        private func kind(_ at: Int) -> CharacterClass { at < count ? classes[at] : [] }
        private func byte(_ at: Int) -> UInt8 { at < count ? ascii[at] : 0 }
        private func isLineBreak(_ at: Int) -> Bool { byte(at) == 0x0D || byte(at) == 0x0A }

        /// Where the word that starts at `pos` ends, for `qwen35`, `qwen2` and `llama-bpe`. `letters` is what a word is
        /// made of and `digits` how many numbers go together.
        func word(at pos: Int, letters: CharacterClass, digits: Int) -> Int {
            let ending = contraction(pos)
            if ending > 0 { return pos + ending }
            let here = kind(pos)
            if !isLineBreak(pos), !here.contains(.number),
               !here.isDisjoint(with: letters) || !kind(pos + 1).isDisjoint(with: letters) {
                // Letters, with at most one other character before them.
                var end = pos + 1
                while !kind(end).isDisjoint(with: letters) { end += 1 }
                return end
            }
            if here.contains(.number) {
                var end = pos + 1
                while end < pos + digits, kind(end).contains(.number) { end += 1 }
                return end
            }
            // Punctuation and symbols, with one space before them and line breaks after them.
            let others = letters.union([.number, .whitespace])
            let isSpace = byte(pos) == 0x20
            if (isSpace ? kind(pos + 1) : here).isDisjoint(with: others) {
                var end = isSpace ? pos + 1 : pos
                while !kind(end).isEmpty, kind(end).isDisjoint(with: others) { end += 1 }
                while isLineBreak(end) { end += 1 }
                return end
            }
            return spaces(at: pos)
        }

        /// The same for `tekken`. Its first pattern is, with `U` for letters and marks that are no ASCII small letter and
        /// `L` for those that are no ASCII capital:
        /// `[^\r\n\p{L}\p{N}]?U*L+|[^\r\n\p{L}\p{N}]?U+L*| ?[^\s\p{L}\p{N}]+[\r\n/]*|...`
        /// A second pattern, `\p{N}`, then takes the numbers the first one leaves over, each by itself.
        func tekkenWord(at pos: Int) -> Int {
            if kind(pos).contains(.number) { return pos + 1 }
            let prefixed = pos < count && !isLineBreak(pos) && kind(pos).isDisjoint(with: [.letter, .number])
            // As a regular expression tries them: each of the two with the character before the word first.
            if prefixed, let end = lowerEnding(at: pos + 1) { return end }
            if let end = lowerEnding(at: pos) { return end }
            if prefixed, isUpper(pos + 1) { return upperStarting(at: pos + 1) }
            if isUpper(pos) { return upperStarting(at: pos) }

            func isPunctuation(_ at: Int) -> Bool {
                at < count && kind(at).isDisjoint(with: [.letter, .number, .whitespace])
            }
            let first = byte(pos) == 0x20 ? pos + 1 : pos
            if isPunctuation(first) {
                var end = first
                while isPunctuation(end) { end += 1 }
                while isLineBreak(end) || byte(end) == UInt8(ascii: "/") { end += 1 }
                return end
            }
            return spaces(at: pos)
        }

        /// `U`: what may come before the last part of a `tekken` word.
        private func isUpper(_ at: Int) -> Bool {
            !kind(at).isDisjoint(with: .wordPart) && !(UInt8(ascii: "a")...UInt8(ascii: "z")).contains(byte(at))
        }

        /// `L`: what a `tekken` word may end in.
        private func isLower(_ at: Int) -> Bool {
            !kind(at).isDisjoint(with: .wordPart) && !(UInt8(ascii: "A")...UInt8(ascii: "Z")).contains(byte(at))
        }

        /// The end of `U*L+` from `start`, or nil. The first part gives characters back, the last one first, until the
        /// second finds one.
        private func lowerEnding(at start: Int) -> Int? {
            var split = start
            while isUpper(split) { split += 1 }
            while !isLower(split) {
                if split == start { return nil }
                split -= 1
            }
            var end = split + 1
            while isLower(end) { end += 1 }
            return end
        }

        /// The end of `U+L*` from `start`, which is a `U`.
        private func upperStarting(at start: Int) -> Int {
            var end = start
            while isUpper(end) { end += 1 }
            while isLower(end) { end += 1 }
            return end
        }

        /// `\s*[\r\n]+|\s+(?!\S)|\s+`, the same in every pattern.
        private func spaces(at pos: Int) -> Int {
            var length = 0
            var afterLineBreak = 0
            while kind(pos + length).contains(.whitespace) {
                if isLineBreak(pos + length) { afterLineBreak = pos + length + 1 }
                length += 1
            }
            if afterLineBreak > 0 { return afterLineBreak }
            // The last space stays for the word that follows.
            if length > 1, pos + length < count { return pos + length - 1 }
            return pos + max(length, 1)
        }

        /// The length of an English ending such as 's or 're that starts here, or 0.
        private func contraction(_ at: Int) -> Int {
            guard byte(at) == UInt8(ascii: "'"), at + 1 < count else { return 0 }
            // Setting this bit makes an ASCII capital small.
            switch byte(at + 1) | 0x20 {
            case UInt8(ascii: "s"), UInt8(ascii: "t"), UInt8(ascii: "m"), UInt8(ascii: "d"): return 2
            default: break
            }
            guard at + 2 < count else { return 0 }
            switch (byte(at + 1) | 0x20, byte(at + 2) | 0x20) {
            case (UInt8(ascii: "r"), UInt8(ascii: "e")), (UInt8(ascii: "v"), UInt8(ascii: "e")),
                 (UInt8(ascii: "l"), UInt8(ascii: "l")):
                return 3
            default: return 0
            }
        }
    }
}
