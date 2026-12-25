/// Cuts text into the words that are merged into tokens, each on its own.
///
/// This is llama.cpp's scanner for the "qwen35" pre-tokenizer (`unicode_regex_split_custom_qwen35` in b13468), written
/// again in Swift. It stands for the file's pattern
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// but where the two disagree, the scanner is what the model is run with, so it is what is followed here.
/// The text is not normalised.
enum PreTokenizer {
    /// Calls `word` with the byte range of each word, in order. The words cover the whole text.
    static func split(_ text: UnsafeBufferPointer<UInt8>, _ word: (Range<Int>) -> Void) {
        // One entry for each character: what kind it is, the byte itself if it is ASCII, and where it starts.
        var kinds: [Kind] = []
        var ascii: [UInt8] = []
        var starts: [Int] = []
        kinds.reserveCapacity(text.count)
        ascii.reserveCapacity(text.count)
        starts.reserveCapacity(text.count + 1)
        var i = 0
        while i < text.count {
            let lead = text[i]
            starts.append(i)
            if lead < 0x80 {
                kinds.append(Kind.ascii[Int(lead)])
                ascii.append(lead)
                i += 1
                continue
            }
            // The text comes from a Swift string, so it is UTF-8. The limits only keep a cut-off end inside the buffer.
            let length = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2
            var value = UInt32(lead) & (0x7F >> length)
            for j in (i + 1)..<min(i + length, text.count) { value = value << 6 | UInt32(text[j] & 0x3F) }
            kinds.append(Kind(Unicode.Scalar(value) ?? "\u{FFFD}"))
            ascii.append(0xFF)
            i += length
        }
        let end = kinds.count
        starts.append(text.count)

        // Past the end there is nothing: no kind and no character.
        func kind(_ at: Int) -> Kind { at < end ? kinds[at] : [] }
        func byte(_ at: Int) -> UInt8 { at < end ? ascii[at] : 0 }
        func isLineBreak(_ at: Int) -> Bool { byte(at) == 0x0D || byte(at) == 0x0A }
        /// The length of an English ending such as 's or 're that starts here, or 0.
        func contraction(_ at: Int) -> Int {
            guard byte(at) == UInt8(ascii: "'"), at + 1 < end else { return 0 }
            // Setting this bit makes an ASCII capital small.
            switch byte(at + 1) | 0x20 {
            case UInt8(ascii: "s"), UInt8(ascii: "t"), UInt8(ascii: "m"), UInt8(ascii: "d"): return 2
            default: break
            }
            guard at + 2 < end else { return 0 }
            switch (byte(at + 1) | 0x20, byte(at + 2) | 0x20) {
            case (UInt8(ascii: "r"), UInt8(ascii: "e")), (UInt8(ascii: "v"), UInt8(ascii: "e")),
                 (UInt8(ascii: "l"), UInt8(ascii: "l")):
                return 3
            default: return 0
            }
        }

        var pos = 0
        while pos < end {
            let start = pos
            let here = kinds[pos]
            let ending = contraction(pos)
            let isSpace = byte(pos) == 0x20
            let first = isSpace ? kind(pos + 1) : here
            if ending > 0 {
                pos += ending
            } else if !isLineBreak(pos), !here.contains(.number),
                      !here.isDisjoint(with: .wordPart) || !kind(pos + 1).isDisjoint(with: .wordPart) {
                // Letters and marks, with at most one other character before them.
                pos += 1
                while !kind(pos).isDisjoint(with: .wordPart) { pos += 1 }
            } else if here.contains(.number) {
                pos += 1
            } else if first.isDisjoint(with: .notPunctuation) {
                // Punctuation and symbols, with one space before them and line breaks after them.
                if isSpace { pos += 1 }
                while !kind(pos).isEmpty, kind(pos).isDisjoint(with: .notPunctuation) { pos += 1 }
                while isLineBreak(pos) { pos += 1 }
            } else {
                var count = 0
                var afterLineBreak = 0
                while kind(pos + count).contains(.whitespace) {
                    if isLineBreak(pos + count) { afterLineBreak = pos + count + 1 }
                    count += 1
                }
                if afterLineBreak > 0 {
                    pos = afterLineBreak
                } else if count > 1, pos + count < end {
                    // The last space stays for the word that follows.
                    pos += count - 1
                } else {
                    pos += max(count, 1)
                }
            }
            word(starts[start]..<starts[pos])
        }
    }

    /// The Unicode classes the pattern names.
    struct Kind: OptionSet {
        let rawValue: UInt8
        static let letter = Kind(rawValue: 1)
        static let mark = Kind(rawValue: 2)
        static let number = Kind(rawValue: 4)
        static let whitespace = Kind(rawValue: 8)
        /// Every character that exists, so that only the end of the text has no kind.
        static let present = Kind(rawValue: 16)
        static let wordPart: Kind = [.letter, .mark]
        static let notPunctuation: Kind = [.letter, .mark, .number, .whitespace]

        static let ascii: [Kind] = (0..<128).map { Kind(Unicode.Scalar(UInt8($0))) }

        init(rawValue: UInt8) { self.rawValue = rawValue }

        init(_ scalar: Unicode.Scalar) {
            let properties = scalar.properties
            var kind = Kind.present
            if properties.isWhitespace { kind.insert(.whitespace) }
            // llama.cpp's tables are those of Unicode 15.1, so a character added later has no class there.
            if let age = properties.age, age.major < 15 || (age.major == 15 && age.minor <= 1) {
                switch properties.generalCategory {
                case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                    kind.insert(.letter)
                case .nonspacingMark, .spacingMark, .enclosingMark: kind.insert(.mark)
                case .decimalNumber, .letterNumber, .otherNumber: kind.insert(.number)
                default: break
                }
            }
            self = kind
        }
    }
}
