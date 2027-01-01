import DendriteGGUF
import Foundation

public enum TokenizerError: Error, Equatable, Sendable, CustomStringConvertible {
    case unsupportedPreTokenizer(String)
    /// A list the tokenizer needs is missing or does not fit the others.
    case badVocabulary(String)

    public var description: String {
        switch self {
        case .unsupportedPreTokenizer(let name):
            "the pre-tokenizer \"\(name)\" is not supported, only "
                + Splitting.allCases.map { "\"\($0.rawValue)\"" }.joined(separator: ", ")
        case .badVocabulary(let what): "the file's vocabulary cannot be used: \(what)"
        }
    }
}

/// Turns text into tokens and back, the way llama.cpp does for the same file.
///
/// Byte-level BPE: the text is cut into words, and in each word neighbouring pieces are joined in the order of the
/// file's list of merges. Everything is copied out of the file, which is not needed afterwards.
public struct Tokenizer: Sendable {
    public let count: Int
    /// The tokens that end a reply.
    public let endOfText: Set<Int32>
    /// The control and unknown tokens, those that end a reply among them.
    package let controlTokens: Set<Int32>
    /// The tokens the file calls user-defined, none that ends a reply.
    package let userDefinedTokens: Set<Int32>
    /// How the text is cut into words.
    public let splitting: Splitting
    /// The token a text starts with when `encode` is asked to add it; nil where the file's model wants none.
    public let startToken: Int32?

    /// A token that is found in the text before it is cut into words.
    private struct Marker: Sendable {
        let token: Int32
        /// Stays ordinary text unless the caller asks for markers to be read.
        let isControl: Bool
        let bytes: [UInt8]
    }
    private struct Merge: Sendable {
        let rank: Int32
        let result: Int32
    }

    /// Every token's bytes end to end; token i lies from `starts[i]` to `starts[i + 1]`.
    private let blob: [UInt8]
    private let starts: [Int]
    /// The longest first, so that a marker inside a longer one does not split it.
    private let markers: [Marker]
    /// The symbol each byte starts as.
    private let byteSymbols: [Int32]
    /// Keyed by the two symbols. A symbol below `count` is that token; one above has no token of its own.
    private let merges: [UInt64: Merge]
    /// The bytes of the symbols from `count` on.
    private let untokened: [[UInt8]]
    /// Every symbol by its bytes, where a word that is a token is taken whole; else empty.
    private let wholeWords: [[UInt8]: Int32]

    public init(file: GGUFFile) throws { try self.init(file: file, takesWholeWords: true) }

    /// `takesWholeWords` false leaves the table of whole words out, so that its cost in time and memory can be
    /// measured. Such a tokenizer merges every word, and so differs from llama.cpp for `llama-bpe` and `tekken`.
    package init(file: GGUFFile, takesWholeWords: Bool) throws {
        let splitting = try Self.splitting(of: file)
        self.splitting = splitting
        let texts = try Self.strings("tokenizer.ggml.tokens", in: file)
        let types = try Self.integers("tokenizer.ggml.token_type", in: file)
        let pairs = try Self.strings("tokenizer.ggml.merges", in: file)
        guard types.count == texts.count, texts.count < Int32.max / 2 else {
            throw TokenizerError.badVocabulary("the tokens and their types differ in number")
        }
        count = texts.count

        // The file writes each byte as a printable character, as GPT-2 did.
        let byteOf = Self.byteOfCharacter()
        func decoded(_ text: Substring.UnicodeScalarView) -> [UInt8]? {
            var bytes: [UInt8] = []
            bytes.reserveCapacity(text.count)
            for scalar in text {
                guard scalar.value < byteOf.count, byteOf[Int(scalar.value)] >= 0 else { return nil }
                bytes.append(UInt8(byteOf[Int(scalar.value)]))
            }
            return bytes
        }

        startToken = try Self.startToken(in: file, splitting: splitting, count: texts.count)
        // As llama.cpp's loader does: these end a reply, and are control tokens whatever the file says.
        var endNames: Set<String> = ["<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
                                     "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "</s>", "<EOT>", "[EOT]", "[EOS]"]
        // A padding token stands in for a filling token that the file neither names nor spells the usual way.
        if file.metadata["tokenizer.ggml.fim_pad_token_id"] == nil, !texts.contains("<|fim_pad|>"),
           let padding = ["<PAD>", "[PAD]"].first(where: { texts.contains($0) }) {
            endNames.insert(padding)
        }
        var ends: Set<Int32> = []
        for key in ["eos", "eot", "eom", "fim_pad", "fim_rep", "fim_sep"] {
            if case .int(let id) = file.metadata["tokenizer.ggml.\(key)_token_id"], id >= 0, id < count {
                ends.insert(Int32(id))
            }
        }

        var blob: [UInt8] = []
        var starts = [0]
        starts.reserveCapacity(count + 1)
        var markers: [Marker] = []
        var controls = ends, userDefined: Set<Int32> = []
        var symbols: [[UInt8]: Int32] = Dictionary(minimumCapacity: count)
        for (i, (text, type)) in zip(texts, types).enumerated() {
            let token = Int32(i)
            // 1 is an ordinary token, 2 unknown, 3 control, 4 user-defined, 5 unused.
            let isEnd = endNames.contains(text)
            if isEnd { ends.insert(token) }
            if type == 2 || type == 3 || ends.contains(token) {
                controls.insert(token)
            } else if type == 4 {
                userDefined.insert(token)
            }
            let spelled = decoded(Substring(text).unicodeScalars)
            // Ordinary tokens stand for the bytes they spell; the others for their own text.
            let literal = type == 1 && !isEnd ? spelled ?? Array(text.utf8) : Array(text.utf8)
            blob += literal
            starts.append(blob.count)
            if (type == 2 || type == 3 || type == 4 || isEnd), !text.isEmpty {
                markers.append(Marker(token: token, isControl: type != 4 || isEnd, bytes: literal))
            }
            // Merging looks every token up by its spelling, whatever its type.
            if let spelled { symbols[spelled] = token }
        }
        self.blob = blob
        self.starts = starts
        endOfText = ends
        controlTokens = controls
        userDefinedTokens = userDefined
        self.markers = markers.sorted { $0.bytes.count > $1.bytes.count }

        var untokened: [[UInt8]] = []
        func symbol(_ bytes: [UInt8]) -> Int32 {
            if let known = symbols[bytes] { return known }
            let new = Int32(texts.count + untokened.count)
            untokened.append(bytes)
            symbols[bytes] = new
            return new
        }
        byteSymbols = (0...255).map { symbol([UInt8($0)]) }
        var merges: [UInt64: Merge] = Dictionary(minimumCapacity: pairs.count)
        for (rank, pair) in pairs.enumerated() {
            guard let space = pair.unicodeScalars.firstIndex(of: " "),
                  let left = decoded(pair[..<space].unicodeScalars),
                  let right = decoded(pair[pair.unicodeScalars.index(after: space)...].unicodeScalars),
                  !left.isEmpty, !right.isEmpty else { continue }
            let key = Self.key(symbol(left), symbol(right))
            if merges[key] == nil { merges[key] = Merge(rank: Int32(clamping: rank), result: symbol(left + right)) }
        }
        self.merges = merges
        self.untokened = untokened
        wholeWords = splitting.mergesWholeWords || !takesWholeWords ? [:] : symbols
    }

    /// llama.cpp's rule: the splitting decides, and the file's setting overrides it.
    private static func startToken(in file: GGUFFile, splitting: Splitting, count: Int) throws -> Int32? {
        var adds = splitting == .llamaBPE || splitting == .tekken
        if case .bool(let setting) = file.metadata["tokenizer.ggml.add_bos_token"] { adds = setting }
        guard adds else { return nil }
        guard case .int(let id) = file.metadata["tokenizer.ggml.bos_token_id"], id >= 0, id < count else {
            throw TokenizerError.badVocabulary("texts start with a start token, but tokenizer.ggml.bos_token_id names none")
        }
        return Int32(id)
    }

    /// What can be said of a file's tokenizer without building it: the way it splits text is one we know, it appends no
    /// end token, and it has as many tokens as the model scores.
    package static func checkKind(_ file: GGUFFile, tokens: Int) throws {
        _ = try splitting(of: file)
        let key = "tokenizer.ggml.tokens"
        let found: Int
        if case .array(let values) = file.metadata[key] {
            found = values.count
        } else if let list = file.longArrays[key] {
            found = list.count
        } else {
            throw TokenizerError.badVocabulary("\(key) is missing")
        }
        guard found == tokens else {
            throw TokenizerError.badVocabulary("the tokenizer has \(found) tokens, the model \(tokens)")
        }
    }

    private static func splitting(of file: GGUFFile) throws -> Splitting {
        guard case .string(let pre) = file.metadata["tokenizer.ggml.pre"] else {
            throw TokenizerError.badVocabulary("tokenizer.ggml.pre is missing")
        }
        guard let splitting = Splitting(rawValue: pre) else { throw TokenizerError.unsupportedPreTokenizer(pre) }
        // llama.cpp would then put the end token after every text, which `encode` does not do.
        if case .bool(true) = file.metadata["tokenizer.ggml.add_eos_token"] {
            throw ModelError.unsupportedSetting(key: "tokenizer.ggml.add_eos_token", found: "true")
        }
        return splitting
    }

    /// `parsesSpecial` reads control markers such as `<|im_end|>` as their tokens. Markers the file calls user-defined,
    /// such as `<think>`, are always read as their tokens, as llama.cpp does. `addsStart` puts the start token first,
    /// where there is one, as llama.cpp does when asked to add the special tokens: Llama and Devstral files want it at
    /// the start of a conversation, and Qwen files have none. A file for which llama.cpp would then also append the end
    /// token is refused when it is opened.
    public func encode(_ text: String, parsesSpecial: Bool, addsStart: Bool = false) -> [Int32] {
        var text = text
        return text.withUTF8 { bytes in
            var output: [Int32] = []
            if addsStart, let startToken { output.append(startToken) }
            var merger = Merger()
            for piece in partition(bytes, parsesSpecial: parsesSpecial) {
                switch piece {
                case .token(let token): output.append(token)
                case .text(let range):
                    let part = UnsafeBufferPointer(rebasing: bytes[range])
                    PreTokenizer.split(part, splitting) { word in
                        merge(UnsafeBufferPointer(rebasing: part[word]), with: &merger, into: &output)
                    }
                }
            }
            return output
        }
    }

    /// The bytes a token stands for; a token can end inside a character. None for a number that is no token.
    public func bytes(of token: Int32) -> [UInt8] {
        guard token >= 0, token < count else { return [] }
        return Array(blob[starts[Int(token)]..<starts[Int(token) + 1]])
    }

    // MARK: - Markers

    private enum Piece {
        case text(Range<Int>)
        case token(Int32)
    }

    private func partition(_ text: UnsafeBufferPointer<UInt8>, parsesSpecial: Bool) -> [Piece] {
        guard let base = text.baseAddress, !text.isEmpty else { return [] }
        var pieces = [Piece.text(0..<text.count)]
        for marker in markers where parsesSpecial || !marker.isControl {
            // Most markers are nowhere in most texts.
            guard memmem(base, text.count, marker.bytes, marker.bytes.count) != nil else { continue }
            var next: [Piece] = []
            for piece in pieces {
                guard case .text(var range) = piece else {
                    next.append(piece)
                    continue
                }
                while let found = memmem(base + range.lowerBound, range.count, marker.bytes, marker.bytes.count) {
                    let start = UnsafeRawPointer(base).distance(to: UnsafeRawPointer(found))
                    if start > range.lowerBound { next.append(.text(range.lowerBound..<start)) }
                    next.append(.token(marker.token))
                    range = (start + marker.bytes.count)..<range.upperBound
                }
                if !range.isEmpty { next.append(.text(range)) }
            }
            pieces = next
        }
        return pieces
    }

    // MARK: - Merging

    /// Two neighbouring symbols that the list of merges joins. The smallest rank goes first, then the leftmost.
    private struct Candidate {
        let rank: Int32
        let left: Int
        let right: Int
        let length: Int
        let result: Int32

        func goesBefore(_ other: Candidate) -> Bool { (rank, left) < (other.rank, other.left) }
    }

    private struct Symbol {
        var id: Int32
        /// In bytes; 0 once it has been joined to the one before it.
        var length: Int
        var previous: Int
        var next: Int
    }

    /// The working memory of one word, kept from word to word.
    private struct Merger {
        var symbols: [Symbol] = []
        /// A binary heap with the next merge first.
        var heap: [Candidate] = []

        mutating func push(_ candidate: Candidate) {
            var i = heap.count
            heap.append(candidate)
            while i > 0 {
                let parent = (i - 1) / 2
                if !candidate.goesBefore(heap[parent]) { break }
                heap[i] = heap[parent]
                i = parent
            }
            heap[i] = candidate
        }

        mutating func pop() -> Candidate? {
            guard let last = heap.popLast() else { return nil }
            guard let top = heap.first else { return last }
            var i = 0
            while true {
                var child = 2 * i + 1
                if child >= heap.count { break }
                if child + 1 < heap.count, heap[child + 1].goesBefore(heap[child]) { child += 1 }
                if !heap[child].goesBefore(last) { break }
                heap[i] = heap[child]
                i = child
            }
            heap[i] = last
            return top
        }
    }

    private static func key(_ left: Int32, _ right: Int32) -> UInt64 {
        UInt64(UInt32(bitPattern: left)) << 32 | UInt64(UInt32(bitPattern: right))
    }

    /// Looks whether the symbols at these two places can be joined, and if so notes it.
    private func consider(_ left: Int, _ right: Int, in merger: inout Merger) {
        guard left >= 0, right >= 0 else { return }
        let a = merger.symbols[left], b = merger.symbols[right]
        guard let merge = merges[Self.key(a.id, b.id)] else { return }
        merger.push(Candidate(rank: merge.rank, left: left, right: right, length: a.length + b.length, result: merge.result))
    }

    private func merge(_ word: UnsafeBufferPointer<UInt8>, with merger: inout Merger, into output: inout [Int32]) {
        // Bytes that only a middle step of merging spells have no token: they are numbered from `count` on.
        if !wholeWords.isEmpty, let token = wholeWords[Array(word)], token < count {
            output.append(token)
            return
        }
        merger.symbols.removeAll(keepingCapacity: true)
        merger.heap.removeAll(keepingCapacity: true)
        for (i, byte) in word.enumerated() {
            merger.symbols.append(Symbol(id: byteSymbols[Int(byte)], length: 1, previous: i - 1,
                                         next: i + 1 < word.count ? i + 1 : -1))
        }
        for i in 1..<max(word.count, 1) { consider(i - 1, i, in: &merger) }
        while let candidate = merger.pop() {
            let left = merger.symbols[candidate.left], right = merger.symbols[candidate.right]
            // One of them has grown or gone since this was noted.
            guard left.length > 0, right.length > 0, left.length + right.length == candidate.length else { continue }
            merger.symbols[candidate.left] = Symbol(id: candidate.result, length: candidate.length,
                                                    previous: left.previous, next: right.next)
            merger.symbols[candidate.right].length = 0
            if right.next >= 0 { merger.symbols[right.next].previous = candidate.left }
            consider(left.previous, candidate.left, in: &merger)
            consider(candidate.left, right.next, in: &merger)
        }
        var i = word.isEmpty ? -1 : 0
        while i >= 0 {
            let symbol = merger.symbols[i]
            if symbol.id < count {
                output.append(symbol.id)
            } else {
                // No token for what was merged: its bytes one by one, leaving out any the file has no token for.
                for byte in untokened[Int(symbol.id) - count] where byteSymbols[Int(byte)] < count {
                    output.append(byteSymbols[Int(byte)])
                }
            }
            i = symbol.next
        }
    }

    // MARK: - Reading the lists

    /// The byte each character of the file's spelling stands for, or -1.
    private static func byteOfCharacter() -> [Int16] {
        var table = [Int16](repeating: -1, count: 0x144)
        var next = 0x100
        for byte in 0...255 {
            // Printable bytes are written as themselves, the rest as the characters from U+0100 on.
            if (0x21...0x7E).contains(byte) || (0xA1...0xAC).contains(byte) || (0xAE...0xFF).contains(byte) {
                table[byte] = Int16(byte)
            } else {
                table[next] = Int16(byte)
                next += 1
            }
        }
        return table
    }

    /// A list of strings. A short one is among the metadata; a long one is still in the file.
    private static func strings(_ key: String, in file: GGUFFile) throws -> [String] {
        if case .array(let values) = file.metadata[key] {
            return try values.map { value in
                guard case .string(let text) = value else { throw TokenizerError.badVocabulary("\(key) is not text") }
                return text
            }
        }
        guard let list = file.longArrays[key], list.elementType == .string else {
            throw TokenizerError.badVocabulary("\(key) is missing")
        }
        defer { withExtendedLifetime(file) {} }
        // The header's reader has checked that every length stays inside the file.
        var position = file.mappingBase + list.offset
        return (0..<list.count).map { _ in
            let length = Int(UInt64(littleEndian: position.loadUnaligned(as: UInt64.self)))
            let bytes = UnsafeRawBufferPointer(start: position + 8, count: length)
            position += 8 + length
            // Text that is not UTF-8 is repaired rather than refused.
            return String(decoding: bytes, as: UTF8.self)
        }
    }

    private static func integers(_ key: String, in file: GGUFFile) throws -> [Int] {
        if case .array(let values) = file.metadata[key] {
            return try values.map { value in
                guard case .int(let number) = value else { throw TokenizerError.badVocabulary("\(key) is not numbers") }
                return number
            }
        }
        guard let list = file.longArrays[key], list.elementType == .int32 else {
            throw TokenizerError.badVocabulary("\(key) is missing")
        }
        defer { withExtendedLifetime(file) {} }
        let base = file.mappingBase + list.offset
        return (0..<list.count).map { Int(Int32(littleEndian: base.loadUnaligned(fromByteOffset: $0 * 4, as: Int32.self))) }
    }
}
