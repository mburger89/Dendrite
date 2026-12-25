import DendriteGGUF
import Foundation

public enum TokenizerError: Error, Equatable, Sendable, CustomStringConvertible {
    case unsupportedPreTokenizer(String)
    /// A list the tokenizer needs is missing or does not fit the others.
    case badVocabulary(String)

    public var description: String {
        switch self {
        case .unsupportedPreTokenizer(let name): "the pre-tokenizer \"\(name)\" is not supported, only \"qwen35\" is"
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

    public init(file: GGUFFile) throws {
        guard case .string(let pre) = file.metadata["tokenizer.ggml.pre"] else {
            throw TokenizerError.badVocabulary("tokenizer.ggml.pre is missing")
        }
        guard pre == "qwen35" else { throw TokenizerError.unsupportedPreTokenizer(pre) }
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

        // As llama.cpp's loader does: these end a reply, and are control tokens whatever the file says.
        let endNames: Set<String> = ["<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"]
        var ends: Set<Int32> = []
        if case .int(let id) = file.metadata["tokenizer.ggml.eos_token_id"], id >= 0, id < count { ends.insert(Int32(id)) }

        var blob: [UInt8] = []
        var starts = [0]
        starts.reserveCapacity(count + 1)
        var markers: [Marker] = []
        var symbols: [[UInt8]: Int32] = Dictionary(minimumCapacity: count)
        for (i, (text, type)) in zip(texts, types).enumerated() {
            let token = Int32(i)
            // 1 is an ordinary token, 2 unknown, 3 control, 4 user-defined, 5 unused.
            let isEnd = endNames.contains(text)
            if isEnd { ends.insert(token) }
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
    }

    /// `parsesSpecial` reads control markers such as `<|im_end|>` as their tokens. Markers the file calls user-defined,
    /// such as `<think>`, are always read as their tokens, as llama.cpp does.
    public func encode(_ text: String, parsesSpecial: Bool) -> [Int32] {
        var text = text
        return text.withUTF8 { bytes in
            var output: [Int32] = []
            var merger = Merger()
            for piece in partition(bytes, parsesSpecial: parsesSpecial) {
                switch piece {
                case .token(let token): output.append(token)
                case .text(let range):
                    let part = UnsafeBufferPointer(rebasing: bytes[range])
                    PreTokenizer.split(part) { word in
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
