import DendriteQwen
import LlamaCopying

/// llama.cpp's ways of copying from earlier text, each with its lengths: its own `--spec-type ngram-*`, compiled from
/// its source files (the `LlamaCopying` target), and driven by our writing loop as a `CopySource`.
enum CopyingMethod: Equatable, Sendable {
    /// ngram-simple: the last earlier place of the last `match` tokens, and up to `most` tokens after it.
    case simple(match: Int, most: Int)
    /// ngram-map-k: as `simple`, from a map of keys, and a key's next draft is only as long as what its last one got
    /// right. llama.cpp counts `hits` for `map-k4v` only.
    case mapKey(match: Int, most: Int, hits: Int)
    /// ngram-map-k4v: up to four continuations a key, drafted only when one of them stands out.
    case mapKey4(match: Int, most: Int, hits: Int)
    /// ngram-mod: the next token after each run of `match`, at most `most` of them, none if fewer than `least`.
    case mod(match: Int, most: Int, least: Int)

    /// `simple`, `map-k`, `map-k4v` or `mod` for llama.cpp's defaults; or with the lengths after colons:
    /// `simple:MATCH:MOST`, `map-k:MATCH:MOST[:HITS]`, `map-k4v:MATCH:MOST[:HITS]`, `mod:MATCH:MOST:LEAST`.
    init(_ text: String) throws {
        let parts = text.split(separator: ":", omittingEmptySubsequences: false).map(String.init)
        let numbers = parts.dropFirst().compactMap { Int($0) }
        let wrong = CheckError("copying is simple[:MATCH:MOST], map-k or map-k4v[:MATCH:MOST[:HITS]] or "
            + "mod[:MATCH:MOST:LEAST], not '\(text)'")
        // llama.cpp holds these in 16 bits.
        guard numbers.count == parts.count - 1, numbers.allSatisfy({ (1...Int(UInt16.max)).contains($0) }) else {
            throw wrong
        }
        switch (parts.first, numbers.count) {
        case ("simple", 0): self = .simple(match: 12, most: 48)
        case ("simple", 2): self = .simple(match: numbers[0], most: numbers[1])
        case ("map-k", 0): self = .mapKey(match: 12, most: 48, hits: 1)
        case ("map-k", 2), ("map-k", 3):
            self = .mapKey(match: numbers[0], most: numbers[1], hits: numbers.count == 3 ? numbers[2] : 1)
        case ("map-k4v", 0): self = .mapKey4(match: 12, most: 48, hits: 1)
        case ("map-k4v", 2), ("map-k4v", 3):
            self = .mapKey4(match: numbers[0], most: numbers[1], hits: numbers.count == 3 ? numbers[2] : 1)
        case ("mod", 0): self = .mod(match: 24, most: 64, least: 48)
        // A least above the most would drop every draft but a full one, and then cut nothing: not a setting.
        case ("mod", 3) where numbers[2] <= numbers[1]:
            self = .mod(match: numbers[0], most: numbers[1], least: numbers[2])
        default: throw wrong
        }
    }

    var name: String {
        switch self {
        case .simple(let match, let most): "simple:\(match):\(most)"
        case .mapKey(let match, let most, let hits): "map-k:\(match):\(most):\(hits)"
        case .mapKey4(let match, let most, let hits): "map-k4v:\(match):\(most):\(hits)"
        case .mod(let match, let most, let least): "mod:\(match):\(most):\(least)"
        }
    }

    /// A source of its own, for one reply after the other; each begins with nothing learnt.
    func source() -> any CopySource { LlamaCopies(self) }
}

private final class LlamaCopies: CopySource {
    private let copying: OpaquePointer

    init(_ method: CopyingMethod) {
        copying = switch method {
        case .simple(let match, let most): llama_copying_simple(UInt16(match), UInt16(most))
        case .mapKey(let match, let most, let hits):
            llama_copying_map(UInt16(match), UInt16(most), true, UInt16(hits))
        case .mapKey4(let match, let most, let hits):
            llama_copying_map(UInt16(match), UInt16(most), false, UInt16(hits))
        case .mod(let match, let most, let least): llama_copying_mod(Int32(match), Int32(most), Int32(least))
        }
    }

    deinit { llama_copying_free(copying) }

    func begin(_ prompt: [Int32]) {
        llama_copying_begin(copying, prompt, prompt.count)
    }

    func guesses(after text: [Int32], limit: Int) -> [Int32] {
        [Int32](unsafeUninitializedCapacity: limit) { draft, count in
            count = llama_copying_draft(copying, text, text.count, draft.baseAddress, limit)
        }
    }

    func record(guessed: Int, kept: Int) {
        llama_copying_accept(copying, UInt16(kept))
    }
}
