import DendriteGGUF
import Foundation
import Testing
import DendriteModel

private let modelPath = ProcessInfo.processInfo.environment["DENDRITE_MODEL"]

/// What llama.cpp made of the texts, written by `dendrite-check tokenize`.
private struct LlamaTokens: Decodable {
    struct Entry: Decodable {
        let plain: [Int32]
        let parsed: [Int32]?
    }
    let count: Int
    let endOfText: [Int32]
    let startToken: Int32?
    /// The first text with what llama.cpp puts around it.
    let added: [Int32]
    let texts: [Entry]
}

private func fixture<T: Decodable>(_ name: String, as type: T.Type) throws -> T {
    let url = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../Fixtures/\(name)")
    return try JSONDecoder().decode(type, from: Data(contentsOf: url))
}

private func texts() throws -> [String] { try fixture("tokenizer-texts.json", as: [String].self) }

/// llama.cpp's answers for the vocabulary at hand. Two vocabularies are split the `qwen2` way, told apart by their size.
private func llamaTokens(for tokenizer: Tokenizer) throws -> LlamaTokens {
    let names: [String] = switch tokenizer.splitting {
    case .qwen35: ["tokenizer-tokens"]
    case .qwen2: ["tokenizer-tokens-qwen2", "tokenizer-tokens-qwen2-qwen3"]
    case .llamaBPE, .tekken: ["tokenizer-tokens-\(tokenizer.splitting.rawValue)"]
    }
    let all = try names.map { try fixture("\($0).json", as: LlamaTokens.self) }
    return try #require(all.first { $0.count == tokenizer.count }, "no fixture for a vocabulary of this size")
}

/// Read once: building the tables takes a moment.
private let real = Result { () throws -> Tokenizer in
    try Tokenizer(file: GGUFFile(url: URL(filePath: modelPath ?? "")))
}

/// Some tests name token numbers that only the Qwen3.5 vocabulary has.
private let isQwen35 = modelPath != nil && (try? real.get().splitting) == .qwen35

@Suite(.enabled(if: modelPath != nil, "DENDRITE_MODEL is not set"))
struct TokenizerTests {
    @Test func sameTokensAsLlama() throws {
        let tokenizer = try real.get()
        let reference = try llamaTokens(for: tokenizer)
        let texts = try texts()
        #expect(tokenizer.count == reference.count)
        #expect(tokenizer.endOfText == Set(reference.endOfText))
        #expect(tokenizer.startToken == reference.startToken)
        #expect(tokenizer.encode(texts[0], parsesSpecial: true, addsStart: true) == reference.added)
        #expect(texts.count == reference.texts.count)
        for (text, expected) in zip(texts, reference.texts) {
            #expect(tokenizer.encode(text, parsesSpecial: false) == expected.plain, "\(text.debugDescription)")
            #expect(tokenizer.encode(text, parsesSpecial: true) == expected.parsed ?? expected.plain, "\(text.debugDescription)")
        }
    }

    @Test func bytesRoundTrip() throws {
        let tokenizer = try real.get()
        for text in try texts() {
            for parsesSpecial in [false, true] {
                let joined = tokenizer.encode(text, parsesSpecial: parsesSpecial).flatMap { tokenizer.bytes(of: $0) }
                #expect(joined == Array(text.utf8), "\(text.debugDescription)")
            }
        }
    }

    @Test(.enabled(if: isQwen35, "needs the Qwen3.5 vocabulary"))
    func specialMarkersStayTextUnlessParsed() throws {
        let tokenizer = try real.get()
        let start: Int32 = 248045, end: Int32 = 248046, think: Int32 = 248068
        let text = "<|im_start|>hi<|im_end|>"
        let plain = tokenizer.encode(text, parsesSpecial: false)
        #expect(!plain.contains(start) && !plain.contains(end))
        let parsed = tokenizer.encode(text, parsesSpecial: true)
        #expect(parsed.first == start && parsed.last == end && parsed.count == 3)
        // Markers the file calls user-defined are part of the text's own language and are always one token.
        #expect(tokenizer.encode("<think>", parsesSpecial: false) == [think])
    }

    /// A Swift string cannot hold broken UTF-8, so what a caller can pass is the repaired text; a token can still end
    /// inside a character, and any number can be asked for.
    @Test func invalidUTF8DoesNotCrash() throws {
        let tokenizer = try real.get()
        let broken: [[UInt8]] = [[0x80], [0xC3], [0xE2, 0x82], [0xF0, 0x9F, 0x98], [0xED, 0xA0, 0x80], [0xFF, 0xFE, 0x41],
                                 [0x61, 0xC0, 0xAF, 0x62]]
        for bytes in broken {
            let text = String(decoding: bytes, as: UTF8.self)
            let joined = tokenizer.encode(text, parsesSpecial: true).flatMap { tokenizer.bytes(of: $0) }
            #expect(joined == Array(text.utf8))
        }
        // A lone half of a surrogate pair, as text from elsewhere can have.
        let lone = NSString(characters: [0x61, 0xD800, 0x62], length: 3) as String
        #expect(!tokenizer.encode(lone, parsesSpecial: false).isEmpty)
        // Some emoji take several tokens, each a part of the character.
        if isQwen35 { #expect(tokenizer.encode("\u{1FAE8}\u{10FFFD}", parsesSpecial: false).count > 2) }
        #expect(tokenizer.bytes(of: -1).isEmpty)
        #expect(tokenizer.bytes(of: Int32(tokenizer.count)).isEmpty)
        #expect(tokenizer.bytes(of: .max).isEmpty)
    }

    /// A speed, so only asked for in a release build under the timing lock.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["DENDRITE_SPEED"] != nil, "DENDRITE_SPEED is not set"))
    func oneMegabyteInUnderASecond() throws {
        let clock = ContinuousClock()
        var loaded: Tokenizer?
        let load = try clock.measure { loaded = try Tokenizer(file: GGUFFile(url: URL(filePath: modelPath ?? ""))) }
        let tokenizer = try #require(loaded)
        // The made-up texts over and over; and one word of a megabyte, the worst the merging can be given.
        let mixed = try texts().joined(separator: "\n")
        let cases = [("mixed", String(repeating: mixed, count: 1_000_000 / mixed.utf8.count + 1)),
                     ("one word", String(repeating: "abcdefgh", count: 125_000))]
        for (name, text) in cases {
            var count = 0
            let times = (0..<5).map { _ in clock.measure { count = tokenizer.encode(text, parsesSpecial: true).count } }.sorted()
            print("\(name): \(text.utf8.count) bytes, \(count) tokens, median \(times[2]), from \(times[0]) to \(times[4])")
            #expect(times[2] < .seconds(1))
        }
        print("loading the tokenizer: \(load)")
    }
}
