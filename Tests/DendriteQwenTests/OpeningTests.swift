import DendriteGGUF
import DendriteModel
import DendriteSpeed
import DendriteTestSupport
import Foundation
import Testing
@testable import dendrite_proof

/// How the commands take a file: which kinds they refuse, which chat format they write and where the start token goes.
/// None of this touches the GPU: every refusal comes before it.
struct OpeningTests {
    /// A made-up file of one of the plain kinds, removed afterwards.
    private func withFile(_ kind: TinyLlama.Kind, _ body: (String) throws -> Void) throws {
        let url = try TinyLlama(kind, layers: 1, vocabulary: 4200).write()
        defer { try? FileManager.default.removeItem(at: url) }
        try body(url.path)
    }

    private func refusal(_ body: () throws -> Void) -> String {
        do {
            try body()
            return ""
        } catch {
            return "\(error)"
        }
    }

    private var fixtures: URL {
        URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appending(path: "Fixtures")
    }

    @Test(arguments: TinyLlama.Kind.allCases) func theCommandsForQwen35RefuseOtherFilesByName(_ kind: TinyLlama.Kind) throws {
        try withFile(kind) { path in
            let reference = fixtures.appending(path: "reference").path
            // `attention-layer` is not here: it takes its file from DENDRITE_MODEL only, and setting that in the test
            // process would turn on the tests that need a real model. It refuses through the same `requireQwen35`.
            let runs: [(String, () throws -> Void)] = [
                ("guesses", { try GuessRun.run(["--model", path, "--dir", reference]) }),
                ("guess-time", { try GuessTime.run(["--model", path]) }),
                ("rounds", { try Rounds.run(["--model", path]) }),
                ("layer", { try LayerTiming.run(["--model", path]) }),
                ("matmul", { try MatMulCommand.run(["--model", path]) }),
                ("quickhead", { try QuickHeadCommand.run(["--model", path, "--part", "time", "--states", "/nonexistent"]) }),
            ]
            for (name, run) in runs {
                let message = refusal(run)
                #expect(message.contains("\(name) is for Qwen3.5 and 3.8 files only, not for this \(kind.rawValue) file"),
                        "\(name): \(message)")
            }
        }
    }

    /// A folder without texts of its own takes those of `reference`, which were made for Qwen3.5: another file is refused
    /// before they are read.
    @Test func guessesRefuseBeforeTheyTakeTheReferenceFoldersTexts() throws {
        try withFile(.llama) { path in
            let message = refusal { try GuessRun.run(["--model", path, "--dir", "/nonexistent/reference-x"]) }
            #expect(message.contains("not for this llama file"), "\(message)")
        }
    }

    @Test(arguments: [TinyLlama.Kind.llama, .qwen2, .qwen3])
    func leavingOutTheQueryScaleNeedsAFileThatHasOne(_ kind: TinyLlama.Kind) throws {
        try withFile(kind) { path in
            let directory = fixtures.appending(path: "reference-llama8b-q4").path
            let message = refusal {
                try Compare.run(["--model", path, "--dir", directory, "--without-query-scale"])
            }
            #expect(message.contains("this \(kind.rawValue) file has no query scale"), "\(message)")
        }
        try withFile(.mistral3) { path in
            #expect(throws: Never.self) { try requireQueryScale(GGUFFile(url: URL(filePath: path))) }
        }
    }

    // MARK: - Chat formats and the start token

    /// Every printable character, the newline and the space, and `markers` as control tokens.
    private func tokenizer(_ markers: [String], pre: String = "llama-bpe") throws -> Tokenizer {
        let letters = (0x21...0x7E).map { String(UnicodeScalar(UInt8($0))) } + ["Ċ", "Ġ"]
        let tokens = ["<|begin_of_text|>"] + letters + markers
        let types = [Int32(3)] + Array(repeating: Int32(1), count: letters.count) + Array(repeating: Int32(3), count: markers.count)
        return try Tokenizer(file: openVocabulary(pre: pre, tokens: tokens, types: types, merges: [],
                                                  numbers: ["tokenizer.ggml.bos_token_id": 0]))
    }

    private let llamaMarkers = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
    private let qwenMarkers = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    private let mistralMarkers = ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]"]

    @Test func eachArchitectureHasItsChatFormat() throws {
        let cases: [(String, ChatFormat, [String])] = [
            ("llama", .llama31, llamaMarkers), ("mistral3", .mistral, mistralMarkers), ("qwen2", .qwen25, qwenMarkers),
            ("qwen3", .qwen3, qwenMarkers), ("qwen35", .qwen35, qwenMarkers),
        ]
        for (architecture, format, markers) in cases {
            #expect(try chatFormat(architecture: architecture, tokenizer: tokenizer(markers)) == format)
            let message = refusal { _ = try chatFormat(architecture: architecture, tokenizer: tokenizer(["<|x|>"])) }
            #expect(message.contains("this \(architecture) file's vocabulary has no token \(markers[0])"), "\(message)")
        }
        let unknown = refusal { _ = try chatFormat(architecture: "gemma3", tokenizer: tokenizer(llamaMarkers)) }
        #expect(unknown.contains("no chat format is known for a gemma3 file"), "\(unknown)")
    }

    @Test func aChatPromptBeginsWithTheStartTokenOnce() throws {
        let llama = try tokenizer(llamaMarkers)
        let tokens = try Write.tokens("hi", chat: true, think: nil, architecture: "llama", tokenizer: llama)
        #expect(tokens.first == 0)
        #expect(tokens.count { $0 == 0 } == 1)
        let expected = ReplyPrompt(kind: "", system: nil, user: "hi").chat(for: .llama31)
        #expect(tokens == llama.encode(expected, parsesSpecial: true, addsStart: true))
    }

    /// The same letters, the newline and the space, every format's markers, and pairs of newlines and spaces that
    /// merge: a turn's text that was split where the user's part begins would give other tokens.
    private func mergingTokenizer() throws -> Tokenizer {
        let letters = (0x21...0x7E).map { String(UnicodeScalar(UInt8($0))) } + ["Ċ", "Ġ"]
        let markers = llamaMarkers + qwenMarkers + mistralMarkers
        let tokens = ["<|begin_of_text|>"] + letters + markers + ["ĊĊ", "ĠĠ", "]Ġ", "rĊ"]
        let types = [Int32(3)] + Array(repeating: Int32(1), count: letters.count)
            + Array(repeating: Int32(3), count: markers.count) + Array(repeating: Int32(1), count: 4)
        return try Tokenizer(file: openVocabulary(pre: "llama-bpe", tokens: tokens, types: types,
                                                  merges: ["Ċ Ċ", "Ġ Ġ", "] Ġ", "r Ċ"],
                                                  numbers: ["tokenizer.ggml.bos_token_id": 0]))
    }

    private static let plainArchitectures = [("qwen3", ChatFormat.qwen3), ("qwen2", .qwen25), ("llama", .llama31),
                                             ("mistral3", .mistral)]

    @Test(arguments: plainArchitectures) func ordinaryTextGivesTheTokensOfTheWholeTurn(_ architecture: String,
                                                                                      _ format: ChatFormat) throws {
        let tokenizer = try mergingTokenizer()
        for message in ["hi", " hi ", "\nhi\n", "\n\n  hi  \n\n", "  ", "a\n", "r"] {
            let whole = try chatTokens(ReplyPrompt(kind: "", system: nil, user: message), format, tokenizer)
            #expect(try Write.tokens(message, chat: true, think: nil, architecture: architecture, tokenizer: tokenizer)
                    == whole, "\(message.debugDescription)")
        }
    }

    @Test(arguments: plainArchitectures) func aTypedMarkerStaysOrdinaryText(_ architecture: String,
                                                                            _ format: ChatFormat) throws {
        let tokenizer = try mergingTokenizer()
        let markers = ["<|begin_of_text|>"] + llamaMarkers + ["<|im_start|>", "<|im_end|>"] + mistralMarkers
        func count(_ tokens: [Int32]) -> [Int] {
            markers.map { marker in
                let id = tokenizer.encode(marker, parsesSpecial: true)[0]
                return tokens.count { $0 == id }
            }
        }
        let plain = try Write.tokens("x", chat: true, think: nil, architecture: architecture, tokenizer: tokenizer)
        let typed = try Write.tokens("x " + markers.joined(separator: " "), chat: true, think: nil,
                                     architecture: architecture, tokenizer: tokenizer)
        #expect(count(typed) == count(plain))
    }

    @Test func aRawPromptGetsTheStartTokenAndKeepsMarkersAsText() throws {
        let llama = try tokenizer(llamaMarkers)
        let tokens = try Write.tokens("<|eot_id|>", chat: false, think: nil, architecture: "llama", tokenizer: llama)
        #expect(tokens == [0] + llama.encode("<|eot_id|>", parsesSpecial: false))
        #expect(throws: ProofFailure.self) {
            try Write.tokens("", chat: false, think: nil, architecture: "llama", tokenizer: llama)
        }
        #expect(throws: ProofFailure.self) {
            try Write.tokens("", chat: true, think: nil, architecture: "llama", tokenizer: llama)
        }
    }

    @Test func aQwen35PromptIsTheSameAsBefore() throws {
        let qwen = try tokenizer(qwenMarkers, pre: "qwen35")
        #expect(try Write.tokens("hi", chat: false, think: nil, architecture: "qwen35", tokenizer: qwen)
                == qwen.encode("hi", parsesSpecial: false))
        for (think, given) in [(true, nil), (true, "yes"), (false, "no")] as [(Bool, String?)] {
            #expect(try Write.tokens("hi", chat: true, think: given, architecture: "qwen35", tokenizer: qwen)
                    == qwen.encodeChat("hi", think: think))
        }
    }

    @Test func thinkingIsAskedOfQwen35Only() throws {
        let qwen = try tokenizer(qwenMarkers, pre: "qwen2")
        #expect(throws: ProofFailure.self) {
            try Write.tokens("hi", chat: true, think: "yes", architecture: "qwen3", tokenizer: qwen)
        }
        // Qwen3's format closes the thinking itself, so asking for none is what happens.
        #expect(try Write.tokens("hi", chat: true, think: "no", architecture: "qwen3", tokenizer: qwen)
                == Write.tokens("hi", chat: true, think: nil, architecture: "qwen3", tokenizer: qwen))
    }

    // MARK: - guess-speed's options

    /// The files are read and the options checked before the model, which does not exist here.
    private func guessSpeedRefusal(_ options: [String]) -> String {
        refusal {
            try GuessSpeed.run(["--model", "/nonexistent", "--mode", "greedy", "--texts", "/nonexistent"] + options)
        }
    }

    @Test(arguments: ["guess", "plain", "four"]) func copyPromptsAreForTheCopyArmOnly(_ arm: String) {
        let message = guessSpeedRefusal(["--arm", arm, "--copy-prompts", "/nonexistent"])
        #expect(message.contains("--copy-prompts goes with --arm copy"), "\(message)")
    }

    @Test func aPromptsFileShorterThanTheArmsPromptsIsRefused() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "dendrite-copy-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let prompts = root.appending(path: "copy-prompts.json"), replies = root.appending(path: "copy-replies.json")
        try Data(#"{"prompts":[{"name":"one","user":"hi"}],"tuning":[]}"#.utf8).write(to: prompts)
        try Data(#"{"texts":[{"name":"one","promptTokens":[1],"written":[2]}]}"#.utf8).write(to: replies)
        let message = refusal {
            try GuessSpeed.run(["--model", "/nonexistent", "--mode", "greedy", "--arm", "copy",
                                "--texts", replies.path, "--copy-prompts", prompts.path])
        }
        #expect(message.contains("there is no prompt 1: the prompts are 0 to 0"), "\(message)")
    }

    // MARK: - Copying

    @Test func copyTakesOffPlannedOrAMatchAndAMost() throws {
        func copying(_ text: String?, _ architecture: String = "llama", _ guessing: Guessing = .off) throws -> Copying {
            try Write.copying(text, architecture: architecture, guessing: guessing)
        }
        #expect(try copying("off") == .off)
        #expect(try copying("planned") == .planned)
        #expect(try copying("6,15") == .fixed(match: 6, most: 15))
        #expect(try copying("1,0") == .fixed(match: 1, most: 0))
        for text in ["0,5", "6,64", "6,-1", "6", "6,15,1", ",5", "a,b", "on", ""] {
            #expect(throws: ProofFailure.self, "\(text)") { try copying(text) }
        }
        #expect(try copying(nil) == .planned)
        #expect(try copying(nil, "qwen35") == .off)
        #expect(try copying(nil, "llama", .planned) == .off)
        #expect(try copying("off", "qwen35", .planned) == .off)
        for text in ["planned", "6,15"] {
            #expect(throws: ProofFailure.self) { try copying(text, "qwen35", .planned) }
        }
    }

    @Test func guessSpeedCopiesInTheCopyAndPlainArmsOnly() throws {
        #expect(try GuessSpeed.copying(nil, arm: .copy, mode: .greedy) == .planned)
        #expect(try GuessSpeed.copying("6,15", arm: .copy, mode: .greedy) == .fixed(match: 6, most: 15))
        #expect(try GuessSpeed.copying(nil, arm: .plain, mode: .sampled) == .off)
        #expect(try GuessSpeed.copying("planned", arm: .plain, mode: .sampled) == .planned)
        #expect(try GuessSpeed.copying(nil, arm: .guess, mode: .greedy) == .off)
        for arm in [GuessArm.guess, .four] {
            #expect(throws: ProofFailure.self) { try GuessSpeed.copying("planned", arm: arm, mode: .greedy) }
        }
        #expect(throws: ProofFailure.self) { try GuessSpeed.copying(nil, arm: .copy, mode: .sampled) }
        #expect(CopySetting(.off).name == nil)
        #expect(CopySetting(.planned).name == "planned")
        #expect(CopySetting(.fixed(match: 6, most: 15)).name == "6,15")
    }
}
