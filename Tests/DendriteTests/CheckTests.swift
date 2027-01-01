@testable import Dendrite
import DendriteGGUF
import DendriteMetal
import DendriteModel
import DendriteOps
@testable import DendriteLlama
@testable import DendriteQwen
import DendriteTestSupport
import Foundation
import Metal
import Testing

private let accelerated = (try? GPU())?.hasAccelerators == true

private let qwen = TinyModel(seed: 5).withVocabulary()
private let guessingQwen = TinyModel(seed: 6, guessing: true).withVocabulary()
private let llama = TinyLlama(.llama).withVocabulary()

private func chosen(_ context: Int = 100, guesses: Bool = true, slots: Int = 2) -> DendriteOptions {
    DendriteOptions(contextTokens: context, guesses: guesses, checkpointSlots: slots)
}

/// A file with these bytes in the temporary folder.
private func written(_ bytes: Data) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
    try bytes.write(to: url)
    return url
}

/// The first `count` bytes of a good file.
private func cut(_ count: (Data) -> Int) throws -> URL {
    let url = try llama.write()
    let bytes = try Data(contentsOf: url)
    try bytes.prefix(count(bytes)).write(to: url)
    return url
}

private func changed(_ model: TinyLlama, _ change: (inout TinyLlama) -> Void) throws -> URL {
    var model = model
    change(&model)
    return try model.write()
}

private func changed(_ model: TinyModel, _ change: (inout TinyModel) -> Void) throws -> URL {
    var model = model
    change(&model)
    return try model.write()
}

/// A file or options that are refused, and as what. `open` refuses the same ones in the same words.
struct Refusal: CustomTestStringConvertible, Sendable {
    let testDescription: String
    let kind: DendriteProblem.Kind
    var options = DendriteOptions(contextTokens: 100)
    var workingSetLimit: Int?
    /// The file, for the caller to remove.
    let file: @Sendable () throws -> URL

    init(_ name: String, _ kind: DendriteProblem.Kind, options: DendriteOptions = DendriteOptions(contextTokens: 100),
         workingSetLimit: Int? = nil, file: @escaping @Sendable () throws -> URL = { try llama.write() }) {
        (testDescription, self.kind, self.options, self.workingSetLimit, self.file) =
            (name, kind, options, workingSetLimit, file)
    }

    static let all: [Refusal] = [
        Refusal("no file", .file) { FileManager.default.temporaryDirectory.appendingPathComponent("none-\(UUID())") },
        Refusal("an empty file", .file) { try written(Data()) },
        Refusal("text", .file) { try written(Data("a letter, not a model".utf8)) },
        Refusal("cut off in the header", .file) { try cut { _ in 200 } },
        Refusal("cut off in the data", .file) { try cut { $0.count - 1000 } },
        Refusal("one part of several", .file) { try changed(llama) { $0.metadata["split.count"] = .int(2) } },
        Refusal("an architecture nobody knows", .file) {
            try changed(llama) { $0.metadata["general.architecture"] = .string("made-up") }
        },
        Refusal("plain, a wrong shape", .file) { try changed(llama) { $0.add("blk.1.attn_k.weight", [64, 512], -1...1) } },
        Refusal("plain, a wrong type", .file) { try changed(llama) { $0.tensors["blk.1.ffn_norm.weight"]?.rawType = 1 } },
        Refusal("plain, a missing tensor", .file) { try changed(llama) { $0.tensors["blk.1.attn_v.weight"] = nil } },
        Refusal("delta-net, a wrong shape", .file) { try changed(qwen) { $0.add("blk.1.ssm_a", [47], -1...1) } },
        Refusal("delta-net, a wrong type", .file) {
            try changed(qwen) { $0.tensors["blk.1.attn_qkv.weight"]?.rawType = 1 }
        },
        Refusal("delta-net, a missing tensor", .file) { try changed(qwen) { $0.tensors["blk.1.ssm_norm.weight"] = nil } },
        Refusal("attention, a wrong shape", .file) {
            try changed(qwen) { $0.add("blk.2.attn_k.weight", [TinyModel.width, 512], -1...1) }
        },
        Refusal("guessing layer, a missing tensor", .file) {
            try changed(guessingQwen) { $0.tensors["blk.3.nextn.hnorm.weight"] = nil }
        },
        Refusal("an unknown way of splitting text", .file) {
            try changed(llama) { $0.metadata["tokenizer.ggml.pre"] = .string("made-up") }
        },
        Refusal("one token fewer than the model scores", .file) {
            try changed(llama) {
                if case .strings(let tokens) = $0.metadata["tokenizer.ggml.tokens"] {
                    $0.metadata["tokenizer.ggml.tokens"] = .strings(tokens.dropLast())
                }
            }
        },
        Refusal("a context over the trained length", .context, options: chosen(4097)),
        // More than any buffer is sized for, which is beside the point where the file says what it was trained for.
        Refusal("a context over the trained length and any buffer", .context, options: chosen((1 << 22) + 1)),
        Refusal("no context", .misuse, options: chosen(0)),
        Refusal("less than no context", .misuse, options: chosen(-1)),
        Refusal("fewer than no checkpoints", .misuse, options: chosen(slots: -1)),
        Refusal("more than the GPU may hold", .memory, workingSetLimit: 1_000_000),
    ]
}

@Suite(.enabled(if: accelerated))
struct CheckTests {
    private func support(_ url: URL, _ options: DendriteOptions) throws -> Support {
        try Support(file: GGUFFile(url: url), options: options, gpu: GPU())
    }

    private func refusal(_ check: DendriteCheck) -> DendriteProblem? {
        if case .refused(let problem) = check { problem } else { nil }
    }

    @Test(arguments: Refusal.all)
    func isRefused(_ refused: Refusal) throws {
        let url = try refused.file()
        defer { try? FileManager.default.removeItem(at: url) }
        let problem = try #require(refusal(MetalEngine().check(url, refused.options,
                                                               workingSetLimit: refused.workingSetLimit)))
        #expect(problem.kind == refused.kind, "\(problem.reason)")
        #expect(!problem.reason.isEmpty && !problem.reason.contains("/"), "\(problem.reason)")
        // What `open` will begin with says the same.
        let thrown = #expect(throws: (any Error).self) {
            _ = try Support(file: GGUFFile(url: url), options: refused.options, gpu: GPU(),
                            workingSetLimit: refused.workingSetLimit)
        }
        #expect(thrown.map { Dendrite.problem($0) } == problem)
    }

    @Test(arguments: [true, false])
    func aPlainFileRunsAndCopies(guesses: Bool) throws {
        let url = try llama.write()
        defer { try? FileManager.default.removeItem(at: url) }
        let support = try support(url, chosen(guesses: guesses))
        #expect(support.maxRows == 512 && support.maxGuesses == (guesses ? 63 : 0))
        #expect(support.canGuess && support.checkpointBytes == 0)
        #expect(MetalEngine().check(url, chosen(guesses: guesses))
            == .runs(memoryBytes: Int64(support.gpuBytes), canGuess: true))
    }

    @Test(arguments: [true, false])
    func aGuessingLayerIsUsedWhereGuessesAreOn(guesses: Bool) throws {
        let url = try guessingQwen.write()
        defer { try? FileManager.default.removeItem(at: url) }
        let support = try support(url, chosen(guesses: guesses, slots: 3))
        guard case .qwen(let configuration, let head) = support.kind else {
            Issue.record("a Qwen file is taken for a plain one")
            return
        }
        #expect(head == (guesses ? .quick : nil) && support.maxGuesses == (guesses ? 7 : 0))
        #expect(support.canGuess)
        #expect(support.checkpointBytes == 3 * QwenModel.fixedStateBytes(configuration: configuration,
                                                                          maxGuesses: support.maxGuesses,
                                                                          guessing: guesses))
        #expect(MetalEngine().check(url, chosen(guesses: guesses, slots: 3))
            == .runs(memoryBytes: Int64(support.gpuBytes + support.checkpointBytes), canGuess: true))
    }

    /// `canGuess` says what `guesses` would do, so it cannot hang on what the option is now.
    @Test(arguments: [(llama.write, true), (qwen.write, false), (guessingQwen.write, true)])
    func canGuessIsTheSameWithGuessesOffAsOn(write: @Sendable () throws -> URL, canGuess: Bool) throws {
        let url = try write()
        defer { try? FileManager.default.removeItem(at: url) }
        for guesses in [true, false] {
            guard case .runs(_, let said) = MetalEngine().check(url, chosen(guesses: guesses)) else {
                Issue.record("check refuses it")
                return
            }
            #expect(said == canGuess, "guesses \(guesses)")
        }
    }

    @Test func aQwenFileWithoutAGuessingLayerWritesWithoutGuesses() throws {
        let url = try qwen.write()
        defer { try? FileManager.default.removeItem(at: url) }
        let support = try support(url, chosen())
        #expect(!support.canGuess && support.maxGuesses == 0 && support.checkpointBytes > 0)
    }

    /// The checkpoints lie outside what the GPU holds, so no number of them is refused for the GPU's limit.
    @Test func onlyWhatTheGPUHoldsIsHeldAgainstItsLimit() throws {
        let url = try qwen.write()
        defer { try? FileManager.default.removeItem(at: url) }
        let held = try support(url, chosen()).gpuBytes
        for slots in [2, 1000] {
            let check = MetalEngine().check(url, chosen(slots: slots), workingSetLimit: held)
            #expect(refusal(check) == nil)
        }
        // More than the Mac has is refused for that.
        #expect(refusal(MetalEngine().check(url, chosen(slots: .max), workingSetLimit: held))?.kind == .memory)
        #expect(refusal(MetalEngine().check(url, chosen(), workingSetLimit: held - 1))?.kind == .memory)
    }

    @Test func aFileThatDoesNotSayItsTrainedLengthTakesAnyContext() throws {
        let url = try changed(llama) { $0.set("context_length", nil) }
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(refusal(MetalEngine().check(url, chosen(10_000))) == nil)
        #expect(try LlamaConfiguration(file: GGUFFile(url: url)).trainedContext == nil)
        #expect(try QwenConfiguration(file: qwen.open()).trainedContext == 4096)
    }

    @Test func withoutATrainedLengthAContextOverAnyBufferIsTheCallersMistake() throws {
        let url = try changed(llama) { $0.set("context_length", nil) }
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(refusal(MetalEngine().check(url, chosen((1 << 22) + 1)))?.kind == .misuse)
    }

    @Test func noBufferIsMade() throws {
        let url = try guessingQwen.write()
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try GGUFFile(url: url), gpu = try GPU()
        gpu.startCollecting()
        _ = try Support(file: file, options: chosen(), gpu: gpu)
        #expect(gpu.stopCollecting().isEmpty && gpu.scratchBuffersMade == 0)
    }
}

/// What `check` adds up is what the model then holds.
@Suite(.enabled(if: accelerated))
struct SizeTests {
    /// All but the multiplies' scratch is exact. A smaller buffer of it stays held when a larger one replaces it.
    private func compare(estimate: Int, held: Int, matmul: MatMul, scratch: Int) {
        #expect(estimate - scratch == held - matmul.scratchHeldBytes)
        #expect(abs(scratch - matmul.scratchHeldBytes) <= held / 100)
    }

    /// The third model is wide enough for the quick head.
    @Test(arguments: [100, 5000], [(false, 0), (true, 0), (true, 1024), (false, 1024)])
    func theSumIsWhatIsHeld(context: Int, model: (guesses: Bool, wide: Int)) throws {
        let tiny = model.wide == 0 ? TinyModel(seed: 6, guessing: true)
            : TinyModel(seed: 6, guessing: true, width: model.wide, packed: true)
        let gpu = try GPU(), file = try tiny.open()
        let head: GuessingHead? = model.guesses ? .quick : nil, maxGuesses = model.guesses ? 7 : 0
        let made = try QwenModel(gpu: gpu, file: file, contextTokens: context, maxGuesses: maxGuesses, guessing: head)
        #expect((made.guessingHead == .quick) == (model.guesses && model.wide > 0))
        let estimate = try QwenModel.gpuBytes(file: file, configuration: made.configuration, contextTokens: context,
                                              maxRows: 512, maxGuesses: maxGuesses, guessing: head)
        compare(estimate: estimate, held: made.heldBytes, matmul: made.matmul,
                scratch: MatMul.scratchBytes(inputs: QwenModel.widestInputs(made.configuration), maxRows: 512))
    }

    @Test(arguments: [100, 5000], TinyLlama.Kind.allCases)
    func theSumIsWhatIsHeld(context: Int, kind: TinyLlama.Kind) throws {
        for maxGuesses in [0, 63] {
            let gpu = try GPU(), file = try TinyLlama(kind).open()
            let made = try LlamaModel(gpu: gpu, file: file, contextTokens: context, maxGuesses: maxGuesses)
            let estimate = try LlamaModel.gpuBytes(file: file, configuration: made.configuration,
                                                   contextTokens: context, maxRows: 512, maxGuesses: maxGuesses)
            compare(estimate: estimate, held: made.heldBytes, matmul: made.matmul,
                    scratch: MatMul.scratchBytes(inputs: LlamaModel.widestInputs(made.configuration), maxRows: 512,
                                                 largeInputs: true))
        }
    }

    @Test func theVocabulariesOfTheTinyModelsAreTokenizers() throws {
        for file in [try qwen.open(), try llama.open()] {
            let tokenizer = try Tokenizer(file: file)
            #expect(tokenizer.count == 9000 && tokenizer.endOfText == [TinyVocabulary.imEnd])
            #expect(tokenizer.encode("<|im_start|>the<think>", parsesSpecial: true)
                == [TinyVocabulary.imStart, 257, TinyVocabulary.think])
        }
    }
}
