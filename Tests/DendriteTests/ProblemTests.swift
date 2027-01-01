@testable import Dendrite
import DendriteGGUF
import DendriteMetal
import DendriteModel
import DendriteOps
import DendriteQwen
import Testing

private struct Unknown: Error {}

/// An error, the kind it becomes and what its sentence has to say.
private struct Row: CustomTestStringConvertible, Sendable {
    let error: any Error
    let kind: DendriteProblem.Kind
    let says: String

    init(_ error: any Error, _ kind: DendriteProblem.Kind, _ says: String) {
        (self.error, self.kind, self.says) = (error, kind, says)
    }

    var testDescription: String { "\(type(of: error)): \(error)" }
}

private let mac = "Dendrite needs an M5 or newer and macOS 26."
private let broken = "The GPU failed, or part of Dendrite is missing."
private let damaged = "The file can't be read, or is damaged or incomplete."

private let rows: [Row] = [
    Row(GPUError.noDevice, .mac, mac),
    Row(ModelError.needsNewerSystem, .mac, mac),
    Row(MatMulError.needsNewerChip, .mac, mac),

    Row(GGUFError.badMagic, .file, damaged),
    Row(GGUFError.truncatedHeader, .file, damaged),
    Row(GGUFError.truncatedTensorData("blk.1.ffn_up.weight"), .file, damaged),
    Row(GGUFError.missingTensor("output_norm.weight"), .file, damaged),

    Row(ModelError.missingValue("qwen35.block_count"), .file, "no usable qwen35.block_count"),
    Row(ModelError.unsupportedValue(key: "qwen35.rope.dimension_count", expected: 64, found: 32), .file,
        "qwen35.rope.dimension_count is 32, and only 64 is supported"),
    Row(ModelError.unsupportedValue(key: "heads", expected: 16, found: 8, tried: [16, 24]), .file, "only 16 or 24"),
    Row(ModelError.unsupportedSetting(key: "general.architecture", found: "gemma4"), .file, "general.architecture is gemma4"),
    Row(ModelError.wrongShape(tensor: "blk.1.ffn_up.weight", expected: [4, 8], found: [4, 9]), .file,
        "blk.1.ffn_up.weight has the shape [4, 9], not [4, 8]"),
    Row(ModelError.unsupportedType(tensor: "token_embd.weight", type: .bf16), .file, "token_embd.weight is in the number format"),
    Row(ModelError.unreadTensor("blk.0.extra"), .file, "blk.0.extra"),
    Row(ModelError.tensorsBeyondBlockCount(index: 9, blockCount: 8), .file, "layer 9"),
    Row(AttentionLayerError.wrongShape(tensor: "blk.0.attn_q.weight", expected: [1], found: [2]), .file, "blk.0.attn_q.weight"),
    Row(AttentionLayerError.wrongType(tensor: "blk.0.attn_q.weight", type: .f32), .file, "number format"),
    Row(AttentionLayerError.wrongRotaryBase(file: 1_000, workspace: 10_000), .file, "positions"),
    Row(DeltaNetLayerError.wrongShape(tensor: "blk.0.ssm_in.weight", expected: [1], found: [2]), .file, "blk.0.ssm_in.weight"),
    Row(DeltaNetLayerError.wrongType(tensor: "blk.0.ssm_in.weight", type: .f32), .file, "number format"),
    Row(DeltaNetError.badTensor("blk.0.ssm_a"), .file, "blk.0.ssm_a"),
    Row(MatMulError.unsupportedType(.f16), .file, "number format"),
    Row(MatMulError.notAMatrix("output.weight"), .file, "output.weight"),
    Row(MatMulError.badArguments("the rows of output.weight are not whole blocks"), .file, "tensor"),
    Row(TokenizerError.unsupportedPreTokenizer("mpt"), .file, "splits text"),
    Row(TokenizerError.badVocabulary("tokenizer.ggml.tokens is missing"), .file, "tokenizer.ggml.tokens is missing"),

    Row(ModelError.tooLargeForMemory(bytes: 17_200_000_000, limit: 12_000_000_000), .memory,
        "needs about 17 GB, and this Mac's GPU may hold 12 GB"),
    Row(ModelError.fileTooLarge(bytes: 9_440_000_000, limit: 2_500_000_000), .memory, "needs about 9.4 GB"),
    Row(ModelError.fileTooLarge(bytes: 9_440_000_000, limit: 2_500_000_000), .memory, "at most 2.5 GB"),
    Row(GPUError.allocationFailed(bytes: 9_960_000_000), .memory, "needs about 10 GB"),

    Row(ModelError.contextFull(tokens: 5_000, capacity: 4_096), .context, "5000 tokens do not fit: the context can hold 4096."),
    Row(AttentionLayerError.cacheFull(tokens: 70, capacity: 64), .context, "70 tokens do not fit: the context can hold 64."),

    Row(GPUError.execution("Discarded (/a/b)"), .gpu, broken),
    Row(GPUError.noCommandQueue, .gpu, broken),
    Row(GPUError.missingSource("DendriteOps"), .gpu, broken),
    Row(GPUError.compilation("program_source:1:1: error"), .gpu, broken),
    Row(GPUError.missingKernel("silu_gate"), .gpu, broken),
    Row(GPUError.pipeline("no"), .gpu, broken),
    Row(GPUError.notPageAligned(bytes: 3), .gpu, broken),
    Row(ModelError.unusableScores, .gpu, broken),
    Row(ModelError.needsReset, .gpu, broken),
    Row(SamplerError.badScores, .gpu, broken),
    Row(DeltaNetError.needsSIMDWidth32(16), .gpu, broken),
    Row(DeltaNetError.threadgroupTooSmall(64), .gpu, broken),
    Row(DeltaNetError.stateInvalid, .gpu, broken),
    Row(MatMulError.unexpectedLayout, .gpu, broken),
    Row(AttentionLayerError.misalignedOffset(3), .gpu, broken),
    Row(Unknown(), .gpu, broken),

    Row(ModelError.unusableFile("its layer counts are not usable"), .file, "its layer counts are not usable"),
    Row(ModelError.tooLargeForMemory(bytes: 42_000_000, limit: 7_000_000), .memory,
        "needs about 42 MB, and this Mac's GPU may hold 7 MB"),

    Row(ModelError.badSettings("the prompt is empty"), .misuse, "the prompt is empty"),
    Row(SamplerError.badSettings, .misuse, "temperature"),
    Row(ModelError.noGuessingLayer, .misuse, "guessing layer"),
    Row(ModelError.emptyStep, .misuse, "at least one token"),
    Row(ModelError.tooManyTokens(tokens: 600, maxRows: 512), .misuse, "600"),
    Row(ModelError.unknownToken(99), .misuse, "no token 99"),
    Row(ModelError.cannotKeep(accepted: 9, allowed: 0...8), .misuse, "keep"),
    Row(ModelError.nothingToKeep, .misuse, "no step"),
]

@Test(arguments: rows)
private func everyErrorBecomesItsProblem(_ row: Row) {
    let found = problem(row.error)
    #expect(found.kind == row.kind)
    #expect(found.reason.contains(row.says), "\(found.reason)")
    #expect(!found.reason.contains("/"))
    #expect(found.reason.hasSuffix("."))
}

@Test func aProblemStaysAsItIs() {
    let made = DendriteProblem(.stopped, "Loading was stopped.")
    #expect(problem(made) == made)
}

/// A self-test reads no file: a matrix that does not fit there is Dendrite's own fault.
@Test func aSelfTestNeverBlamesAFile() {
    for error: MatMulError in [.badArguments("a buffer is too short"), .unsupportedType(.f16), .notAMatrix("x")] {
        #expect(selfTestProblem(error).kind == .gpu)
    }
    #expect(selfTestProblem(MatMulError.needsNewerChip).kind == .mac)
    #expect(selfTestProblem(ModelError.needsNewerSystem).kind == .mac)
}

/// The path of a file that could not be opened, and text out of a hostile file, never reach a sentence.
@Test func noSentenceCarriesAPath() {
    let path = "/made/up/folder/model.bin"
    let errors: [any Error] = [
        GGUFError.cannotOpen(path), ModelError.unsupportedSetting(key: "general.architecture", found: path),
        ModelError.unreadTensor(path), TokenizerError.unsupportedPreTokenizer(path), MatMulError.notAMatrix(path),
        ModelError.wrongShape(tensor: path, expected: [1], found: [2]),
    ]
    for error in errors {
        let reason = problem(error).reason
        #expect(!reason.contains("/") && !reason.contains("made"), "\(reason)")
    }
}
