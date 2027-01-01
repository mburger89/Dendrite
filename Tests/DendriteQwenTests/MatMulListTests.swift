import DendriteGGUF
import DendriteTestSupport
import Testing
@testable import dendrite_proof

/// What `matmul --all` times, read from the file alone: no GPU is needed.
@Suite struct MatMulListTests {
    /// Three layers and a guessing layer behind five, so that its index is none of the others'.
    private func model() -> TinyModel {
        var tiny = TinyModel(seed: 7, guessing: true)
        for (name, tensor) in tiny.tensors where name.hasPrefix("blk.3.") {
            tiny.tensors[name] = nil
            tiny.tensors["blk.5." + name.dropFirst("blk.3.".count)] = tensor
        }
        // The two layers in between have to be there too: every layer of a file is checked.
        for (name, tensor) in tiny.tensors where name.hasPrefix("blk.0.") {
            for index in [3, 4] { tiny.tensors["blk.\(index)." + name.dropFirst("blk.0.".count)] = tensor }
        }
        tiny.integers["block_count"] = 6
        return tiny
    }

    /// The bytes are not read, only their number: a block of 32 weights is 34 bytes in Q8_0.
    private func set(_ tiny: inout TinyModel, _ name: String, _ type: TensorType) throws {
        var tensor = try #require(tiny.tensors[name])
        tensor.type = type
        tensor.data = .init(count: tensor.shape.reduce(1, *) / type.blockElements * type.blockBytes)
        tiny.tensors[name] = tensor
    }

    @Test func theNewFormatsAndTheFilesOwnGuessingLayerAreTimed() throws {
        var tiny = model()
        let timed = ["blk.0.ffn_up.weight", "blk.2.attn_q.weight", "blk.5.ffn_gate.weight", "output.weight"]
        try set(&tiny, "blk.0.ffn_up.weight", .q8_0)
        try set(&tiny, "blk.2.attn_q.weight", .q8_0)
        try set(&tiny, "blk.5.ffn_gate.weight", .bf16)
        try set(&tiny, "output.weight", .bf16)
        // Not one of the layers that are timed.
        try set(&tiny, "blk.1.ffn_up.weight", .q8_0)
        #expect(try MatMulCommand.proofMatrices(tiny.open()) == timed)
    }

    @Test func aTiedFilesOutputTableIsTheWordTable() throws {
        var tiny = model()
        tiny.tensors["output.weight"] = nil
        try set(&tiny, "token_embd.weight", .q8_0)
        #expect(try MatMulCommand.proofMatrices(tiny.open()) == ["token_embd.weight"])
    }

    @Test func nothingToTimeIsAnError() {
        #expect(throws: ProofFailure.self) { try MatMulCommand.proofMatrices(model().open()) }
    }
}
