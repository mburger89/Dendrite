import DendriteGGUF
import DendriteTestSupport
import Testing
@testable import DendriteQwen

/// Which table the scores come from, read from the file alone: no GPU is needed.
@Suite struct OutputTensorTests {
    private func configuration(_ change: (inout TinyModel) -> Void = { _ in }) throws -> QwenConfiguration {
        var tiny = TinyModel(seed: 11)
        change(&tiny)
        return try QwenConfiguration(file: tiny.open())
    }

    @Test func theFilesOwnTableIsUsedWhereItHasOne() throws {
        #expect(try configuration().outputTensor == "output.weight")
    }

    @Test func theWordTableServesWhereThereIsNone() throws {
        #expect(try configuration { $0.tensors["output.weight"] = nil }.outputTensor == "token_embd.weight")
    }

    /// Type 2 is Q4_0, which `TensorType` does not list. The table is there, so the word table may not stand in.
    @Test func aTableOfATypeWeCannotReadIsNotTakenForAMissingOne() {
        #expect(throws: GGUFError.unknownTensorType(tensor: "output.weight", type: 2)) {
            try configuration { $0.tensors["output.weight"]?.rawType = 2 }
        }
    }

    /// A bad output table is refused. So is a bad word table standing in for it, but not by the output table's check:
    /// the embedding checks, which imply its shape, throw first, and its type is `WeightMatrix`'s to check.
    @Test func theShapeAndTypeOfTheTableAreStillChecked() {
        let w = TinyModel.width, v = TinyModel.vocabulary
        #expect(throws: QwenError.wrongShape(tensor: "output.weight", expected: [w, v], found: [w, v - 1])) {
            try configuration { $0.add("output.weight", [w, v - 1], -1...1) }
        }
        #expect(throws: QwenError.wrongShape(tensor: "token_embd.weight", expected: [w, 0], found: [w * v])) {
            try configuration {
                $0.tensors["output.weight"] = nil
                $0.tensors["token_embd.weight"]?.shape = [w * v]
            }
        }
        #expect(throws: QwenError.unsupportedType(tensor: "token_embd.weight", type: .bf16)) {
            try configuration {
                $0.tensors["output.weight"] = nil
                $0.tensors["token_embd.weight"] = TinyModel.Tensor(shape: [w, v], type: .bf16,
                                                                   data: .init(count: w * v * 2))
            }
        }
    }
}
