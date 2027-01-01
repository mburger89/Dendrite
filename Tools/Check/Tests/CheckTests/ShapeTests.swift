import Foundation
import Testing
@testable import dendrite_check

/// A file's header as `ModelShape` asks for it.
private func header(width: Int, heads: Int, values: Int, blocks: Int, guessing: Int?, fileType: Int) -> (String) -> Int? {
    var keys = ["qwen35.embedding_length": width, "qwen35.attention.head_count": heads, "qwen35.ssm.time_step_rank": values,
                "qwen35.block_count": blocks, "general.file_type": fileType]
    keys["qwen35.nextn_predict_layers"] = guessing
    return { keys[$0] }
}

private func small(guessing: Int? = 1) throws -> ModelShape {
    try ModelShape(architecture: "qwen35", vocabulary: 248_320, header(width: 4096, heads: 16, values: 32, blocks: guessing == nil ? 32 : 33, guessing: guessing, fileType: 7))
}

private func large() throws -> ModelShape {
    try ModelShape(architecture: "qwen35", vocabulary: 248_320, header(width: 5120, heads: 24, values: 48, blocks: 65, guessing: 1, fileType: 30))
}

@Suite struct ShapeTests {
    @Test func sizesComeFromTheHeader() throws {
        let shape = try small()
        #expect(shape.width == 4096 && shape.layers == 32 && shape.queryHeads == 16 && shape.valueHeads == 32)
        #expect(shape.guessingLayer == 32)
        #expect(shape.valueWidth == 4096 && shape.channels == 8192)
        let large = try large()
        #expect(large.guessingLayer == 64 && large.valueWidth == 6144 && large.channels == 10240)
        #expect(try small(guessing: nil).guessingLayer == nil)
        #expect(try small(guessing: nil).layers == 32)
    }

    @Test func aMissingSizeIsNamed() {
        #expect { try ModelShape(architecture: "qwen35", vocabulary: 0) { _ in nil } } throws: { "\($0)".contains("qwen35.embedding_length") }
    }

    @Test func guessingIsAsTheFileHasItAndCannotBeAskedOfAFileWithout() throws {
        #expect(try small().guesses(asked: nil))
        #expect(try !small(guessing: nil).guesses(asked: nil))
        #expect(try !small().guesses(asked: false))
        #expect(try small().guesses(asked: true))
        let without = try small(guessing: nil)
        #expect { try without.guesses(asked: true) } throws: { "\($0)".contains("no guessing (MTP) layer") }
    }

    @Test func theFiveFilesHaveTheirShortNames() throws {
        func name(_ width: Int, _ guessing: Bool, _ fileType: Int) throws -> String {
            try ModelShape(architecture: "qwen35", vocabulary: 248_320, header(width: width, heads: 16, values: 32, blocks: 33, guessing: guessing ? 1 : nil,
                                  fileType: fileType)).shortName
        }
        #expect(try name(5120, true, 30) == "27b-iq4")
        #expect(try name(5120, true, 15) == "27b-q4")
        #expect(try name(4096, false, 7) == "9b-q8")
        #expect(try name(4096, true, 7) == "9b-q8-mtp")
        #expect(try name(2560, false, 15) == "4b-q4")
        #expect(try name(2560, false, 2) == "unknown")
    }

    @Test func layersAreNamedByTheModelsDepth() throws {
        let names = CaptureNames(try small())
        #expect(names.target("l_out-31") == "output.input")
        #expect(names.target("l_out-63") == nil)
        #expect(names.drafter("mtp_Qcur_full-32") == "32.qg")
        #expect(names.drafter("mtp_gate-64") == nil)
        #expect(names.drafter("ffn_gate-32") == "32.ffn_gate")
        #expect(CaptureNames(try large()).target("l_out-63") == "output.input")
        #expect(LayerTensors.mtp(32).contains("blk.32.nextn.eh_proj.weight"))
    }

    @Test func aFileWithoutAnOutputTableScoresWithTheWordTable() {
        #expect(LayerTensors.output { _ in true } == ["output_norm.weight", "output.weight"])
        #expect(LayerTensors.output { _ in false } == ["output_norm.weight", "token_embd.weight"])
    }

    @Test func theStudyToolsTakeOnlyThe27BsTable() throws {
        try requireStudyShape(large(), outputType: "Q6_K")
        #expect(throws: CheckError.self) { try requireStudyShape(small(), outputType: "Q6_K") }
        #expect(throws: CheckError.self) { try requireStudyShape(large(), outputType: "BF16") }
        #expect(throws: CheckError.self) { try requireStudyShape(large(), outputType: nil) }
    }

    @Test func aFolderWithoutTextsTakesThoseOfTheFolderReference() throws {
        let shape = try small()
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-check-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for folder in ["reference", "reference-9b-q8"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        try "a".write(to: root.appendingPathComponent("reference/tokens.json"), atomically: true, encoding: .utf8)
        let other = root.appendingPathComponent("reference-9b-q8")
        #expect(try fixtureInput("tokens.json", in: other, for: shape).path.hasSuffix("/reference/tokens.json"))
        try "b".write(to: other.appendingPathComponent("tokens.json"), atomically: true, encoding: .utf8)
        #expect(try fixtureInput("tokens.json", in: other, for: shape).path.hasSuffix("/reference-9b-q8/tokens.json"))
    }
}
