import llama
import Testing
@testable import dendrite_check

private func shape() throws -> ModelShape {
    let keys = ["qwen2.embedding_length": 3584, "qwen2.attention.head_count": 28, "qwen2.attention.head_count_kv": 4,
                "qwen2.block_count": 28, "general.file_type": 15]
    return try ModelShape(architecture: "qwen2", vocabulary: 152_064) { keys[$0] }
}

/// The node names are those of llama.cpp b13468's graph of the Coder, one token at a time.
@Suite struct PlainCaptureTests {
    @Test func layersZeroOneAndTheLastAreCaptured() throws {
        #expect(plainLayers(try shape()) == [0, 1, 27])
    }

    @Test func queriesTakenHeadByHeadBecomeRowByRow() {
        // Two values a head, three rows, two heads; each value is named row, head, place.
        let values: [Float] = [0, 1, 100, 101, 200, 201, 10, 11, 110, 111, 210, 211]
        #expect(rowsFirst(values, length: 2, rows: 3, heads: 2) == [0, 1, 10, 11, 100, 101, 110, 111, 200, 201, 210, 211])
    }

    /// A plain layer holds no rows back, so no case replays the one before it.
    @Test func onlyTheDeltaNetsRollbackCaseReplaysTheCaseBefore() {
        #expect(replayedCase("r5", .qwen35) == "c5")
        #expect(replayedCase("c5", .qwen35) == nil)
        for architecture: Architecture in [.llama, .mistral3, .qwen2, .qwen3] {
            #expect(replayedCase("r5", architecture) == nil)
        }
    }

    /// The rope writes over what it turns, so queries and keys are taken from the node before it: the reshape, or with a
    /// head norm the norm's product. After the rope has run, the node's own values are the turned ones.
    @Test func queriesAndKeysAreTakenBeforeTheRope() throws {
        let coder = try shape()
        #expect(plainCaptureNames(coder, op: GGML_OP_RESHAPE, name: "Qcur-0", source: "Qcur-0") == ["0.q_norm"])
        #expect(plainCaptureNames(coder, op: GGML_OP_RESHAPE, name: "Kcur-27", source: "Kcur-27") == ["27.k_norm"])
        let keys = ["qwen3.embedding_length": 4096, "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8,
                    "qwen3.block_count": 36, "general.file_type": 15]
        let qwen3 = try ModelShape(architecture: "qwen3", vocabulary: 151_936) { keys[$0] }
        // Before its head norm, which is not what is wanted.
        #expect(plainCaptureNames(qwen3, op: GGML_OP_RESHAPE, name: "Qcur-0", source: "Qcur-0") == [])
        #expect(plainCaptureNames(qwen3, op: GGML_OP_MUL, name: "Qcur_normed-0", source: "norm-0") == ["0.q_norm"])
        #expect(plainCaptureNames(qwen3, op: GGML_OP_MUL, name: "Kcur_normed-35", source: "norm-35") == ["35.k_norm"])
    }

    /// The rope leaves position 0 as it is and turns every other one.
    @Test func aCaptureWhoseNormsAreTheTurnedValuesIsRefused() throws {
        // Three rows of two values at positions 0, 1 and 2.
        let turned: [Float] = [1, 2, 3, 4, 5, 6]
        try requireUnturned([1, 2, 30, 40, 50, 60], turned: turned, positions: [0, 1, 2], "0.q_norm")
        for before: [Float] in [turned, [1, 2, 30, 40, 5, 6]] {
            #expect { try requireUnturned(before, turned: turned, positions: [0, 1, 2], "0.q_norm") } throws: {
                "\($0)".contains("0.q_norm")
            }
        }
    }

    @Test func nodesGiveTheirFiles() throws {
        let shape = try shape()
        func file(_ op: ggml_op, _ name: String, _ source: String = "") -> [String] {
            plainCaptureNames(shape, op: op, name: name, source: source)
        }
        #expect(file(GGML_OP_GET_ROWS, "embd", "token_embd.weight") == ["0.input"])
        #expect(file(GGML_OP_MUL, "attn_norm-1", "norm-1") == ["1.attn_norm"])
        #expect(file(GGML_OP_MUL_MAT, "node_29", "blk.0.attn_output.weight") == ["0.attn_out"])
        #expect(file(GGML_OP_MUL_MAT, "node_947", "blk.27.attn_output.weight") == ["27.attn_out"])
        #expect(file(GGML_OP_ADD, "Vcur-0", "Vcur-0") == ["0.v"])
        #expect(file(GGML_OP_RESHAPE, "Vcur-0", "Vcur-0") == [])
        #expect(file(GGML_OP_RESHAPE, "kqv_out-27") == ["27.attn_pregate"])
        #expect(file(GGML_OP_ADD, "ffn_inp-27") == ["27.attn_residual"])
        #expect(file(GGML_OP_MUL, "ffn_norm-0") == ["0.post_norm"])
        #expect(file(GGML_OP_ADD, "l_out-0") == ["0.output", "1.input"])
        #expect(file(GGML_OP_ADD, "l_out-26") == ["27.input"])
        #expect(file(GGML_OP_ADD, "l_out-27") == ["output.input", "27.output"])
        #expect(file(GGML_OP_MUL, "result_norm") == ["output.norm"])
        // Layers that are not captured give nothing.
        #expect(file(GGML_OP_MUL, "attn_norm-2") == [])
        #expect(file(GGML_OP_MUL_MAT, "node_97", "blk.2.attn_output.weight") == [])
    }
}
