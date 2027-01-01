import DendriteGGUF
import DendriteModel
import DendriteOps
import DendriteTestSupport
import Foundation
import Testing
@testable import DendriteLlama

/// What is read from a file, and what is refused. No GPU: a configuration is made before anything is allocated, and
/// every refusal of a file is its.
@Suite struct LlamaConfigurationTests {
    private func configuration(_ kind: TinyLlama.Kind,
                               _ change: (inout TinyLlama) throws -> Void = { _ in }) throws -> LlamaConfiguration {
        var tiny = TinyLlama(kind, vocabulary: 300)
        try change(&tiny)
        return try LlamaConfiguration(file: tiny.open())
    }

    /// The error's text, or "accepted".
    private func refusal(_ kind: TinyLlama.Kind, _ change: (inout TinyLlama) throws -> Void) -> String {
        do {
            _ = try configuration(kind, change)
            return "accepted"
        } catch {
            return "\(error)"
        }
    }

    private func expect(_ kind: TinyLlama.Kind, names: String..., sourceLocation: SourceLocation = #_sourceLocation,
                        _ change: (inout TinyLlama) throws -> Void) {
        let message = refusal(kind, change)
        #expect(message != "accepted" && names.allSatisfy { message.contains($0) }, "\(message)",
                sourceLocation: sourceLocation)
    }

    @Test(arguments: TinyLlama.Kind.allCases)
    func theFourKindsAreRead(kind: TinyLlama.Kind) throws {
        let read = try configuration(kind)
        #expect(read.architecture.rawValue == kind.rawValue)
        #expect(read.layers == 2 && read.width == 64 && read.feedForwardWidth == 96 && read.vocabulary == 300)
        #expect(read.epsilon == 1e-5)
        #expect(read.shape.queryHeads == (kind == .qwen2 ? 28 : 32) && read.shape.kvHeads == (kind == .qwen2 ? 4 : 8))
        #expect(read.shape.headWidth == 128 && read.shape.rotated == 128 && !read.shape.hasGate)
        #expect(read.shape.pairs == (kind == .llama || kind == .mistral3 ? .neighbours : .halves))
        #expect(read.shape.hasNorms == (kind == .qwen3))
        #expect(read.hasBiases == (kind == .qwen2))
        #expect(read.outputTensor == "output.weight")
    }

    @Test func positionsAreReadAsEachFileSaysThem() throws {
        let devstral = try configuration(.mistral3)
        #expect(devstral.base == 1e8)
        #expect(devstral.stretch == .yarn(factor: 48, original: 32, betaFast: 32, betaSlow: 1, logMultiplier: 1))
        #expect(devstral.queryScale == PositionTable.QueryScale(scale: 0.1, length: 32))
        var tiny = TinyLlama(.llama, vocabulary: 300)
        let llama = try LlamaConfiguration(file: tiny.open())
        #expect(llama.stretch == .factors(tiny.values("rope_freqs.weight")) && llama.queryScale == nil)
        tiny.tensors["rope_freqs.weight"] = nil
        #expect(try LlamaConfiguration(file: tiny.open()).stretch == .none)
        let qwen = try configuration(.qwen3)
        #expect(qwen.stretch == .none && qwen.base == 1e6)
    }

    /// llama.cpp's defaults for what a header leaves out.
    @Test func settingsLeftOutAreWorkedOutAsLlamaCppDoes() throws {
        let plain = try configuration(.mistral3) {
            for key in ["yarn_beta_fast", "yarn_beta_slow", "yarn_log_multiplier"] { $0.set("rope.scaling.\(key)", nil) }
            $0.set("attention.temperature_scale", nil)
            $0.set("rope.scaling.original_context_length", nil)
            $0.set("rope.freq_base", nil)
        }
        #expect(plain.stretch == .yarn(factor: 48, original: 4096, betaFast: 32, betaSlow: 1, logMultiplier: 0))
        #expect(plain.base == 10000)
        // Heads as wide as the width over the query heads, all of them rotated: what these two files leave out.
        var tiny = TinyLlama(.qwen2, layers: 1, width: 3584, feedForward: 8, vocabulary: 8)
        for key in ["attention.key_length", "attention.value_length", "rope.dimension_count"] { tiny.set(key, nil) }
        let read = try LlamaConfiguration(file: tiny.open())
        #expect(read.shape.headWidth == 128 && read.shape.rotated == 128)
        // A width of 64 makes heads of 2, which nobody tried.
        expect(.llama, names: "llama.attention.key_length", "is 2") { $0.set("attention.key_length", nil) }
    }

    @Test func aFileWithoutAnOutputTableScoresWithItsWordTable() throws {
        #expect(try configuration(.llama) { $0.tensors["output.weight"] = nil }.outputTensor == "token_embd.weight")
    }

    @Test func refusesAnotherArchitecture() {
        expect(.llama, names: "general.architecture", "gemma3") { $0.metadata["general.architecture"] = .string("gemma3") }
        expect(.llama, names: "general.architecture") { $0.metadata["general.architecture"] = nil }
    }

    @Test(arguments: TinyLlama.Kind.allCases)
    func refusesHeadsNobodyTried(kind: TinyLlama.Kind) {
        expect(kind, names: "attention.head_count", "24") { $0.set("attention.head_count", .int(24)) }
        expect(kind, names: "attention.head_count_kv", "2") { $0.set("attention.head_count_kv", .int(2)) }
        expect(kind, names: "attention.key_length", "64") {
            $0.set("attention.key_length", .int(64))
            $0.set("attention.value_length", .int(64))
        }
        expect(kind, names: "attention.value_length") { $0.set("attention.value_length", .int(64)) }
        expect(kind, names: "attention.value_length") { $0.set("attention.value_length", nil) }
        expect(kind, names: "rope.dimension_count", "64") { $0.set("rope.dimension_count", .int(64)) }
    }

    @Test func refusesScalingItDoesNotKnow() {
        for type in ["linear", "longrope", "none"] {
            expect(.llama, names: "llama.rope.scaling.type", type) { $0.set("rope.scaling.type", .string(type)) }
        }
        expect(.llama, names: "llama.rope.scaling.factor", "8") { $0.set("rope.scaling.factor", .float(8)) }
        #expect(refusal(.llama) { $0.set("rope.scaling.factor", .float(1)) } == "accepted")
        expect(.mistral3, names: "rope.scaling.factor") { $0.set("rope.scaling.factor", .float(-1)) }
        for key in ["rope.scaling.attn_factor", "rope.scaling.yarn_ext_factor", "rope.scaling.yarn_attn_factor",
                    "rope.scale_linear", "attention.scale", "attention.sliding_window", "logit_scale",
                    "expert_used_count", "rope.something_new"] {
            for kind in [TinyLlama.Kind.llama, .mistral3] {
                expect(kind, names: "\(kind.rawValue).\(key)") { $0.set(key, .float(1)) }
            }
        }
        expect(.llama, names: "llama.expert_count") { $0.set("expert_count", .int(8)) }
        #expect(refusal(.llama) { $0.set("expert_count", .int(0)) } == "accepted")
        // llama.cpp reads these for mistral3 only, so elsewhere they would be settings nobody applies.
        expect(.llama, names: "llama.attention.temperature_scale") {
            $0.set("attention.temperature_scale", .float(0.1))
        }
        expect(.mistral3, names: "rope.scaling.original_context_length") {
            $0.set("rope.scaling.original_context_length", nil)
        }
    }

    @Test func refusesYarnSettingsThatGiveNoAngles() {
        for key in ["rope.scaling.yarn_beta_fast", "rope.scaling.yarn_beta_slow"] {
            expect(.mistral3, names: key) { $0.set(key, .float(0)) }
        }
        expect(.mistral3, names: "rope.scaling.yarn_log_multiplier") {
            $0.set("rope.scaling.yarn_log_multiplier", .float(-1))
        }
        expect(.mistral3, names: "context_length") {
            $0.set("attention.temperature_scale", nil)
            $0.set("rope.scaling.original_context_length", nil)
            $0.set("context_length", .int(0))
        }
    }

    @Test func refusesPositionFactorsThatAreNot64Floats() {
        expect(.llama, names: "rope_freqs.weight") { $0.add("rope_freqs.weight", [32], 1...2) }
        expect(.llama, names: "rope_freqs.weight") {
            $0.tensors["rope_freqs.weight"] = TinyLlama.Tensor(shape: [64], type: .f16, data: Data(count: 128))
        }
        expect(.llama, names: "rope_freqs.weight") { $0.add("rope_freqs.weight", [64], -2...(-1)) }
        // YaRN and factors at once, and factors where llama.cpp reads none.
        expect(.mistral3, names: "rope_freqs.weight") { $0.add("rope_freqs.weight", [64], 1...2) }
        expect(.qwen3, names: "rope_freqs.weight") { $0.add("rope_freqs.weight", [64], 1...2) }
    }

    /// A table in a format we don't read must not fall back to the word table, which has the same shape.
    @Test func refusesAnOutputTableItCannotRead() {
        expect(.llama, names: "output.weight", "99") { $0.tensors["output.weight"]?.rawType = 99 }
        expect(.llama, names: "output.weight", "f16") {
            $0.tensors["output.weight"] = TinyLlama.Tensor(shape: [64, 300], type: .f16, data: Data(count: 38400))
        }
    }

    @Test(arguments: ["blk.0.attn_output.bias", "blk.1.ffn_gate.bias", "blk.0.ffn_up.bias", "blk.0.ffn_down.bias",
                      "output.bias", "blk.0.rope_long", "blk.0.rope_short", "rope_long.weight",
                      "blk.0.attn_qkv.weight", "blk.0.post_attention_norm.weight", "blk.0.ffn_gate_inp.weight"])
    func refusesATensorNoLayerReads(name: String) {
        for kind in TinyLlama.Kind.allCases {
            expect(kind, names: name) { $0.add(name, [64], 0...1) }
        }
        // Also one of a type that cannot be read at all.
        expect(.llama, names: name) {
            $0.add(name, [64], 0...1)
            $0.tensors[name]?.rawType = 99
        }
    }

    @Test func refusesNormsAndBiasesWhereTheyDoNotBelong() {
        expect(.llama, names: "blk.0.attn_q_norm.weight") { $0.add("blk.0.attn_q_norm.weight", [128], 1...2) }
        expect(.qwen3, names: "blk.1.attn_q_norm.weight") { $0.tensors["blk.1.attn_q_norm.weight"] = nil }
        // Biases are all there or none.
        expect(.qwen2, names: "blk.1.attn_k.bias") { $0.tensors["blk.1.attn_k.bias"] = nil }
        expect(.llama, names: "attn_q.bias") { $0.add("blk.1.attn_q.bias", [4096], 1...2) }
    }

    @Test(arguments: TinyLlama.Kind.allCases)
    func refusesAWrongShapeOrTypeOfAnyTensor(kind: TinyLlama.Kind) {
        for name in TinyLlama(kind, vocabulary: 300).tensors.keys.sorted() {
            expect(kind, names: name) {
                let shape = $0.tensors[name]?.shape ?? []
                $0.add(name, shape.count == 1 ? [shape[0] + 4] : [shape[0], shape[1] + 4], 1...2)
                // The word table sets the vocabulary, so its own shape is judged by its width.
                if name == "token_embd.weight" { $0.add(name, [68, 300], 1...2) }
            }
            expect(kind, names: name) { $0.tensors[name]?.rawType = 1 }  // f16
            if name != "output.weight" && name != "rope_freqs.weight" {
                expect(kind, names: name) { $0.tensors[name] = nil }
            }
        }
    }

    @Test func refusesLayerCountsAndWidthsItCannotUse() {
        expect(.llama, names: "block_count") { $0.set("block_count", .int(1)) }
        expect(.llama, names: "blk.2.") { $0.set("block_count", .int(3)) }
        expect(.llama, names: "layer count") { $0.set("block_count", .int(0)) }
        expect(.llama, names: "widths") { $0.set("feed_forward_length", .int(98)) }
        expect(.llama, names: "llama.embedding_length") { $0.set("embedding_length", nil) }
        expect(.llama, names: "layer_norm_rms_epsilon") { $0.set("attention.layer_norm_rms_epsilon", nil) }
    }
}
