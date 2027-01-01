import Foundation
import llama

/// What llama.cpp has logged about flash attention; the log callback is a C function and can keep nothing else.
nonisolated(unsafe) var flashAttentionLog: [String] = []

/// The whole model through llama.cpp's own API, with a context set up as Bismuth's engine sets one up for MTP
/// (LlamaGeneration.contextParams, MTPDrafter): f16 KV cache, flash attention left to llama.cpp, rollback snapshots.
final class FullModel {
    static let rollbackSnapshots: UInt32 = 4
    /// The context unless a caller asks for another.
    static let contextLength: UInt32 = 8192

    let model: OpaquePointer
    let vocabSize: Int
    let width: Int
    /// The sizes of the loaded model.
    let shape: ModelShape
    let target: OpaquePointer
    /// The second context, for a file with a guessing layer that was not asked to leave it alone.
    private let drafting: (context: OpaquePointer, batch: OpaquePointer)?
    private let targetBatch: OpaquePointer

    var guessing: Bool { drafting != nil }
    var layers: Int { shape.layers }
    /// What the context really holds, which llama.cpp may round up.
    var contextTokens: Int { Int(llama_n_ctx(target)) }
    /// The token the vocabulary wants in front of a text; nil where it adds none.
    var startToken: Int32? { dendrite_check.startToken(llama_model_get_vocab(model)) }

    func drafter() throws -> OpaquePointer { try draftingParts().context }

    private func draftingParts() throws -> (context: OpaquePointer, batch: OpaquePointer) {
        _ = try shape.requiredGuessingLayer()
        return try require(drafting, "the model was opened without guessing, so it cannot be asked to guess")
    }

    /// `guessing`: nil sets it up as the file has it; true is an error for a file that has no guessing layer.
    init(path: String, microBatch: UInt32, hostStates: Bool, guessing asked: Bool? = nil, contextTokens: UInt32 = FullModel.contextLength,
         rollbackSnapshots: UInt32 = FullModel.rollbackSnapshots,
         callback: ggml_backend_sched_eval_callback? = nil, targetData: UnsafeMutableRawPointer? = nil,
         drafterData: UnsafeMutableRawPointer? = nil) throws {
        llama_log_set({ level, text, _ in
            if let text {
                let line = String(cString: text).trimmingCharacters(in: .whitespacesAndNewlines)
                // The setting, and what "auto" came to; not ggml's kernel names.
                if (line.contains("flash_attn") || line.contains("Flash Attention")) && !line.hasPrefix("ggml_") && !flashAttentionLog.contains(line) {
                    flashAttentionLog.append(line)
                }
            }
            guard level.rawValue >= GGML_LOG_LEVEL_WARN.rawValue || ProcessInfo.processInfo.environment["CHECK_VERBOSE"] == "1",
                  let text else { return }
            fputs(text, stderr)
        }, nil)
        // The header alone says whether there is a layer to load, and refuses a guess before anything is.
        let guessing = try ModelShape(path: path).guesses(asked: asked)
        llama_backend_init()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        modelParams.load_mode = LLAMA_LOAD_MODE_MMAP
        modelParams.load_mtp = guessing
        model = try require(llama_model_load_from_file(path, modelParams), "could not load the model")
        vocabSize = Int(llama_vocab_n_tokens(llama_model_get_vocab(model)))
        let loaded = model
        let text = { (key: String) -> String? in
            var buffer = [CChar](repeating: 0, count: 64)
            guard llama_model_meta_val_str(loaded, key, &buffer, buffer.count) >= 0 else { return nil }
            return String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        }
        shape = try ModelShape(architecture: try require(text("general.architecture"), "the model has no architecture"),
                               vocabulary: vocabSize) { text($0).flatMap(Int.init) }
        width = Int(llama_model_n_embd(model))
        guard width == shape.width, Int(llama_model_n_layer(model)) == shape.layers else {
            throw CheckError("llama.cpp loaded \(llama_model_n_layer(model)) layers of width \(width), "
                + "not the \(shape.layers) of width \(shape.width) the header names")
        }

        var params = llama_context_default_params()
        params.n_ctx = contextTokens
        params.type_k = GGML_TYPE_F16
        params.type_v = GGML_TYPE_F16
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        params.n_threads = threadCount()
        params.n_threads_batch = threadCount()
        params.no_perf = true
        params.n_seq_max = 2  // Bismuth keeps a checkpoint in sequence 1
        params.kv_unified = true
        params.n_ubatch = microBatch
        params.n_rs_seq = rollbackSnapshots
        params.cb_eval = callback
        params.cb_eval_user_data = targetData
        target = try require(llama_init_from_model(model, params), "could not create the context")

        targetBatch = try require(llama_batch_ext_init(target), "no batch")
        guard guessing else {
            drafting = nil
            return
        }

        params.ctx_type = LLAMA_CONTEXT_TYPE_MTP
        params.ctx_other = target
        params.n_rs_seq = 0
        params.n_seq_max = 1
        params.n_ubatch = llama_n_ubatch(target)
        params.cb_eval_user_data = drafterData
        let drafter = try require(llama_init_from_model(model, params), "could not create the MTP context")
        drafting = (drafter, try require(llama_batch_ext_init(drafter), "no batch"))

        llama_set_embeddings_nextn(target, true, false)
        llama_set_embeddings_nextn(drafter, true, true)
        // Bismuth reads the hidden states from the device; the captures need them on the host.
        if !hostStates { _ = llama_set_embeddings_nextn_dev(target, true) }
    }

    deinit {
        llama_batch_ext_free(targetBatch)
        if let drafting {
            llama_batch_ext_free(drafting.batch)
            llama_free(drafting.context)
        }
        llama_free(target)
        llama_model_free(model)
        llama_backend_free()
    }

    /// The model's own top choice after row `row` of its last decode.
    func best(_ context: OpaquePointer, row: Int) throws -> llama_token {
        let scores = try logits(context, row: row)
        var top = 0
        for i in 1..<vocabSize where scores[i] > scores[top] { top = i }
        return llama_token(top)
    }

    /// `parseSpecial` reads markers such as <|im_start|> as the single tokens they are.
    func tokenize(_ text: String, parseSpecial: Bool = false) throws -> [llama_token] {
        var tokens = [llama_token](repeating: 0, count: text.utf8.count + 8)
        let count = llama_tokenize(llama_model_get_vocab(model), text, Int32(text.utf8.count), &tokens, Int32(tokens.count), false, parseSpecial)
        guard count > 0 else { throw CheckError("could not tokenize") }
        return Array(tokens[0..<Int(count)])
    }

    func clear() {
        llama_memory_clear(llama_get_memory(target), true)
        if let drafting { llama_memory_clear(llama_get_memory(drafting.context), true) }
    }

    /// Drops the model's positions from `position` on; false when it cannot go back that far.
    func rollBack(to position: Int) -> Bool {
        llama_memory_seq_rm(llama_get_memory(target), 0, llama_pos(position), -1)
    }

    /// Decodes on the model and waits for the GPU. `logits` asks for every row's scores, else only the last one's.
    func decode(_ tokens: [llama_token], at position: Int, allLogits: Bool) throws {
        llama_batch_ext_clear(targetBatch)
        for (i, token) in tokens.enumerated() {
            let index = llama_batch_ext_add_token(targetBatch, 0, token)
            guard index >= 0 else { throw CheckError("batch refused a token") }
            var pos = llama_pos(position + i)
            llama_batch_ext_set_pos(targetBatch, index, &pos)
            llama_batch_ext_set_output_logits(targetBatch, index, allLogits || i == tokens.count - 1)
        }
        guard llama_process(target, LLAMA_PROCESS_TYPE_DECODE, targetBatch) == 0 else { throw CheckError("decode failed") }
        llama_synchronize(target)
    }

    /// Runs the MTP context over `tokens`, each with the model's hidden state of the token before it.
    func draft(_ tokens: [llama_token], states: [[Float]], at position: Int, scores: Bool = true) throws {
        let (drafter, drafterBatch) = try draftingParts()
        llama_batch_ext_clear(drafterBatch)
        var flat = states.flatMap { $0 }
        try flat.withUnsafeMutableBufferPointer { rows in
            for (i, token) in tokens.enumerated() {
                let index = llama_batch_ext_add_token(drafterBatch, 0, token)
                guard index >= 0 else { throw CheckError("batch refused a token") }
                var pos = llama_pos(position + i)
                llama_batch_ext_set_pos(drafterBatch, index, &pos)
                llama_batch_ext_set_output_logits(drafterBatch, index, scores)
                let row = llama_embd(data: rows.base + i * width, n_rows: 1, n_embd: width)
                guard llama_batch_ext_set_embd_state(drafterBatch, index, row) else { throw CheckError("batch refused a state") }
            }
            guard llama_process(drafter, LLAMA_PROCESS_TYPE_DECODE, drafterBatch) == 0 else { throw CheckError("MTP decode failed") }
            llama_synchronize(drafter)
        }
    }

    func text(_ token: llama_token) -> [UInt8] {
        var bytes = [CChar](repeating: 0, count: 256)
        let count = llama_token_to_piece(llama_model_get_vocab(model), token, &bytes, Int32(bytes.count), 0, true)
        return bytes.prefix(Int(max(0, count))).map { UInt8(bitPattern: $0) }
    }

    func isEnd(_ token: llama_token) -> Bool { llama_vocab_is_eog(llama_model_get_vocab(model), token) }

    func logits(_ context: OpaquePointer, row: Int) throws -> UnsafeMutablePointer<Float> {
        try require(llama_get_logits_ith(context, Int32(row)), "no logits for row \(row)")
    }

    func hiddenState(row: Int) throws -> [Float] {
        let pointer = try require(llama_get_embeddings_nextn_ith(target, Int32(row)), "no hidden state for row \(row)")
        return Array(UnsafeBufferPointer(start: pointer, count: width))
    }
}
