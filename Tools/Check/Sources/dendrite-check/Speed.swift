import DendriteSpeed
import Foundation
import llama

/// llama.cpp's side of the speed comparison. What is measured, and how, is `DendriteSpeed`'s, which
/// `dendrite-proof speed` uses as well.
///
/// The context is Bismuth's (f16 cache, flash attention left to llama.cpp, its thread count) without what only guessing
/// needs, so that llama.cpp writes and reads at its best: no MTP context, no hidden states handed out, one sequence,
/// rollback snapshots only for the checks. The micro-batch is 512, the size of one of our steps; Bismuth takes 256 for
/// this model, which makes reading pass over the weights twice as often.
func speed(modelPath: String, parts: [SpeedPart], turn: Int, quick: Bool, rest: Double) throws {
    try requireGPULock()
    let plan = SpeedPlan(quick: quick)
    let first = plan.tokens()[0]
    var engine: LlamaSpeedEngine?
    let load = try watched("the load and the first step", limit: 120) {
        try milliseconds {
            let made = try LlamaSpeedEngine(path: modelPath, plan: plan,
                                            rollbackSnapshots: parts.contains(.check) ? plan.maxGuesses : 0)
            _ = try made.timedStep([first], allScored: false)
            engine = made
        }
    }
    guard let engine else { throw CheckError("nothing was loaded") }
    let run = SpeedRun(engine: engine, name: "llama", turn: turn, plan: plan, rest: rest) {
        print($0.jsonLine)
        fflush(stdout)
    }
    run.memory(parts[0], kind: .load, seconds: load / 1000)
    for part in parts {
        try run.run(part)
        run.memory(part, kind: .memory)
    }
}

/// `--part`: one part or a list of them, which one load serves, as `dendrite-proof speed` takes it.
func speedParts(_ text: String) throws -> [SpeedPart] {
    try text.split(separator: ",", omittingEmptySubsequences: false).map {
        guard let part = SpeedPart(rawValue: String($0)), part != .session6000 else {
            let taken = SpeedPart.allCases.filter { $0 != .session6000 }.map(\.rawValue).joined(separator: ", ")
            throw CheckError("--part takes \(taken), not '\($0)'")
        }
        return part
    }
}

final class LlamaSpeedEngine: SpeedEngine {
    private let model: OpaquePointer
    private let context: OpaquePointer
    private let batch: OpaquePointer
    private let vocabulary: Int
    private var position = 0

    init(path: String, plan: SpeedPlan, rollbackSnapshots: Int) throws {
        llama_log_set({ level, text, _ in
            guard level.rawValue >= GGML_LOG_LEVEL_WARN.rawValue, let text else { return }
            fputs(text, stderr)
        }, nil)
        llama_backend_init()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        modelParams.load_mode = LLAMA_LOAD_MODE_MMAP
        model = try require(llama_model_load_from_file(path, modelParams), "could not load the model")
        vocabulary = Int(llama_vocab_n_tokens(llama_model_get_vocab(model)))

        var params = llama_context_default_params()
        params.n_ctx = UInt32(plan.contextTokens)
        params.type_k = GGML_TYPE_F16
        params.type_v = GGML_TYPE_F16
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        params.n_threads = threadCount()
        params.n_threads_batch = threadCount()
        params.no_perf = true
        params.n_ubatch = UInt32(plan.stepTokens)
        params.n_rs_seq = UInt32(rollbackSnapshots)
        context = try require(llama_init_from_model(model, params), "could not create the context")
        batch = try require(llama_batch_ext_init(context), "no batch")
    }

    deinit {
        llama_batch_ext_free(batch)
        llama_free(context)
        llama_model_free(model)
        llama_backend_free()
    }

    /// The wall time ends with the scores on the host; the pick is what llama.cpp leaves to its caller, timed apart, as
    /// the plain search for the largest score.
    func step(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep {
        // The watchdog is set up outside the step's own clock.
        try watched("a step", limit: 60) { try timedStep(tokens, allScored: allScored) }
    }

    /// `step` without the watchdog, which the load has for itself.
    func timedStep(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep {
        let rows = allScored ? Array(tokens.indices) : [tokens.count - 1]
        var scores: [UnsafeMutablePointer<Float>] = []
        scores.reserveCapacity(rows.count)
        let wall = try milliseconds {
            llama_batch_ext_clear(batch)
            for (i, token) in tokens.enumerated() {
                let index = llama_batch_ext_add_token(batch, 0, token)
                guard index >= 0 else { throw CheckError("batch refused a token") }
                var pos = llama_pos(position + i)
                llama_batch_ext_set_pos(batch, index, &pos)
                llama_batch_ext_set_output_logits(batch, index, allScored || i == tokens.count - 1)
            }
            guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else { throw CheckError("decode failed") }
            llama_synchronize(context)
            for row in rows {
                scores.append(try require(llama_get_logits_ith(context, Int32(row)), "no logits for row \(row)"))
            }
        }
        var picks: [Int32] = []
        picks.reserveCapacity(rows.count)
        let pick = milliseconds {
            for row in scores {
                var top = 0
                for i in 1..<vocabulary where row[i] > row[top] { top = i }
                picks.append(Int32(top))
            }
        }
        position += tokens.count
        return SpeedStep(wallMs: wall, gpuMs: nil, extraMs: pick, picks: picks)
    }

    func keep(_ kept: Int, of rows: Int) throws {
        guard kept < rows else { return }
        position -= rows - kept
        guard llama_memory_seq_rm(llama_get_memory(context), 0, llama_pos(position), -1) else {
            throw CheckError("could not roll back \(rows - kept) tokens")
        }
    }

    func reset() {
        llama_memory_clear(llama_get_memory(context), true)
        // The clearing may run on the GPU; none of it belongs in the next step's time.
        llama_synchronize(context)
        position = 0
    }
}
