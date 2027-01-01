import Accelerate
import DendriteQwen
import DendriteSpeed
import Foundation
import llama

/// llama.cpp's side of the comparison of whole replies with guessing: its two contexts behind the protocol of our own
/// writing loop, so that the planner, the limits, the following and the timing are the very same code.
///
/// With `copying` the context has no guessing layer, for any of the files, and scores as many rows as a round drafts;
/// `copies` then does the drafting.
///
/// The model's context is that of `speed`, and the MTP layer is driven as Bismuth's `MTPDrafter` drives it: the hidden
/// states stay on the device, following a round's tokens is only queued until its last state is asked back, and nothing
/// is synchronized that need not be.
final class LlamaGuessingModel: SteppedModel {
    struct Step: ScoredStep {
        let topTokens: [Int32] = []
        let context: OpaquePointer
        let sampler: UnsafeMutablePointer<llama_sampler>
        /// The batch index of each scored row.
        let rows: [Int]
        let vocabulary: Int
        let onPick: ((Int32, UnsafeBufferPointer<Float>) -> Void)?

        func ownPick(row: Int) throws -> Int32? {
            _ = try require(llama_get_logits_ith(context, Int32(rows[row])), "no logits for row \(row)")
            let token = llama_sampler_sample(sampler, context, Int32(rows[row]))
            onPick?(token, scores(row: row))
            return token
        }

        func scores(row: Int) -> UnsafeBufferPointer<Float> {
            UnsafeBufferPointer(start: llama_get_logits_ith(context, Int32(rows[row])), count: vocabulary)
        }
    }

    let maxRows: Int, contextTokens: Int, maxGuesses: Int
    private(set) var position = 0
    var canGuess: Bool { drafter != nil }

    private let model: OpaquePointer
    private let context: OpaquePointer
    private let batch: OpaquePointer
    private let drafter: (context: OpaquePointer, batch: OpaquePointer)?
    private let vocabulary: Int
    private let width: Int
    /// The free row of the model's device buffer, where the saved state goes before a follow.
    private let stateRow: Int
    /// The model's hidden state of the last followed token; zeros when there is none.
    private var state: [Float]
    private var sampler: UnsafeMutablePointer<llama_sampler>?
    /// The last step's tokens and where they begin, until the guessing layer has followed those that stayed.
    private var last: (tokens: [Int32], start: Int)?
    let endOfText: Set<Int32>
    /// What drafts when the model does not: llama.cpp's way of copying.
    let copies: (any CopySource)?
    /// Told every pick and the scores it was made from, to check the picks.
    var onPick: ((Int32, UnsafeBufferPointer<Float>) -> Void)?
    private let chatFormat: ChatFormat
    private let startToken: Int32?

    /// `guesses` is the most of them in a round, and also how far the model can roll back. They come from the MTP
    /// layer, unless `copying` is given; without it 0 loads no MTP layer.
    init(path: String, plan: GuessPlan, guesses: Int, copying: CopyingMethod? = nil) throws {
        let shape = try ModelShape(path: path)
        let drafts = guesses > 0 && copying == nil
        if drafts { _ = try shape.guesses(asked: true) }
        chatFormat = shape.architecture.chatFormat
        copies = copying?.source()
        llama_log_set({ level, text, _ in
            guard level.rawValue >= GGML_LOG_LEVEL_WARN.rawValue, let text else { return }
            fputs(text, stderr)
        }, nil)
        llama_backend_init()

        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        modelParams.load_mode = LLAMA_LOAD_MODE_MMAP
        modelParams.load_mtp = drafts
        model = try require(llama_model_load_from_file(path, modelParams), "could not load the model")
        let words = llama_model_get_vocab(model)
        vocabulary = Int(llama_vocab_n_tokens(words))
        endOfText = Set((0..<Int32(vocabulary)).filter { llama_vocab_is_eog(words, $0) })
        startToken = dendrite_check.startToken(words)
        width = Int(llama_model_n_embd_nextn(model))

        var params = llama_context_default_params()
        params.n_ctx = UInt32(plan.contextTokens)
        params.type_k = GGML_TYPE_F16
        params.type_v = GGML_TYPE_F16
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO
        params.n_threads = threadCount()
        params.n_threads_batch = threadCount()
        params.no_perf = true
        params.n_ubatch = UInt32(plan.stepTokens)
        params.n_rs_seq = UInt32(guesses)
        context = try require(llama_init_from_model(model, params), "could not create the context")
        batch = try require(llama_batch_ext_init(context), "no batch")

        if drafts {
            params.ctx_type = LLAMA_CONTEXT_TYPE_MTP
            params.ctx_other = context
            params.n_rs_seq = 0
            params.n_seq_max = 1
            params.n_ubatch = llama_n_ubatch(context)
            params.kv_unified = true
            let second = try require(llama_init_from_model(model, params), "could not create the MTP context")
            drafter = (second, try require(llama_batch_ext_init(second), "no batch"))
            llama_set_embeddings_nextn(context, true, false)
            llama_set_embeddings_nextn(second, true, true)
            guard llama_set_embeddings_nextn_dev(context, true), llama_set_ctx_state_src(second, context) else {
                throw CheckError("the hidden states cannot stay on the device")
            }
        } else {
            drafter = nil
        }
        maxGuesses = guesses
        maxRows = plan.stepTokens
        contextTokens = Int(llama_n_ctx(context))
        stateRow = Int(llama_n_batch(context))
        state = [Float](repeating: 0, count: width)
    }

    deinit {
        if let drafter {
            llama_set_ctx_state_src(drafter.context, nil)
            llama_set_embeddings_nextn_dev(context, false)
            llama_batch_ext_free(drafter.batch)
            llama_free(drafter.context)
        }
        if let sampler { llama_sampler_free(sampler) }
        llama_batch_ext_free(batch)
        llama_free(context)
        llama_model_free(model)
        llama_backend_free()
    }

    /// A prompt as this file's chat format writes it, with the start token once if the vocabulary wants one.
    func promptTokens(_ prompt: ReplyPrompt) throws -> [Int32] {
        let tokens = (startToken.map { [$0] } ?? []) + (try tokenize(prompt.chat(for: chatFormat)))
        try requireStart(tokens, startToken, prompt.kind)
        return tokens
    }

    /// `parse_special` reads markers such as <|im_start|> as the single tokens they are.
    func tokenize(_ text: String) throws -> [Int32] {
        var tokens = [Int32](repeating: 0, count: text.utf8.count + 8)
        let count = llama_tokenize(llama_model_get_vocab(model), text, Int32(text.utf8.count), &tokens,
                                   Int32(tokens.count), false, true)
        guard count > 0 else { throw CheckError("could not tokenize") }
        return Array(tokens[0..<Int(count)])
    }

    func bytes(of token: Int32) -> [UInt8] {
        var bytes = [CChar](repeating: 0, count: 256)
        let count = llama_token_to_piece(llama_model_get_vocab(model), token, &bytes, Int32(bytes.count), 0, true)
        return bytes.prefix(Int(max(0, count))).map { UInt8(bitPattern: $0) }
    }

    /// llama.cpp's sampler for the next reply, in its own order: top-k, top-p, temperature, draw. No penalties, as our
    /// side has none.
    func sample(_ sampling: GuessPlan.Sampling, seed: UInt32) throws {
        if let sampler { llama_sampler_free(sampler) }
        let chain = try require(llama_sampler_chain_init(llama_sampler_chain_default_params()), "no sampler")
        sampler = chain
        guard sampling.temperature > 0 else {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
            return
        }
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(Int32(sampling.topK)))
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(sampling.topP, 1))
        llama_sampler_chain_add(chain, llama_sampler_init_temp(sampling.temperature))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(seed))
    }

    func reset() {
        llama_memory_clear(llama_get_memory(context), true)
        llama_synchronize(context)
        if let drafter {
            llama_memory_clear(llama_get_memory(drafter.context), true)
            llama_synchronize(drafter.context)
        }
        position = 0
        last = nil
        state = [Float](repeating: 0, count: width)
    }

    /// With scores asked for, waits for them, as our step does; so the caller's clock sees what the step took.
    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        let sampler = try require(sampler, "no sampler was set")
        llama_batch_ext_clear(batch)
        var rows: [Int] = []
        for (i, token) in tokens.enumerated() {
            let index = llama_batch_ext_add_token(batch, 0, token)
            guard index >= 0 else { throw CheckError("batch refused a token") }
            var pos = llama_pos(position + i)
            llama_batch_ext_set_pos(batch, index, &pos)
            let scored = switch scores {
            case .none: false
            case .last: i == tokens.count - 1
            case .all: true
            }
            llama_batch_ext_set_output_logits(batch, index, scored)
            if scored { rows.append(i) }
        }
        guard llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch) == 0 else { throw CheckError("decode failed") }
        if !rows.isEmpty { llama_synchronize(context) }
        last = (tokens, position)
        position += tokens.count
        return Step(context: context, sampler: sampler, rows: rows, vocabulary: vocabulary, onPick: onPick)
    }

    func keep(_ accepted: Int) throws {
        guard let step = last, accepted < step.tokens.count else { return }
        position = step.start + accepted
        guard llama_memory_seq_rm(llama_get_memory(context), 0, llama_pos(position), -1) else {
            throw CheckError("could not roll back the model")
        }
        last?.tokens.removeLast(step.tokens.count - accepted)
    }

    /// The guessing layer takes in the last step's tokens that stayed, each with the model's state of the one before.
    func settle() throws {
        guard let drafter, let (tokens, start) = last else { return }
        last = nil
        guard llama_set_embeddings_nextn_rows(context, Int64(stateRow), 1, state) else {
            throw CheckError("could not hand the state to the MTP layer")
        }
        llama_batch_ext_clear(drafter.batch)
        for (k, token) in tokens.enumerated() {
            let index = llama_batch_ext_add_token(drafter.batch, 0, token)
            guard index >= 0 else { throw CheckError("batch refused a token") }
            var pos = llama_pos(start + k)
            llama_batch_ext_set_pos(drafter.batch, index, &pos)
            guard llama_batch_ext_set_embd_state_row(drafter.batch, index, Int32(k == 0 ? stateRow : k - 1)) else {
                throw CheckError("batch refused a state")
            }
        }
        guard llama_process(drafter.context, LLAMA_PROCESS_TYPE_DECODE, drafter.batch) == 0,
              llama_get_embeddings_nextn_rows(context, Int64(tokens.count - 1), 1, &state) else {
            throw CheckError("the MTP layer could not follow")
        }
    }

    /// One decode of the MTP layer a guess; the chain is removed again.
    func draft(after token: Int32, count: Int) throws -> [Int32] {
        let count = min(count, contextTokens - position - 1)
        guard let drafter, count > 0 else { return [] }
        var guesses: [Int32] = []
        var token = token
        var hidden = state
        while guesses.count < count {
            llama_batch_ext_clear(drafter.batch)
            let index = llama_batch_ext_add_token(drafter.batch, 0, token)
            guard index >= 0 else { throw CheckError("batch refused a token") }
            var pos = llama_pos(position + guesses.count)
            llama_batch_ext_set_pos(drafter.batch, index, &pos)
            llama_batch_ext_set_output_logits(drafter.batch, index, true)
            let decoded = hidden.withUnsafeMutableBufferPointer { row -> Bool in
                let state = llama_embd(data: row.baseAddress, n_rows: 1, n_embd: width)
                return llama_batch_ext_set_embd_state(drafter.batch, index, state)
                    && llama_process(drafter.context, LLAMA_PROCESS_TYPE_DECODE, drafter.batch) == 0
            }
            guard decoded else { throw CheckError("MTP decode failed") }
            let logits = try require(llama_get_logits_ith(drafter.context, index), "no guess from the MTP layer")
            var best: Float = 0
            var top: vDSP_Length = 0
            vDSP_maxvi(logits, 1, &best, &top, vDSP_Length(vocabulary))
            token = Int32(top)
            guesses.append(token)
            if guesses.count < count {
                let next = try require(llama_get_embeddings_nextn_ith(drafter.context, index), "no state from the MTP layer")
                hidden.withUnsafeMutableBufferPointer { $0.baseAddress?.update(from: next, count: width) }
            }
        }
        guard llama_memory_seq_rm(llama_get_memory(drafter.context), 0, llama_pos(position), -1) else {
            throw CheckError("could not roll back MTP")
        }
        return guesses
    }
}

/// What one arm of the comparison follows: the prompts the numbers point into, and the replies.
func followed(texts path: String, arm: GuessArm, mode: ReplyMode, copyPrompts: String, modelBytes: Int? = nil) throws
    -> (prompts: [ReplyPrompt], texts: GivenTexts) {
    guard arm == .copy else { return (ReplyPrompt.all, try GivenTexts.read(path, mode: mode)) }
    guard mode == .greedy else { throw CheckError("the copying arm follows greedy replies only") }
    let copies = try CopyingReplies.read(replies: path, prompts: copyPrompts)
    if let modelBytes { try copies.requireModel(bytes: modelBytes) }
    return (copies.prompts, copies.texts)
}

/// One turn of llama.cpp's side of the whole-reply comparison, one JSON line for each reply. The arm `copy` needs
/// `copying`, and its `texts` is a copy-replies.json, whose prompts are in `copyPrompts`.
func guessSpeed(modelPath: String, texts path: String, arm: GuessArm, mode: ReplyMode, turn: Int, quick: Bool,
                prompts chosen: [Int]?, copying: CopyingMethod? = nil,
                copyPrompts: String = "Tests/Fixtures/copy-prompts.json", rest: Double? = nil) throws {
    guard (arm == .copy) == (copying != nil) else { throw CheckError("--arm copy goes with --copy, and only it does") }
    try requireGPULock()
    let plan = GuessPlan(quick: quick, rest: rest)
    let prompts = chosen ?? plan.prompts(arm)
    let bytes = try modelInfo(path: modelPath, shape: ModelShape(path: modelPath)).bytes
    let (all, texts) = try followed(texts: path, arm: arm, mode: mode, copyPrompts: copyPrompts, modelBytes: bytes)
    guard prompts.allSatisfy(all.indices.contains) else { throw CheckError("--prompts takes 0 to \(all.count - 1)") }
    let atMost = switch arm {
    case .guess: plan.maxGuesses
    case .four: plan.fourGuesses
    case .plain: 0
    case .copy: plan.copyGuesses
    }
    var loaded: LlamaGuessingModel?
    let load = try watched("the load", limit: 120) {
        try milliseconds {
            let made = try LlamaGuessingModel(path: modelPath, plan: plan, guesses: atMost, copying: copying)
            try made.sample(plan.sampling(.greedy, thinking: false), seed: plan.timedSeed)
            _ = try made.step([0], scores: .last)
            loaded = made
        }
    }
    guard let model = loaded else { throw CheckError("nothing was loaded") }
    // Every prompt is checked before the first is timed.
    let asked = try Dictionary(uniqueKeysWithValues: prompts.map { index in
        (index, try texts.reply(index, promptTokens: model.promptTokens(all[index])))
    })
    func writer(_ copies: (any CopySource)?) -> FollowingWriter {
        FollowingWriter(guessing: arm.usesGuessingLayer, atMost: arm.usesGuessingLayer ? atMost : 0, copies: copies)
    }

    func write(_ writer: FollowingWriter, _ index: Int, limit: Int) throws -> MeasuredReply {
        let given = try require(asked[index], "prompt \(index) was not prepared")
        let sampling = plan.sampling(mode, thinking: all[index].thinking)
        try model.sample(sampling, seed: plan.timedSeed)
        // The settings are only checked by the loop: the engine picks with its own sampler.
        let reply = try watched("a reply", limit: 250) {
            try writer.write(model, prompt: given.promptTokens, settings: SamplerSettings(temperature: 0), limit: limit,
                             given: given.tokens, bytes: model.bytes(of:), endOfText: model.endOfText)
        }
        let expected = Array(given.tokens.prefix(limit))
        guard reply.tokens == expected else {
            throw CheckError("prompt \(index): wrote \(reply.tokens.count) tokens, not the given \(expected.count)")
        }
        return MeasuredReply(
            tokens: expected.count - 1, seconds: reply.statistics.writeSeconds,
            readSeconds: reply.statistics.readSeconds, promptTokens: given.promptTokens.count, differing: reply.differing,
            rounds: reply.rounds.map {
                .init(guesses: $0.guesses, kept: $0.kept, draftMs: $0.draftMs, checkMs: $0.checkMs, ms: $0.ms)
            })
    }

    let run = GuessSpeedRun(engine: "llama", arm: arm, mode: mode, turn: turn, plan: plan, copying: copying?.name,
                            asked: all) {
        print($0.jsonLine)
        fflush(stdout)
    }
    let kept = writer(model.copies)
    try run.run(prompts: prompts, loadSeconds: load / 1000, warmUp: {
        _ = try write(writer(copying?.source()), prompts[0], limit: plan.warmUpTokens)
    }, reply: { try write(kept, $0, limit: plan.limit(arm)) })
}

/// Writes each prompt's reply once with llama.cpp alone, to be followed by both engines in the timed runs.
func guessTexts(modelPath: String, out: URL, mode: ReplyMode, quick: Bool) throws {
    let plan = GuessPlan(quick: quick)
    let model = try LlamaGuessingModel(path: modelPath, plan: plan, guesses: 0)
    let writer = FollowingWriter(guessing: false)
    var texts = GivenTexts(mode: mode, replies: [])
    for index in plan.prompts(.guess) {
        let prompt = try model.promptTokens(ReplyPrompt.all[index])
        try model.sample(plan.sampling(mode, thinking: ReplyPrompt.all[index].thinking), seed: plan.textSeed)
        let reply = try watched("writing prompt \(index)", limit: 250) {
            try writer.write(model, prompt: prompt, settings: SamplerSettings(temperature: 0), limit: plan.limit,
                             given: nil, bytes: model.bytes(of:), endOfText: model.endOfText)
        }
        texts.replies.append(GivenReply(prompt: index, promptTokens: prompt, tokens: reply.tokens))
        fputs("prompt \(index), \(ReplyPrompt.all[index].kind): \(reply.tokens.count) tokens\n", stderr)
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = .sortedKeys
    try encoder.encode(texts).write(to: out, options: .atomic)
}

/// The rounds of llama.cpp's methods on followed replies, without a model: as `dendrite-proof copy-rounds` for ours.
func copyRounds(replies: [String], methods: [String], prompts: [Int], copyPrompts: String) throws {
    let files = try replies.map { (path: $0, texts: try CopyingReplies.read(replies: $0, prompts: copyPrompts).texts) }
    for line in try CopyRoundsReport.lines(settings: methods, files: files, prompts: prompts, rounds: { setting, reply in
        try dryRounds(prompt: reply.promptTokens, given: reply.tokens, copies: CopyingMethod(setting).source())
            .map { [$0.guesses, $0.kept] }
    }) {
        print(line)
    }
}
