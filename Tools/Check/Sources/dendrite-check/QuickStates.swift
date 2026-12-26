import Foundation
import llama

/// Collects what the MTP layer hands to the output table, to measure approximate output heads (`QuickEval`).

/// One scored row of a chain of guesses; its state is row `i` of `states.f32`.
struct QuickRow: Codable {
    var kind: String
    var text: Int
    var position: Int
    /// 1 to 4: which guess of the chain.
    var guess: Int
    /// The token the text really has here.
    var real: Int
    /// Every earlier guess of the chain was the text's token.
    var onText: Bool
    /// llama.cpp's two best tokens and their scores.
    var top: [Int]
    var scores: [Float]
}

/// A text to guess over: the whole of it, and the first position a chain starts at.
struct QuickText: Codable {
    var kind: String
    var tokens: [Int32]
    var first: Int
}

private let moreLanguages: [Prompt] = [
    Prompt(kind: "French", system: nil, user: "Explique en plusieurs paragraphes comment fonctionne un marché de village le samedi matin : qui arrive en premier, ce qu'on y vend selon la saison, et pourquoi les habitants y tiennent. Réponds en français."),
    Prompt(kind: "Chinese", system: nil, user: "请用几个段落介绍如何在家里做手擀面：和面、醒面、擀面和煮面的步骤，以及新手常犯的错误。请用中文回答。"),
]

/// Requests for the independent test of the head: none of them was used to choose it.
private let freshPrompts: [Prompt] = [
    Prompt(kind: "Japanese", system: nil, user: "週末に古い町を歩く一日の旅行記を、いくつかの段落で書いてください。駅、商店街、神社、喫茶店の様子を入れて、日本語で答えてください。"),
    Prompt(kind: "Chinese", system: nil, user: "请写一篇几段的说明文，解释潮汐是怎样形成的，为什么有大潮和小潮，以及渔民怎样利用潮汐。请用中文回答。"),
    Prompt(kind: "Spanish", system: nil, user: "Explica en varios párrafos cómo organizar una huerta comunitaria en un barrio: el terreno, el reparto de tareas, el riego y los conflictos habituales. Responde en español."),
    Prompt(kind: "German", system: nil, user: "Schreibe eine Geschichte in etwa fünf Absätzen über einen Buchbinder, der in einem alten Einband eine Landkarte findet. Antworte auf Deutsch."),
    Prompt(kind: "Korean", system: nil, user: "처음 자전거로 출퇴근하려는 사람을 위해 준비물, 길 고르기, 안전 수칙, 정비 방법을 여러 문단으로 설명해 주세요. 한국어로 답해 주세요."),
    Prompt(kind: "Russian", system: nil, user: "Напишите в нескольких абзацах, как устроена работа городской библиотеки в течение одного дня: кто приходит, что делают сотрудники и какие бывают неожиданности. Отвечайте по-русски."),
    Prompt(kind: "prose", system: nil, user: "Write an essay of several paragraphs about why people keep paper diaries, what they put in them and what they leave out."),
    Prompt(kind: "Python code", system: nil, user: "Write a Python module that reads a CSV file of bank transactions, groups them by month and category, and prints a report. Include type hints, error handling and unit tests."),
    Prompt(kind: "Rust code", system: nil, user: "Write a small Rust library with a thread-safe job queue that has priorities, a worker pool and graceful shutdown, with documentation comments and tests."),
    Prompt(kind: "thinking", system: nil, user: "Four friends share a taxi and a dinner. The taxi cost 48 and was used by three of them; the dinner cost 132, of which one person's share is half of the others'. Work out carefully who owes what.", thinking: true),
]

/// One sampled reply with Bismuth's chat settings for the model: top-k 20, then top-p, then temperature, with a presence
/// penalty of 1.5 over the last 64 tokens, the prompt's last ones among them.
private func sampler(_ prompt: Prompt, seed: UInt32, vocabulary: Int) throws -> UnsafeMutablePointer<llama_sampler> {
    let chain = try require(llama_sampler_chain_init(llama_sampler_chain_default_params()), "no sampler")
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(Int32(vocabulary), 64, 1, 0, 1.5))
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(20))
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(prompt.thinking ? 0.95 : 0.8, 1))
    llama_sampler_chain_add(chain, llama_sampler_init_temp(prompt.thinking ? 0.6 : 0.7))
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed))
    return chain
}

/// Each prompt's answer, greedy or sampled with each of `seeds`; saved so that the guessing can run in a hold of its own.
func quickWrite(modelPath: String, out: URL, limit: Int, fresh: Bool, seeds: [UInt32]) throws {
    try requireStudyFile(modelPath)
    let model = try FullModel(path: modelPath, microBatch: 256, hostStates: true, guessing: true)
    var texts: [QuickText] = []
    let chosen = fresh ? freshPrompts : prompts + moreLanguages
    let runs: [(Prompt, UInt32?)] = seeds.isEmpty ? chosen.map { ($0, nil) } : seeds.flatMap { seed in chosen.map { ($0, seed) } }
    for (prompt, seed) in runs {
        model.clear()
        let chain = try seed.map { try sampler(prompt, seed: $0, vocabulary: model.vocabSize) }
        defer { chain.map { llama_sampler_free($0) } }
        var tokens = try model.tokenize(prompt.chat, parseSpecial: true)
        let promptTokens = tokens.count
        try model.decode(tokens, at: 0, allLogits: false)
        var row = promptTokens - 1
        if let chain { for token in tokens.suffix(64) { llama_sampler_accept(chain, token) } }
        while tokens.count - promptTokens < limit {
            // Only the last row of a decode has scores, and it is always asked for by its place in the batch.
            let next = try chain.map { llama_sampler_sample($0, model.target, Int32(row)) } ?? model.best(model.target, row: row)
            tokens.append(next)
            if model.isEnd(next) { break }
            try model.decode([next], at: tokens.count - 1, allLogits: false)
            row = 0
        }
        texts.append(QuickText(kind: seed.map { "\(prompt.kind), seed \($0)" } ?? prompt.kind, tokens: tokens, first: promptTokens - 1))
        fputs("\(prompt.kind): \(tokens.count - promptTokens) written\n", stderr)
        try JSONEncoder().encode(texts).write(to: out.appendingPathComponent("written.json"))
    }
}

private struct ReferenceTokens: Decodable { var texts: [String: [Int32]] }

/// Chains of `depth` guesses as Bismuth drafts them: each further guess is fed the one before and the layer's own state.
/// With `forced`, each further guess is fed the text's token instead, so that the states are those along the text itself.
func quickStates(modelPath: String, reference: URL?, out: URL, depth: Int = 4, referencePositions: Int, forced: Bool) throws {
    var texts = try JSONDecoder().decode([QuickText].self, from: Data(contentsOf: out.appendingPathComponent("written.json")))
    let fixed = try reference.map { try JSONDecoder().decode(ReferenceTokens.self, from: Data(contentsOf: $0.appendingPathComponent("tokens.json"))) }
    let kinds = ["code": "code", "english": "English prose", "german": "German", "data": "structured data"]
    for name in textNames where fixed != nil {
        texts.append(QuickText(kind: try require(kinds[name], "no kind"), tokens: try require(fixed?.texts[name], "no \(name)"), first: 0))
    }
    try requireStudyFile(modelPath)
    let model = try FullModel(path: modelPath, microBatch: 256, hostStates: true, guessing: true)
    let stateFile = out.appendingPathComponent("states.f32")
    FileManager.default.createFile(atPath: stateFile.path, contents: nil)
    let handle = try FileHandle(forWritingTo: stateFile)
    var rows: [QuickRow] = []
    for (number, text) in texts.enumerated() {
        model.clear()
        let tokens = text.tokens
        var states: [[Float]] = []
        for start in stride(from: 0, to: tokens.count, by: 64) {
            let part = Array(tokens[start..<min(start + 64, tokens.count)])
            try model.decode(part, at: start, allLogits: true)
            for row in part.indices { states.append(try model.hiddenState(row: row)) }
        }
        let zeros = [Float](repeating: 0, count: model.width)
        func before(_ p: Int) -> [Float] { p == 0 ? zeros : states[p - 1] }
        let end = tokens.count - depth
        // A reference text is long: its positions are spread over all of it.
        let step = text.first == 0 ? max(1, end / referencePositions) : 1
        if text.first > 0 {
            try model.draft(Array(tokens[0..<text.first]), states: (0..<text.first).map(before), at: 0, scores: false)
        }
        for p in text.first..<end {
            if (p - text.first) % step == 0 {
                var token = tokens[p]
                var state = before(p)
                var onText = true
                for k in 0..<depth {
                    try model.draft([token], states: [state], at: p + k)
                    let scores = UnsafeBufferPointer(start: try model.logits(try model.drafter(), row: 0), count: model.vocabSize)
                    let top = try bestTokens(scores, count: 2)
                    let pointer = try require(llama_get_embeddings_nextn_ith(try model.drafter(), 0), "no state from the MTP layer")
                    state = Array(UnsafeBufferPointer(start: pointer, count: model.width))
                    try state.withUnsafeBytes { try handle.write(contentsOf: Data($0)) }
                    let real = Int(tokens[p + k + 1])
                    rows.append(QuickRow(kind: text.kind, text: number, position: p, guess: k + 1, real: real, onText: onText,
                                         top: top.map(\.id), scores: top.map(\.score)))
                    onText = onText && top[0].id == real
                    token = forced ? llama_token(real) : llama_token(top[0].id)
                }
                guard llama_memory_seq_rm(llama_get_memory(try model.drafter()), 0, llama_pos(p), -1) else { throw CheckError("could not roll back MTP") }
            }
            try model.draft([tokens[p]], states: [before(p)], at: p, scores: false)
        }
        try JSONEncoder().encode(rows).write(to: out.appendingPathComponent("rows.json"))
        fputs("\(number) \(text.kind): \(rows.count) rows so far\n", stderr)
    }
    try handle.close()
}
