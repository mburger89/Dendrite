import Foundation
import llama

/// Runs a rebuilt piece on what a case captured, state included, and returns what it computed under the capture's names.
struct Replay {
    let file: ModelFile
    let metal: Metal

    init(modelPath: String) throws {
        file = try ModelFile(modelPath)
        metal = try Metal()
    }

    private func finish(_ g: Graph, _ steps: [String: Tensor], _ prefix: String, _ saved: CapturedCase,
                        _ wanted: [String]) throws -> [String: [Float]] {
        for name in wanted { g.keep(steps[name]!) }
        try g.allocate()
        try g.compute(metal)
        return try Dictionary(uniqueKeysWithValues: wanted.map { ("\(prefix).\($0)", try floats(steps[$0]!)) })
    }

    private func layerInput(_ g: Graph, _ saved: CapturedCase, _ name: String) throws -> Tensor {
        try g.input(GGML_TYPE_F32, [5120, saved.index.rows], try saved.values(name))
    }

    func deltaNet(_ saved: CapturedCase) throws -> [String: [Float]] {
        let weightStore = try Store(), cacheStore = try Store()
        let w = try Weights.load(file, LayerTensors.deltaNet(), copies: 1, into: weightStore, metal)[0]
        let cache = try DeltaCache(cacheStore)
        try cacheStore.allocate(metal)
        let replay = saved.has("0.pend_k") ? try saved.shape("0.pend_k")[0] : 0
        try restore(cache, from: saved, replay: replay)
        let g = try Graph(metal)
        var steps: [String: Tensor] = [:]
        let x = try layerInput(g, saved, "0.input")
        _ = try deltaNetLayer(g, w, x, cache, replay: replay, steps: &steps)
        return try finish(g, steps, "0", saved, ["qkv", "z", "decay", "gdn_out", "norm_gated", "attn_out", "ffn_out", "output", "state_out"])
    }

    private func attentionCache(_ saved: CapturedCase, layer: Int, _ store: Store) throws -> AttentionCache {
        let cache = try AttentionCache(store, cells: 1024)
        try store.allocate(metal)
        if saved.index.depth > 0 {
            upload(try saved.values("\(layer).state_k").map { Float16($0) }, to: cache.k)
            upload(try saved.values("\(layer).state_v").map { Float16($0) }, to: cache.v)
        }
        return cache
    }

    func attention(_ saved: CapturedCase) throws -> [String: [Float]] {
        let weightStore = try Store(), cacheStore = try Store()
        let w = try Weights.load(file, LayerTensors.attention(), copies: 1, into: weightStore, metal)[0]
        let cache = try attentionCache(saved, layer: 3, cacheStore)
        let g = try Graph(metal)
        var steps: [String: Tensor] = [:]
        let x = try layerInput(g, saved, "3.input")
        _ = try attentionLayer(g, w, x, cache, depth: saved.index.depth, try Rope(file), steps: &steps)
        return try finish(g, steps, "3", saved, ["qg", "attn_pregate", "attn_out", "ffn_out", "output"])
    }

    func mtp(_ saved: CapturedCase) throws -> [String: [Float]] {
        let weightStore = try Store(), cacheStore = try Store(), embeddingStore = try Store()
        let w = try Weights.load(file, LayerTensors.mtp, copies: 1, into: weightStore, metal)[0]
        let embeddings = try Weights.load(file, ["token_embd.weight"], copies: 1, into: embeddingStore, metal)[0]["token_embd.weight"]
        let cache = try attentionCache(saved, layer: 64, cacheStore)
        let g = try Graph(metal)
        var steps: [String: Tensor] = [:]
        let h = try layerInput(g, saved, "64.h")
        _ = try mtpLayer(g, w, embeddings: embeddings, tokens: saved.index.tokens, h: h, cache,
                         depth: saved.index.depth, try Rope(file), steps: &steps)
        return try finish(g, steps, "64", saved, ["input", "attn_pregate", "output", "head_norm"])
    }

    func output(_ saved: CapturedCase) throws -> [String: [Float]] {
        let weightStore = try Store()
        let w = try Weights.load(file, LayerTensors.output, copies: 1, into: weightStore, metal)[0]
        // Only the rows whose scores were saved.
        let all = try saved.values("output.input")
        let rows = saved.index.logitRows
        let g = try Graph(metal)
        let x = try g.input(GGML_TYPE_F32, [5120, rows.count], rows.flatMap { all[$0 * 5120..<($0 + 1) * 5120] })
        var steps: [String: Tensor] = [:]
        _ = outputTable(g, w, x, steps: &steps)
        return try finish(g, steps, "output", saved, ["logits"])
    }
}

/// Puts a case's delta-net state into the cache, with the first `replay` of its pending tokens to be run again.
func restore(_ cache: DeltaCache, from saved: CapturedCase, replay: Int) throws {
    // The window sits after the columns that are replayed.
    let window = try saved.values("0.state_conv")
    window.withUnsafeBytes { ggml_backend_tensor_set(cache.conv, $0.baseAddress, replay * DeltaCache.channels * 4, $0.count) }
    upload(try saved.values("0.state_recurrent"), to: cache.state)
    guard replay > 0 else { return }
    for (name, tensor, offset) in [("0.pend_k", cache.k, 0), ("0.pend_v", cache.v, 0), ("0.pend_decay", cache.decayBeta, 0),
                                   ("0.pend_beta", cache.decayBeta, DeltaCache.slots * 48)] {
        let values = try saved.values(name)
        values.withUnsafeBytes { ggml_backend_tensor_set(tensor, $0.baseAddress, offset * 4, $0.count) }
    }
}
