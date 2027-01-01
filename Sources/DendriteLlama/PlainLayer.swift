import DendriteGGUF
import DendriteMetal
import DendriteModel
import DendriteOps
import Metal

/// The kernels and the working memory of a plain model's layers, all of which are alike. One serves all the layers, one
/// step at a time.
package final class PlainWorkspace {
    /// The values a test can compare, as they lie in the buffers after a step.
    package enum Step: String, CaseIterable, Sendable {
        /// `q` is what the query matrix gives, `queries` the queries that attention reads.
        case attnNorm = "attn_norm", q, queries, attended, attnOut = "attn_out", attnResidual = "attn_residual"
        case postNorm = "post_norm", ffnGate = "ffn_gate", ffnUp = "ffn_up", ffnSwiglu = "ffn_swiglu"
        case ffnOut = "ffn_out"
    }

    package let configuration: LlamaConfiguration
    package let maxTokens: Int
    package var maxRows: Int { base.maxRows }
    let base: SharedWorkspace
    let prepare: QueryKeyPrepare
    let attention: Attention
    let q, queries, attended, kRaw, vRaw: any MTLBuffer

    /// The lengths of the workspace's own buffers. `q` and `attended` are alike, as are `kRaw` and `vRaw`.
    private static func lengths(configuration: LlamaConfiguration, maxRows: Int)
        -> (query: Int, queries: Int, key: Int) {
        let shape = configuration.shape
        func rows(_ columns: Int) -> Int { SharedWorkspace.rowsBytes(maxRows: maxRows, columns: columns) }
        return (rows(shape.queryHeads * shape.headWidth), Attention.queryBytes(rows: maxRows, shape: shape),
                rows(shape.kvHeads * shape.headWidth))
    }

    /// What all the workspace's buffers take, those of the shared one among them.
    static func bytes(configuration: LlamaConfiguration, maxTokens: Int, maxRows: Int) -> Int {
        let lengths = lengths(configuration: configuration, maxRows: maxRows), shape = configuration.shape
        return SharedWorkspace.bytes(width: configuration.width, feedForwardWidth: configuration.feedForwardWidth,
                                     maxRows: maxRows)
            + PositionTable.bytes(shape: shape, maxTokens: maxTokens, scalesQueries: configuration.queryScale != nil)
            + Attention.bytes(shape: shape, maxRows: maxRows)
            + 2 * lengths.query + lengths.queries + 2 * lengths.key
    }

    package convenience init(gpu: GPU, configuration: LlamaConfiguration, maxTokens: Int, maxRows: Int = 512,
                            tuning: AttentionTuning? = nil) throws {
        try self.init(gpu: gpu, configuration: configuration, maxTokens: maxTokens, maxRows: maxRows, tuning: tuning,
                      scalesQueries: true)
    }

    /// Without `scalesQueries`, the file's scale on the queries is left out (see `LlamaModel`).
    init(gpu: GPU, configuration: LlamaConfiguration, maxTokens: Int, maxRows: Int, tuning: AttentionTuning?,
         scalesQueries: Bool) throws {
        self.configuration = configuration
        self.maxTokens = maxTokens
        base = try SharedWorkspace(gpu: gpu, width: configuration.width,
                                   feedForwardWidth: configuration.feedForwardWidth, maxRows: maxRows)
        let shape = configuration.shape
        // One table for the model: YaRN and the file's factors cost nothing in a step.
        let positions = try PositionTable(gpu: gpu, shape: shape, base: configuration.base, arithmetic: .exact,
                                          maxTokens: maxTokens, stretch: configuration.stretch,
                                          queryScale: scalesQueries ? configuration.queryScale : nil)
        prepare = try QueryKeyPrepare(gpu: gpu, shape: shape, positions: positions,
                                      hasBiases: configuration.hasBiases)
        attention = try Attention(gpu: gpu, shape: shape, maxRows: maxRows, tuning: tuning)
        let lengths = Self.lengths(configuration: configuration, maxRows: maxRows)
        q = try gpu.buffer(bytes: lengths.query)
        attended = try gpu.buffer(bytes: lengths.query)
        queries = try gpu.buffer(bytes: lengths.queries)
        kRaw = try gpu.buffer(bytes: lengths.key)
        vRaw = try gpu.buffer(bytes: lengths.key)
    }

    /// How many values a row of this step has.
    package func columns(_ step: Step) -> Int {
        let shape = configuration.shape
        return switch step {
        case .q, .queries, .attended: shape.queryHeads * shape.headWidth
        case .attnNorm, .attnOut, .attnResidual, .postNorm, .ffnOut: configuration.width
        case .ffnGate, .ffnUp, .ffnSwiglu: configuration.feedForwardWidth
        }
    }

    /// The buffer of one step. `queries` is the exception to row after row: it lies as `QueryKeyPrepare.queryOffset`
    /// says.
    package func buffer(_ step: Step) -> any MTLBuffer {
        switch step {
        case .attnNorm: base.attnNorm
        case .q: q
        case .queries: queries
        case .attended: attended
        case .attnOut: base.attnOut
        case .attnResidual: base.attnResidual
        case .postNorm: base.postNorm
        case .ffnGate: base.ffnGate
        case .ffnUp: base.ffnUp
        case .ffnSwiglu: base.ffnSwiglu
        case .ffnOut: base.ffnOut
        }
    }
}

/// One layer of a plain model:
///
///     x = input + attn_output · attention(attn_norm(input))
///     output = x + ffn_down · (silu(ffn_gate · n) * (ffn_up · n)),  n = ffn_norm(x)
///
/// Activations are Float32, row-major, one row per token. On a concurrent encoder the layer puts a barrier between its
/// own steps and ends so that the next may read `output`.
package final class PlainLayer {
    package let workspace: PlainWorkspace
    package let cache: KVCache
    /// The path of every matrix multiply; nil lets `MatMul` pick the fastest. `row` computes in float, which is what the
    /// tests hold the faster paths against.
    package var matmulPath: MatMulPath?
    /// How many tokens are stored.
    package private(set) var count = 0

    private let attnQ, attnK, attnV, attnOutput, ffnGate, ffnUp, ffnDown: WeightMatrix
    private let attnNorm, ffnNorm: any MTLBuffer
    private let queryNorm, keyNorm: (any MTLBuffer)?
    private let biases: QueryKeyPrepare.Biases?
    /// The matrices whose inputs are values that attention or a norm has bounded, and the one whose input is a product
    /// of two activations, which has no bound (see `MatMul`'s `largeInputs`).
    var matrices: [WeightMatrix] { [attnQ, attnK, attnV, attnOutput, ffnGate, ffnUp] }
    var largeInputMatrices: [WeightMatrix] { [ffnDown] }

    /// What a layer's own buffers take: the vectors of `layerTensors`, copied, and the cache.
    static func bytes(configuration: LlamaConfiguration, maxTokens: Int) -> Int {
        let vectors = configuration.layerTensors.filter { !$0.isMatrix }.reduce(0) { $0 + $1.shape[0] }
        return vectors * MemoryLayout<Float>.stride
            + KVCache.bytes(shape: configuration.shape, maxTokens: maxTokens)
    }

    /// The configuration has checked every tensor. `mapped` is a buffer over the part of the file with the layers'
    /// tensors, which the matrices then use instead of one buffer each.
    package init(workspace: PlainWorkspace, file: GGUFFile, index: Int, mapped: (any MTLBuffer)? = nil) throws {
        self.workspace = workspace
        let gpu = workspace.base.gpu, configuration = workspace.configuration
        let prefix = "blk.\(index)."
        func vector(_ name: String) throws -> any MTLBuffer {
            try file.withBytes(of: file.tensor(prefix + name)) { try gpu.buffer(copying: $0) }
        }
        func matrix(_ name: String) throws -> WeightMatrix {
            try WeightMatrix(gpu: gpu, file: file, name: prefix + name, mapped: mapped)
        }
        attnNorm = try vector("attn_norm.weight")
        ffnNorm = try vector("ffn_norm.weight")
        attnQ = try matrix("attn_q.weight")
        attnK = try matrix("attn_k.weight")
        attnV = try matrix("attn_v.weight")
        attnOutput = try matrix("attn_output.weight")
        ffnGate = try matrix("ffn_gate.weight")
        ffnUp = try matrix("ffn_up.weight")
        ffnDown = try matrix("ffn_down.weight")
        queryNorm = configuration.shape.hasNorms ? try vector("attn_q_norm.weight") : nil
        keyNorm = configuration.shape.hasNorms ? try vector("attn_k_norm.weight") : nil
        biases = configuration.hasBiases
            ? try QueryKeyPrepare.Biases(query: vector("attn_q.bias"), key: vector("attn_k.bias"),
                                         value: vector("attn_v.bias"))
            : nil
        cache = try KVCache(gpu: gpu, shape: configuration.shape, maxTokens: workspace.maxTokens)
    }

    /// Forgets the tokens from `position` on, so that they can be given again.
    package func rewind(to position: Int) {
        precondition(position >= 0 && position <= count, "only stored tokens can be forgotten")
        count = position
    }

    /// Counts `tokens` as stored without computing them: for rows that were put into the cache.
    package func assumeStored(_ tokens: Int) {
        precondition(tokens >= 0 && tokens <= workspace.maxTokens, "at most \(workspace.maxTokens) tokens")
        count = tokens
    }

    /// Records one step for `rows` tokens that come after the first `position` stored ones. Stored tokens from
    /// `position` on are overwritten. `output` may be `input`.
    package func encode(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, output: any MTLBuffer, rows: Int,
                       position: Int) throws {
        precondition(rows > 0 && rows <= workspace.maxRows, "1 to \(workspace.maxRows) rows")
        precondition(position >= 0 && position <= count && position + rows <= workspace.maxTokens,
                     "no gap before the new tokens, and room for them")
        let base = workspace.base, configuration = workspace.configuration
        let width = configuration.width, epsilon = configuration.epsilon
        func multiply(_ weights: WeightMatrix, _ from: any MTLBuffer, _ to: any MTLBuffer,
                      largeInputs: Bool = false) throws {
            try base.matmul.encode(e, weights, input: from, inputOffset: 0, output: to, outputOffset: 0, rows: rows,
                                   path: matmulPath, largeInputs: largeInputs)
            e.orderAfterEarlierDispatches()
        }
        base.rmsNorm.encode(e, input: input, weight: attnNorm, output: base.attnNorm, rows: rows, width: width,
                            epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        try multiply(attnQ, base.attnNorm, workspace.q)
        try multiply(attnK, base.attnNorm, workspace.kRaw)
        try multiply(attnV, base.attnNorm, workspace.vRaw)
        workspace.prepare.encode(e, qg: workspace.q, k: workspace.kRaw, v: workspace.vRaw, queryWeight: queryNorm,
                                 keyWeight: keyNorm, epsilon: epsilon, biases: biases, queries: workspace.queries,
                                 cache: cache, rows: rows, position: position)
        e.orderAfterEarlierDispatches()
        workspace.attention.encode(e, queries: workspace.queries, qg: nil, cache: cache, output: workspace.attended,
                                   rows: rows, position: position)
        e.orderAfterEarlierDispatches()
        try multiply(attnOutput, workspace.attended, base.attnOut)
        base.rmsNorm.encode(e, input: base.attnOut, adding: input, sum: base.attnResidual, weight: ffnNorm,
                            output: base.postNorm, rows: rows, width: width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        try multiply(ffnGate, base.postNorm, base.ffnGate)
        try multiply(ffnUp, base.postNorm, base.ffnUp)
        base.feedForward.encodeActivation(e, gate: base.ffnGate, up: base.ffnUp, output: base.ffnSwiglu,
                                          count: rows * configuration.feedForwardWidth)
        e.orderAfterEarlierDispatches()
        try multiply(ffnDown, base.ffnSwiglu, base.ffnOut, largeInputs: true)
        base.feedForward.encodeAdd(e, base.ffnOut, base.attnResidual, into: output, count: rows * width)
        e.orderAfterEarlierDispatches()
        count = position + rows
    }
}
