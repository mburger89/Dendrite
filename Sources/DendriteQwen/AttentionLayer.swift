import DendriteGGUF
import DendriteMetal
import DendriteOps
import Metal

public enum AttentionLayerError: Error, Equatable, CustomStringConvertible {
    case wrongShape(tensor: String, expected: [Int], found: [Int])
    case wrongType(tensor: String, type: TensorType)
    /// The step would store more tokens than the cache was made for.
    case cacheFull(tokens: Int, capacity: Int)
    /// The kernels read activations four at a time, so they have to start on 16 bytes.
    case misalignedOffset(Int)
    /// The workspace's rotary tables were made for another base than the file's, so positions would be wrong.
    case wrongRotaryBase(file: Float, workspace: Float)

    public var description: String {
        switch self {
        case .wrongShape(let tensor, let expected, let found): "\(tensor) has shape \(found), expected \(expected)"
        case .wrongType(let tensor, let type): "\(tensor) has the unsupported type \(type)"
        case .cacheFull(let tokens, let capacity): "the cache holds \(capacity) tokens, not \(tokens)"
        case .misalignedOffset(let offset): "an offset of \(offset) bytes is not a multiple of 16"
        case .wrongRotaryBase(let file, let workspace): "the file's rotary base is \(file), the workspace's \(workspace)"
        }
    }
}

/// The kernels and the working memory of attention layers. One serves all the layers that are encoded for one queue,
/// one step at a time: they overwrite each other's buffers, so two of their steps must never run at once.
public final class AttentionWorkspace {
    /// The values a test can compare, as they lie in the buffers after a step (`Tools/Check/CAPTURES.md` names them).
    public enum Step: String, CaseIterable, Sendable {
        case attnNorm = "attn_norm", qg, q, gated, attnOut = "attn_out", attnResidual = "attn_residual"
        case postNorm = "post_norm", ffnGate = "ffn_gate", ffnUp = "ffn_up", ffnSwiglu = "ffn_swiglu"
        case ffnOut = "ffn_out"
    }

    let shared: LayerWorkspace
    public var heads: HeadCounts { shared.heads }
    var shape: AttentionShape { shared.heads.attention }
    public var width: Int { shared.width }
    public var feedForwardWidth: Int { shared.feedForwardWidth }
    public var maxRows: Int { shared.maxRows }
    public let maxTokens: Int
    public let rotaryBase: Float
    let prepare: QueryKeyPrepare
    let attention: Attention
    var kRaw: any MTLBuffer { shared.smallFirst }
    var vRaw: any MTLBuffer { shared.smallSecond }

    /// What the workspace's buffers take, the shared ones aside.
    static func bytes(heads: HeadCounts, maxTokens: Int, maxRows: Int) -> Int {
        PositionTable.bytes(shape: heads.attention, maxTokens: maxTokens, scalesQueries: false)
            + Attention.bytes(shape: heads.attention, maxRows: maxRows)
    }

    public convenience init(gpu: GPU, heads: HeadCounts, width: Int = 5120, feedForwardWidth: Int = 17408,
                            maxTokens: Int,
                            maxRows: Int = 512, rotaryBase: Float = 1e7,
                            tuning: AttentionTuning? = nil) throws {
        try self.init(shared: LayerWorkspace(gpu: gpu, heads: heads, width: width, feedForwardWidth: feedForwardWidth,
                                             maxRows: maxRows),
                      maxTokens: maxTokens, rotaryBase: rotaryBase, tuning: tuning)
    }

    public init(shared: LayerWorkspace, maxTokens: Int, rotaryBase: Float = 1e7,
                tuning: AttentionTuning? = nil) throws {
        self.shared = shared
        self.maxTokens = maxTokens
        self.rotaryBase = rotaryBase
        let shape = shared.heads.attention
        let positions = try PositionTable(gpu: shared.gpu, shape: shape, base: rotaryBase,
                                          arithmetic: .llamaSteps, maxTokens: maxTokens)
        prepare = try QueryKeyPrepare(gpu: shared.gpu, shape: shape, positions: positions)
        attention = try Attention(gpu: shared.gpu, shape: shape, maxRows: shared.maxRows, tuning: tuning)
    }

    /// The path the layers' multiplies take for a step of so many rows, when none is forced.
    public func fastestPath(rows: Int) -> MatMulPath {
        shared.matmul.fastestPath(rows: rows)
    }

    /// How many values a row of this step has.
    public func columns(_ step: Step) -> Int {
        switch step {
        case .qg: heads.query * shape.headWidth * 2
        case .q, .gated: heads.query * shape.headWidth
        case .attnNorm, .attnOut, .attnResidual, .postNorm, .ffnOut: width
        case .ffnGate, .ffnUp, .ffnSwiglu: feedForwardWidth
        }
    }

    /// The buffer of one step. `q` is the exception to row after row: it lies as `QueryKeyPrepare.queryOffset` says.
    public func buffer(_ step: Step) -> any MTLBuffer {
        switch step {
        case .attnNorm: shared.attnNorm
        case .qg: shared.projections
        case .q: shared.second
        case .gated: shared.third
        case .attnOut: shared.attnOut
        case .attnResidual: shared.attnResidual
        case .postNorm: shared.postNorm
        case .ffnGate: shared.ffnGate
        case .ffnUp: shared.ffnUp
        case .ffnSwiglu: shared.ffnSwiglu
        case .ffnOut: shared.ffnOut
        }
    }
}

/// One of Qwen3.8's attention layers (and the MTP layer, which is the same):
///
///     x = input + attn_output · gated attention(attn_norm(input))
///     output = x + ffn_down · (silu(ffn_gate · n) * (ffn_up · n)),  n = post_attention_norm(x)
///
/// Activations are Float32, row-major, one row per token. All memory is made at the start; a step allocates nothing.
/// On a concurrent encoder the layer puts a barrier between its own steps, and between matrix multiplies (`MatMul`
/// promises only serial order between calls), and ends so that the next may read `output`. A multiply path that
/// needs barriers between its own dispatches has to set them itself.
public final class AttentionLayer {
    public typealias Step = AttentionWorkspace.Step

    public let workspace: AttentionWorkspace
    public let cache: KVCache
    /// The path of every matrix multiply; nil lets `MatMul` pick the fastest. `row` computes in float, which is what
    /// the tests hold the faster paths against.
    public var matmulPath: MatMulPath?
    /// How many tokens are stored.
    public private(set) var count = 0
    public var width: Int { workspace.width }

    private let epsilon: Float
    private let attnQ, attnK, attnV, attnOutput, ffnGateW, ffnUpW, ffnDownW: WeightMatrix
    private let attnNormWeight, qNormWeight, kNormWeight, postNormWeight: any MTLBuffer
    /// Everything this layer multiplies with, for `MatMul.prepare`.
    var matrices: [WeightMatrix] { [attnQ, attnK, attnV, attnOutput, ffnGateW, ffnUpW, ffnDownW] }

    /// What a layer's own buffers take: two norms of the width, two of a head, and the cache.
    static func bytes(shape: AttentionShape, width: Int, maxTokens: Int) -> Int {
        2 * (width + shape.headWidth) * MemoryLayout<Float>.stride + KVCache.bytes(shape: shape, maxTokens: maxTokens)
    }

    /// This makes a workspace of its own, about 200 MB at 512 rows. With more than one layer, make one
    /// `AttentionWorkspace` and use the other initialiser.
    public convenience init(gpu: GPU, file: GGUFFile, index: Int, heads: HeadCounts, maxTokens: Int,
                            maxRows: Int = 512,
                            tuning: AttentionTuning? = nil) throws {
        let norm = try file.tensor("blk.\(index).attn_norm.weight")
        let gate = try file.tensor("blk.\(index).ffn_gate.weight")
        guard norm.shape.count == 1, gate.shape.count == 2 else {
            throw AttentionLayerError.wrongShape(tensor: gate.name, expected: [0, 0], found: gate.shape)
        }
        var rotaryBase: Float = 1e7
        if case .float(let value) = file.metadata["qwen35.rope.freq_base"] { rotaryBase = Float(value) }
        try self.init(workspace: AttentionWorkspace(gpu: gpu, heads: heads, width: norm.shape[0],
                                                    feedForwardWidth: gate.shape[1],
                                                    maxTokens: maxTokens, maxRows: maxRows, rotaryBase: rotaryBase,
                                                    tuning: tuning),
                      file: file, index: index)
    }

    /// `mapped` is a buffer over the part of the file with the layers' tensors, which the matrices then use instead of one buffer each.
    public init(workspace: AttentionWorkspace, file: GGUFFile, index: Int, mapped: (any MTLBuffer)? = nil) throws {
        if case .float(let value) = file.metadata["qwen35.rope.freq_base"], Float(value) != workspace.rotaryBase {
            throw AttentionLayerError.wrongRotaryBase(file: Float(value), workspace: workspace.rotaryBase)
        }
        self.workspace = workspace
        let gpu = workspace.shared.gpu
        let prefix = "blk.\(index)."
        let width = workspace.width, ff = workspace.feedForwardWidth
        let heads = workspace.heads.query, headWidth = workspace.shape.headWidth
        let keyWidth = workspace.shape.kvHeads * headWidth

        func vector(_ name: String, _ length: Int) throws -> any MTLBuffer {
            let info = try file.tensor(prefix + name)
            guard info.type == .f32 else { throw AttentionLayerError.wrongType(tensor: info.name, type: info.type) }
            guard info.shape == [length] else {
                throw AttentionLayerError.wrongShape(tensor: info.name, expected: [length], found: info.shape)
            }
            return try file.withBytes(of: info) { try gpu.buffer(copying: $0) }
        }
        attnNormWeight = try vector("attn_norm.weight", width)
        postNormWeight = try vector("post_attention_norm.weight", width)
        qNormWeight = try vector("attn_q_norm.weight", headWidth)
        kNormWeight = try vector("attn_k_norm.weight", headWidth)

        func matrix(_ name: String, _ inputs: Int, _ outputs: Int) throws -> WeightMatrix {
            let weights = try WeightMatrix(gpu: gpu, file: file, name: prefix + name, mapped: mapped)
            guard weights.inputs == inputs, weights.outputs == outputs else {
                throw AttentionLayerError.wrongShape(tensor: prefix + name, expected: [inputs, outputs],
                                                     found: [weights.inputs, weights.outputs])
            }
            return weights
        }
        attnQ = try matrix("attn_q.weight", width, heads * headWidth * 2)
        attnK = try matrix("attn_k.weight", width, keyWidth)
        attnV = try matrix("attn_v.weight", width, keyWidth)
        attnOutput = try matrix("attn_output.weight", heads * headWidth, width)
        ffnGateW = try matrix("ffn_gate.weight", width, ff)
        ffnUpW = try matrix("ffn_up.weight", width, ff)
        ffnDownW = try matrix("ffn_down.weight", ff, width)

        epsilon = if case .float(let value) = file.metadata["qwen35.attention.layer_norm_rms_epsilon"] {
            Float(value)
        } else {
            1e-6
        }
        cache = try KVCache(gpu: gpu, shape: workspace.shape, maxTokens: workspace.maxTokens)
    }

    /// The workspace's buffer of one step and how many values a row of it has. It holds this layer's values only
    /// until another layer of the same workspace runs.
    public func step(_ step: Step) -> (buffer: any MTLBuffer, columns: Int) {
        (workspace.buffer(step), workspace.columns(step))
    }

    /// Forgets the tokens from `position` on, so that they can be given again.
    public func rewind(to position: Int) {
        precondition(position >= 0 && position <= count, "only stored tokens can be forgotten")
        count = position
    }

    /// Counts `tokens` as stored without computing them, for timings and for tests that write the cache themselves.
    public func assumeStored(_ tokens: Int) {
        precondition(tokens >= 0 && tokens <= workspace.maxTokens, "at most \(workspace.maxTokens) tokens")
        count = tokens
    }

    /// Records one step for `rows` tokens that come after the first `position` stored ones. Stored tokens from
    /// `position` on are overwritten. Offsets are in bytes, multiples of 16; `output` may be `input`.
    public func encode(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, inputOffset: Int = 0,
                       output: any MTLBuffer, outputOffset: Int = 0, rows: Int, position: Int) throws {
        try checkRoom(rows: rows, position: position)
        for offset in [inputOffset, outputOffset] where offset % 16 != 0 {
            throw AttentionLayerError.misalignedOffset(offset)
        }
        func multiply(_ weights: WeightMatrix, _ from: any MTLBuffer, _ to: any MTLBuffer) throws {
            try workspace.shared.matmul.encode(e, weights, input: from, inputOffset: 0, output: to, outputOffset: 0,
                                        rows: rows, path: matmulPath)
            e.orderAfterEarlierDispatches()
        }
        let buffer = workspace.buffer, width = workspace.width
        let rmsNorm = workspace.shared.rmsNorm, feedForward = workspace.shared.feedForward
        let prepare = workspace.prepare, attention = workspace.attention
        let normed = buffer(.attnNorm), qg = buffer(.qg), q = buffer(.q), gated = buffer(.gated)
        let kRaw = workspace.kRaw, vRaw = workspace.vRaw

        rmsNorm.encode(e, input: input, inputOffset: inputOffset, weight: attnNormWeight, output: normed,
                       rows: rows, width: width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        try multiply(attnQ, normed, qg)
        try multiply(attnK, normed, kRaw)
        try multiply(attnV, normed, vRaw)
        prepare.encode(e, qg: qg, k: kRaw, v: vRaw, queryWeight: qNormWeight, keyWeight: kNormWeight,
                       epsilon: epsilon, queries: q, cache: cache, rows: rows, position: position)
        e.orderAfterEarlierDispatches()
        attention.encode(e, queries: q, qg: qg, cache: cache, output: gated, rows: rows, position: position)
        e.orderAfterEarlierDispatches()
        try multiply(attnOutput, gated, buffer(.attnOut))
        rmsNorm.encode(e, input: buffer(.attnOut), adding: input, otherOffset: inputOffset,
                       sum: buffer(.attnResidual), weight: postNormWeight, output: buffer(.postNorm),
                       rows: rows, width: width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        try multiply(ffnGateW, buffer(.postNorm), buffer(.ffnGate))
        try multiply(ffnUpW, buffer(.postNorm), buffer(.ffnUp))
        feedForward.encodeActivation(e, gate: buffer(.ffnGate), up: buffer(.ffnUp), output: buffer(.ffnSwiglu),
                                     count: rows * workspace.feedForwardWidth)
        e.orderAfterEarlierDispatches()
        try multiply(ffnDownW, buffer(.ffnSwiglu), buffer(.ffnOut))
        feedForward.encodeAdd(e, buffer(.ffnOut), buffer(.attnResidual), into: output, outputOffset: outputOffset,
                              count: rows * width)
        e.orderAfterEarlierDispatches()
        count = position + rows
    }

    private func checkRoom(rows: Int, position: Int) throws {
        precondition(rows > 0 && rows <= workspace.maxRows, "1 to \(workspace.maxRows) rows")
        precondition(position >= 0 && position <= count, "no gap before the new tokens")
        guard position + rows <= workspace.maxTokens else {
            throw AttentionLayerError.cacheFull(tokens: position + rows, capacity: workspace.maxTokens)
        }
    }

    /// Only stores the keys and values that `encode` would, for tokens whose output nobody reads: no queries, no
    /// attention, no feed-forward. Of the workspace it uses the attention norm and the raw keys and values.
    func encodeCache(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, rows: Int, position: Int) throws {
        try checkRoom(rows: rows, position: position)
        let normed = workspace.buffer(.attnNorm), kRaw = workspace.kRaw, vRaw = workspace.vRaw
        workspace.shared.rmsNorm.encode(e, input: input, weight: attnNormWeight, output: normed, rows: rows,
                                        width: workspace.width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        for (weights, output) in [(attnK, kRaw), (attnV, vRaw)] {
            try workspace.shared.matmul.encode(e, weights, input: normed, inputOffset: 0, output: output,
                                               outputOffset: 0, rows: rows, path: matmulPath)
            e.orderAfterEarlierDispatches()
        }
        workspace.prepare.encodeStore(e, k: kRaw, v: vRaw, keyWeight: kNormWeight, epsilon: epsilon, cache: cache,
                                      rows: rows, position: position)
        e.orderAfterEarlierDispatches()
        count = position + rows
    }
}
