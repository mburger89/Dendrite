import DendriteGGUF
import DendriteMetal
import DendriteOps
import Metal

public enum DeltaNetLayerError: Error, CustomStringConvertible {
    case wrongShape(tensor: String, expected: [Int], found: [Int])
    case wrongType(tensor: String, type: TensorType)

    public var description: String {
        switch self {
        case .wrongType(let tensor, let type): "\(tensor) has the unsupported type \(type)"
        case .wrongShape(let tensor, let expected, let found): "\(tensor) has shape \(found), expected \(expected)"
        }
    }
}

/// The kernels and the working memory of delta-net layers. One serves all layers, because a step of one is
/// finished before the next one's starts.
public final class DeltaNetWorkspace {
    /// The values a test can compare, as they lie in the buffers after a step (`Tools/Check/CAPTURES.md` names them).
    public enum Value: String, CaseIterable, Sendable {
        case attnNorm = "attn_norm", qkv, z, alpha, betaRaw = "beta_raw", normGated = "norm_gated"
        case attnOut = "attn_out", attnResidual = "attn_residual", postNorm = "post_norm"
        case ffnGate = "ffn_gate", ffnUp = "ffn_up", ffnSwiglu = "ffn_swiglu", ffnOut = "ffn_out"
    }

    let shared: LayerWorkspace
    let net: DeltaNet
    public var heads: HeadCounts { shared.heads }
    var shape: DeltaNetShape { net.shape }
    public var width: Int { shared.width }
    public var feedForwardWidth: Int { shared.feedForwardWidth }
    public var maxRows: Int { shared.maxRows }

    public convenience init(gpu: GPU, heads: HeadCounts, width: Int = 5120, feedForwardWidth: Int = 17408,
                            maxRows: Int = 512) throws {
        try self.init(shared: LayerWorkspace(gpu: gpu, heads: heads, width: width, feedForwardWidth: feedForwardWidth,
                                             maxRows: maxRows))
    }

    public init(shared: LayerWorkspace) throws {
        self.shared = shared
        net = try DeltaNet(gpu: shared.gpu, heads: shared.heads, maxRows: shared.maxRows)
    }

    /// How many values a row of this value has.
    public func columns(_ value: Value) -> Int {
        switch value {
        case .qkv: shape.channels
        case .z, .normGated: shape.outputs
        case .alpha, .betaRaw: shape.valueHeads
        case .attnNorm, .attnOut, .attnResidual, .postNorm, .ffnOut: width
        case .ffnGate, .ffnUp, .ffnSwiglu: feedForwardWidth
        }
    }

    /// The path the layers' multiplies take for a step of so many rows, when none is forced.
    public func fastestPath(rows: Int) -> MatMulPath {
        shared.matmul.fastestPath(rows: rows)
    }

    /// The buffer of one value, `columns(value)` numbers in each row.
    public func buffer(_ value: Value) -> any MTLBuffer {
        switch value {
        case .attnNorm: shared.attnNorm
        case .qkv: shared.projections
        case .z: shared.second
        case .alpha: shared.smallFirst
        case .betaRaw: shared.smallSecond
        case .normGated: shared.third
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

/// One of Qwen3.8's delta-net layers:
///
///     x = input + ssm_out · gated(delta-net(attn_qkv · n, ssm_alpha · n, ssm_beta · n), attn_gate · n),  n = attn_norm(input)
///     output = x + ffn_down · (silu(ffn_gate · m) * (ffn_up · m)),  m = post_attention_norm(x)
///
/// Activations are Float32, row-major, one row per token. All memory is made at the start; a step allocates nothing.
/// On a concurrent encoder the layer orders its own dispatches and ends so that the next may read `output`.
public final class DeltaNetLayer {
    public let workspace: DeltaNetWorkspace
    public let state: DeltaNetState
    /// The path of the layer's multiplies. Nil leaves the choice to `MatMul`, by the number of rows.
    public var path: MatMulPath?

    private let epsilon: Float
    private let attnQKV, attnGate, ssmAlpha, ssmBeta, ssmOut, ffnGate, ffnUp, ffnDown: WeightMatrix
    private let attnNormWeight, postNormWeight: any MTLBuffer
    /// Everything this layer multiplies with, for `MatMul.prepare`.
    var matrices: [WeightMatrix] { [attnQKV, attnGate, ssmAlpha, ssmBeta, ssmOut, ffnGate, ffnUp, ffnDown] }

    /// A check of one confirmed token and `maxGuesses` guesses is what can be rolled back: that many rows plus one.
    static func maxRollback(maxGuesses: Int) -> Int { maxGuesses + 1 }

    /// What a layer's own buffers take: two norms of the width and the state.
    static func bytes(heads: HeadCounts, width: Int, maxGuesses: Int) -> Int {
        2 * width * MemoryLayout<Float>.stride
            + DeltaNetState.bytes(heads: heads, maxRollback: maxRollback(maxGuesses: maxGuesses))
    }

    /// This makes a workspace of its own, about 240 MB. With more than one layer, make one `DeltaNetWorkspace` and
    /// use the other initialiser.
    public convenience init(gpu: GPU, file: GGUFFile, index: Int, heads: HeadCounts, maxGuesses: Int) throws {
        let gate = try file.tensor("blk.\(index).ffn_gate.weight")
        guard gate.shape.count == 2 else {
            throw DeltaNetLayerError.wrongShape(tensor: gate.name, expected: [0, 0], found: gate.shape)
        }
        try self.init(workspace: DeltaNetWorkspace(gpu: gpu, heads: heads, width: gate.shape[0],
                                                   feedForwardWidth: gate.shape[1]),
                      file: file, index: index, maxGuesses: maxGuesses)
    }

    /// `mapped` is a buffer over the part of the file with the layers' tensors, which the matrices then use instead of one buffer each.
    public init(workspace: DeltaNetWorkspace, file: GGUFFile, index: Int, maxGuesses: Int,
                mapped: (any MTLBuffer)? = nil) throws {
        self.workspace = workspace
        let gpu = workspace.shared.gpu
        let prefix = "blk.\(index)."
        let width = workspace.width, wide = workspace.feedForwardWidth, shape = workspace.shape

        func matrix(_ name: String, _ inputs: Int, _ outputs: Int) throws -> WeightMatrix {
            let weights = try WeightMatrix(gpu: gpu, file: file, name: prefix + name + ".weight", mapped: mapped)
            guard weights.inputs == inputs, weights.outputs == outputs else {
                throw DeltaNetLayerError.wrongShape(tensor: prefix + name + ".weight", expected: [inputs, outputs],
                                                    found: [weights.inputs, weights.outputs])
            }
            return weights
        }
        attnQKV = try matrix("attn_qkv", width, shape.channels)
        attnGate = try matrix("attn_gate", width, shape.outputs)
        ssmAlpha = try matrix("ssm_alpha", width, shape.valueHeads)
        ssmBeta = try matrix("ssm_beta", width, shape.valueHeads)
        ssmOut = try matrix("ssm_out", shape.outputs, width)
        ffnGate = try matrix("ffn_gate", width, wide)
        ffnUp = try matrix("ffn_up", width, wide)
        ffnDown = try matrix("ffn_down", wide, width)

        func norm(_ name: String) throws -> any MTLBuffer {
            let info = try file.tensor(prefix + name + ".weight")
            guard info.type == .f32 else { throw DeltaNetLayerError.wrongType(tensor: info.name, type: info.type) }
            guard info.shape == [width] else {
                throw DeltaNetLayerError.wrongShape(tensor: info.name, expected: [width], found: info.shape)
            }
            return try file.withBytes(of: info) { try gpu.buffer(copying: $0) }
        }
        attnNormWeight = try norm("attn_norm")
        postNormWeight = try norm("post_attention_norm")
        epsilon = if case .float(let value) = file.metadata["qwen35.attention.layer_norm_rms_epsilon"] {
            Float(value)
        } else {
            1e-6
        }
        state = try DeltaNetState(gpu: gpu, heads: workspace.heads,
                                  weights: DeltaNetWeights(file: file, index: index, heads: workspace.heads),
                                  maxRollback: Self.maxRollback(maxGuesses: maxGuesses))
    }

    /// Of the last step's rows, the first `accepted` stay. Without a call, all of them do.
    public func keep(_ accepted: Int) {
        state.keep(accepted)
    }

    /// Records one step. The state counts as advanced at once, so the commands have to be run: use
    /// `CommandStream.run(advancing:)` with `state`, which invalidates it if they are not. Offsets are in bytes;
    /// `output` may be `input`.
    public func encode(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, inputOffset: Int = 0,
                       output: any MTLBuffer, outputOffset: Int = 0, rows: Int) throws {
        precondition(rows > 0 && rows <= workspace.maxRows, "1 to \(workspace.maxRows) rows")
        let width = workspace.width, shared = workspace.shared
        func multiply(_ weights: WeightMatrix, _ from: DeltaNetWorkspace.Value, _ to: DeltaNetWorkspace.Value) throws {
            try workspace.shared.matmul.encode(e, weights, input: workspace.buffer(from), inputOffset: 0,
                                        output: workspace.buffer(to), outputOffset: 0, rows: rows, path: path)
        }

        shared.rmsNorm.encode(e, input: input, inputOffset: inputOffset, weight: attnNormWeight,
                                 output: workspace.buffer(.attnNorm), rows: rows, width: width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        try multiply(attnQKV, .attnNorm, .qkv)
        try multiply(attnGate, .attnNorm, .z)
        try multiply(ssmAlpha, .attnNorm, .alpha)
        try multiply(ssmBeta, .attnNorm, .betaRaw)
        e.orderAfterEarlierDispatches()
        try workspace.net.encode(e, state, qkv: workspace.buffer(.qkv), z: workspace.buffer(.z),
                             alpha: workspace.buffer(.alpha), beta: workspace.buffer(.betaRaw),
                             output: workspace.buffer(.normGated), rows: rows)
        // From here the state counts this step: a throw leaves commands that will not run.
        var encoded = false
        defer { if !encoded { state.invalidate() } }
        e.orderAfterEarlierDispatches()
        try multiply(ssmOut, .normGated, .attnOut)
        e.orderAfterEarlierDispatches()
        shared.rmsNorm.encode(e, input: workspace.buffer(.attnOut), adding: input, otherOffset: inputOffset,
                                 sum: workspace.buffer(.attnResidual), weight: postNormWeight,
                                 output: workspace.buffer(.postNorm), rows: rows, width: width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
        try multiply(ffnGate, .postNorm, .ffnGate)
        try multiply(ffnUp, .postNorm, .ffnUp)
        e.orderAfterEarlierDispatches()
        shared.feedForward.encodeActivation(e, gate: workspace.buffer(.ffnGate), up: workspace.buffer(.ffnUp),
                                               output: workspace.buffer(.ffnSwiglu),
                                               count: rows * workspace.feedForwardWidth)
        e.orderAfterEarlierDispatches()
        try multiply(ffnDown, .ffnSwiglu, .ffnOut)
        e.orderAfterEarlierDispatches()
        shared.feedForward.encodeAdd(e, workspace.buffer(.ffnOut), workspace.buffer(.attnResidual), into: output,
                                        outputOffset: outputOffset, count: rows * width)
        e.orderAfterEarlierDispatches()
        encoded = true
    }

    /// The eight multiplies of a step and nothing else, on what the last step left in the workspace: a timing sets
    /// this beside `encode` to see what the rest of the layer costs.
    public func encodeMultiplies(_ e: any MTLComputeCommandEncoder, rows: Int) throws {
        precondition(rows > 0 && rows <= workspace.maxRows, "1 to \(workspace.maxRows) rows")
        let all: [(WeightMatrix, DeltaNetWorkspace.Value, DeltaNetWorkspace.Value)] = [
            (attnQKV, .attnNorm, .qkv), (attnGate, .attnNorm, .z), (ssmAlpha, .attnNorm, .alpha),
            (ssmBeta, .attnNorm, .betaRaw), (ssmOut, .normGated, .attnOut), (ffnGate, .postNorm, .ffnGate),
            (ffnUp, .postNorm, .ffnUp), (ffnDown, .ffnSwiglu, .ffnOut),
        ]
        for (weights, from, to) in all {
            try workspace.shared.matmul.encode(e, weights, input: workspace.buffer(from), inputOffset: 0,
                                        output: workspace.buffer(to), outputOffset: 0, rows: rows, path: path)
            e.orderAfterEarlierDispatches()
        }
    }
}
