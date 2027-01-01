import DendriteMetal
import DendriteModel
import DendriteOps
import Metal

/// What both kinds of layer work in: the kernels and buffers of `SharedWorkspace`, and the buffers sized by the head
/// counts. Two layers never run at once, so one serves all of them, and the buffers that only one kind writes lie in
/// the same memory as the other kind's.
public final class LayerWorkspace {
    public let heads: HeadCounts
    /// What is not Qwen's own, which the output table works in too.
    let base: SharedWorkspace
    public var width: Int { base.width }
    public var feedForwardWidth: Int { base.feedForwardWidth }
    public var maxRows: Int { base.maxRows }
    var gpu: GPU { base.gpu }
    var matmul: MatMul { base.matmul }
    var rmsNorm: RMSNorm { base.rmsNorm }
    var feedForward: FeedForward { base.feedForward }
    var attnNorm: any MTLBuffer { base.attnNorm }
    var attnOut: any MTLBuffer { base.attnOut }
    var attnResidual: any MTLBuffer { base.attnResidual }
    var postNorm: any MTLBuffer { base.postNorm }
    var ffnGate: any MTLBuffer { base.ffnGate }
    var ffnUp: any MTLBuffer { base.ffnUp }
    var ffnSwiglu: any MTLBuffer { base.ffnSwiglu }
    var ffnOut: any MTLBuffer { base.ffnOut }
    /// `qkv` of a delta-net, `qg` of attention.
    let projections: any MTLBuffer
    /// `z`, or the queries.
    let second: any MTLBuffer
    /// `norm_gated`, or `gated`.
    let third: any MTLBuffer
    /// `alpha` and `beta`, or the raw keys and values.
    let smallFirst, smallSecond: any MTLBuffer

    /// The lengths of the buffers sized by the head counts: each holds what either kind of layer puts in it.
    private static func lengths(heads: HeadCounts, maxRows: Int)
        -> (projections: Int, second: Int, third: Int, small: Int) {
        func rows(_ columns: Int) -> Int { SharedWorkspace.rowsBytes(maxRows: maxRows, columns: columns) }
        let delta = DeltaNetShape(heads), shape = heads.attention
        let queryWidth = shape.queryHeads * shape.headWidth, keyWidth = shape.kvHeads * shape.headWidth
        return (rows(max(delta.channels, queryWidth * 2)),
                max(rows(delta.outputs), Attention.queryBytes(rows: maxRows, shape: shape)),
                rows(max(delta.outputs, queryWidth)), rows(max(delta.valueHeads, keyWidth)))
    }

    /// What the buffers take, those of `SharedWorkspace` among them.
    static func bytes(heads: HeadCounts, width: Int, feedForwardWidth: Int, maxRows: Int) -> Int {
        let lengths = lengths(heads: heads, maxRows: maxRows)
        return SharedWorkspace.bytes(width: width, feedForwardWidth: feedForwardWidth, maxRows: maxRows)
            + lengths.projections + lengths.second + lengths.third + 2 * lengths.small
    }

    public init(gpu: GPU, heads: HeadCounts, width: Int, feedForwardWidth: Int, maxRows: Int = 512) throws {
        self.heads = heads
        base = try SharedWorkspace(gpu: gpu, width: width, feedForwardWidth: feedForwardWidth, maxRows: maxRows)
        let lengths = Self.lengths(heads: heads, maxRows: maxRows)
        projections = try gpu.buffer(bytes: lengths.projections)
        second = try gpu.buffer(bytes: lengths.second)
        third = try gpu.buffer(bytes: lengths.third)
        smallFirst = try gpu.buffer(bytes: lengths.small)
        smallSecond = try gpu.buffer(bytes: lengths.small)
    }
}
