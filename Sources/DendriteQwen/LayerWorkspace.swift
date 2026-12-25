import DendriteMetal
import DendriteOps
import Metal

/// What both kinds of layer work in: the multiply, norm and feed-forward kernels, and the buffers. Two layers never
/// run at once, so one serves all of them, and the buffers that only one kind writes lie in the same memory as the
/// other kind's.
public final class LayerWorkspace {
    public let width: Int
    public let feedForwardWidth: Int
    public let maxRows: Int
    let gpu: GPU
    let matmul: MatMul
    let rmsNorm: RMSNorm
    let feedForward: FeedForward
    let attnNorm, attnOut, attnResidual, postNorm, ffnGate, ffnUp, ffnSwiglu, ffnOut: any MTLBuffer
    /// `qkv` of a delta-net, `qg` of attention.
    let projections: any MTLBuffer
    /// `z`, or the queries.
    let second: any MTLBuffer
    /// `norm_gated`, or `gated`.
    let third: any MTLBuffer
    /// `alpha` and `beta`, or the raw keys and values.
    let smallFirst, smallSecond: any MTLBuffer

    public init(gpu: GPU, width: Int, feedForwardWidth: Int, maxRows: Int = 512) throws {
        self.gpu = gpu
        self.width = width
        self.feedForwardWidth = feedForwardWidth
        self.maxRows = maxRows
        matmul = try MatMul(gpu: gpu)
        rmsNorm = try RMSNorm(gpu: gpu)
        feedForward = try FeedForward(gpu: gpu)
        func rows(_ columns: Int) throws -> any MTLBuffer {
            try gpu.buffer(bytes: maxRows * columns * MemoryLayout<Float>.stride)
        }
        attnNorm = try rows(width)
        attnOut = try rows(width)
        attnResidual = try rows(width)
        postNorm = try rows(width)
        ffnOut = try rows(width)
        ffnGate = try rows(feedForwardWidth)
        ffnUp = try rows(feedForwardWidth)
        ffnSwiglu = try rows(feedForwardWidth)
        projections = try rows(max(DeltaNetShape.channels,
                                   AttentionWorkspace.heads * AttentionWorkspace.headWidth * 2))
        second = try gpu.buffer(bytes: max(maxRows * DeltaNetShape.outputs * MemoryLayout<Float>.stride,
                                           Attention.queryBytes(rows: maxRows)))
        third = try rows(max(DeltaNetShape.outputs, AttentionWorkspace.heads * AttentionWorkspace.headWidth))
        smallFirst = try rows(max(DeltaNetShape.valueHeads, AttentionWorkspace.keyWidth))
        smallSecond = try rows(max(DeltaNetShape.valueHeads, AttentionWorkspace.keyWidth))
    }
}
