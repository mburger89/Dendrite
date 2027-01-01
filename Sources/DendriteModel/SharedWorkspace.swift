import DendriteMetal
import DendriteOps
import Metal

/// What the layers of any model work in: the multiply, norm and feed-forward kernels, and the buffers whose sizes
/// follow from the two widths alone. Two layers never run at once, so one serves all of them.
package final class SharedWorkspace {
    package let width: Int
    package let feedForwardWidth: Int
    package let maxRows: Int
    package let gpu: GPU
    package let matmul: MatMul
    package let rmsNorm: RMSNorm
    package let feedForward: FeedForward
    package let attnNorm, attnOut, attnResidual, postNorm, ffnGate, ffnUp, ffnSwiglu, ffnOut: any MTLBuffer

    /// What a buffer of one row of `columns` numbers for each token of a step takes.
    package static func rowsBytes(maxRows: Int, columns: Int) -> Int { maxRows * columns * MemoryLayout<Float>.stride }

    /// The columns of the buffers: five as wide as the model, three as wide as its feed-forward part.
    private static func columns(width: Int, feedForwardWidth: Int) -> [Int] {
        [width, width, width, width, width, feedForwardWidth, feedForwardWidth, feedForwardWidth]
    }

    /// What the buffers take; the multiply's own are not among them.
    package static func bytes(width: Int, feedForwardWidth: Int, maxRows: Int) -> Int {
        columns(width: width, feedForwardWidth: feedForwardWidth).reduce(0) {
            $0 + rowsBytes(maxRows: maxRows, columns: $1)
        }
    }

    package init(gpu: GPU, width: Int, feedForwardWidth: Int, maxRows: Int = 512) throws {
        self.gpu = gpu
        self.width = width
        self.feedForwardWidth = feedForwardWidth
        self.maxRows = maxRows
        matmul = try MatMul(gpu: gpu)
        rmsNorm = try RMSNorm(gpu: gpu)
        feedForward = try FeedForward(gpu: gpu)
        let buffers = try Self.columns(width: width, feedForwardWidth: feedForwardWidth).map {
            try gpu.buffer(bytes: Self.rowsBytes(maxRows: maxRows, columns: $0))
        }
        (attnNorm, attnOut, attnResidual, postNorm, ffnOut) = (buffers[0], buffers[1], buffers[2], buffers[3], buffers[4])
        (ffnGate, ffnUp, ffnSwiglu) = (buffers[5], buffers[6], buffers[7])
    }
}
