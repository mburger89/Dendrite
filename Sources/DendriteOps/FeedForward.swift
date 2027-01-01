import DendriteMetal
import Metal

/// The element-wise steps of a feed-forward block: `silu(gate) * up` between the matrix multiplies, and the residual
/// after the last one.
public final class FeedForward {
    private let activation: any MTLComputePipelineState
    private let add: any MTLComputePipelineState

    public init(gpu: GPU) throws(GPUError) {
        let library = try KernelLibrary(gpu: gpu, sources: ["feed_forward.metal"], bundle: OpsKernels.bundle())
        activation = try library.pipeline("silu_gate", constants: [:])
        add = try library.pipeline("add_floats", constants: [:])
    }

    /// `count` elements, which must be a multiple of 4 (rows of 17408 are). Offsets are in bytes.
    public func encodeActivation(_ e: any MTLComputeCommandEncoder, gate: any MTLBuffer, gateOffset: Int = 0,
                                 up: any MTLBuffer, upOffset: Int = 0, output: any MTLBuffer, outputOffset: Int = 0,
                                 count: Int) {
        precondition(count > 0 && count % 4 == 0, "rows of whole float4s")
        e.setComputePipelineState(activation)
        e.setBuffer(gate, offset: gateOffset, index: 0)
        e.setBuffer(up, offset: upOffset, index: 1)
        e.setBuffer(output, offset: outputOffset, index: 2)
        dispatch(e, activation, threads: count / 4)
    }

    /// `output = a + b` for `count` elements. `output` may be either input.
    public func encodeAdd(_ e: any MTLComputeCommandEncoder, _ a: any MTLBuffer, aOffset: Int = 0,
                          _ b: any MTLBuffer, bOffset: Int = 0, into output: any MTLBuffer, outputOffset: Int = 0,
                          count: Int) {
        precondition(count > 0, "something to add")
        var elements = UInt32(count)
        e.setComputePipelineState(add)
        e.setBuffer(a, offset: aOffset, index: 0)
        e.setBuffer(b, offset: bOffset, index: 1)
        e.setBuffer(output, offset: outputOffset, index: 2)
        e.setBytes(&elements, length: MemoryLayout<UInt32>.stride, index: 3)
        dispatch(e, add, threads: (count + 3) / 4)
    }

    private func dispatch(_ e: any MTLComputeCommandEncoder, _ pipeline: any MTLComputePipelineState, threads: Int) {
        let group = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
    }
}
