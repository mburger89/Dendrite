import DendriteMetal
import Metal

/// `x / sqrt(mean(x²) + eps) * weight`, one row of `width` values at a time. Activations are Float32, row-major.
///
/// The second form adds a residual in the same dispatch and keeps the sum, which is where a layer needs both.
public final class RMSNorm {
    private let plain: any MTLComputePipelineState
    private let residual: any MTLComputePipelineState

    public init(gpu: GPU) throws(GPUError) {
        let library = try KernelLibrary(gpu: gpu, sources: ["rms_norm.metal"], bundle: OpsKernels.bundle())
        plain = try library.pipeline("rms_norm", constants: [0: 0])
        residual = try library.pipeline("rms_norm", constants: [0: 1])
    }

    private struct Shape {
        var width: UInt32
        var epsilon: Float
    }

    /// Offsets are in bytes. `output` may be `input`.
    public func encode(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, inputOffset: Int = 0,
                       weight: any MTLBuffer, output: any MTLBuffer, outputOffset: Int = 0,
                       rows: Int, width: Int, epsilon: Float) {
        e.setComputePipelineState(plain)
        e.setBuffer(input, offset: inputOffset, index: 0)
        e.setBuffer(output, offset: outputOffset, index: 2)
        dispatch(e, weight: weight, rows: rows, width: width, epsilon: epsilon)
    }

    /// Writes `input + residual` to `sum` and the norm of that to `output`.
    public func encode(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, inputOffset: Int = 0,
                       adding other: any MTLBuffer, otherOffset: Int = 0, sum: any MTLBuffer, sumOffset: Int = 0,
                       weight: any MTLBuffer, output: any MTLBuffer, outputOffset: Int = 0,
                       rows: Int, width: Int, epsilon: Float) {
        e.setComputePipelineState(residual)
        e.setBuffer(input, offset: inputOffset, index: 0)
        e.setBuffer(output, offset: outputOffset, index: 2)
        e.setBuffer(other, offset: otherOffset, index: 4)
        e.setBuffer(sum, offset: sumOffset, index: 5)
        dispatch(e, weight: weight, rows: rows, width: width, epsilon: epsilon)
    }

    private func dispatch(_ e: any MTLComputeCommandEncoder, weight: any MTLBuffer, rows: Int, width: Int,
                          epsilon: Float) {
        precondition(rows > 0 && width > 0 && width % 4 == 0, "rows of whole float4s")
        var shape = Shape(width: UInt32(width), epsilon: epsilon)
        e.setBuffer(weight, offset: 0, index: 1)
        e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 3)
        e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}
