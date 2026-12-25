import DendriteGGUF
import DendriteMetal
import Metal

/// The `row` path: for one token, where the work is reading the weights. One threadgroup makes one output.
/// It takes any number of rows, one after another, each reading the weights again.
final class MatMulRow: MatMulKernel {
    private let library: KernelLibrary

    /// The simdgroups that share one output row. Three read the weights of one token about 3 % faster than one, on an M6.
    static let simdgroups = 3
    private static let threads = 32 * simdgroups

    /// The matrix kernels share their work among simdgroups of exactly 32 lanes, in threadgroups of `threads`.
    static func checkPipeline(simdWidth: Int, mostThreads: Int, threads: Int) throws(GPUError) {
        guard simdWidth == 32 else {
            throw .pipeline("the matrix kernels need simdgroups of 32 threads, this GPU has \(simdWidth)")
        }
        guard mostThreads >= threads else {
            throw .pipeline("a matrix kernel needs threadgroups of \(threads) threads, this GPU allows \(mostThreads)")
        }
    }

    static func check(_ pipeline: any MTLComputePipelineState, threads: Int) throws(GPUError) {
        try checkPipeline(simdWidth: pipeline.threadExecutionWidth,
                          mostThreads: pipeline.maxTotalThreadsPerThreadgroup, threads: threads)
    }

    init(gpu: GPU) throws {
        library = try KernelLibrary(gpu: gpu, sources: ["unpack.h.metal", "matmul_row.metal"], bundle: MatMul.kernels)
    }

    var made: Int { library.pipelineCount }

    func prepare(_ w: WeightMatrix, maxRows: Int) throws {
        _ = try pipeline(w)
    }

    private func pipeline(_ w: WeightMatrix) throws -> any MTLComputePipelineState {
        // Every packed type has 8 units of 32 weights in each 256, shared among the threadgroup's threads. F32 takes
        // single weights and uses neither of the two numbers about units.
        let units = w.inputs / 32, threads = Self.threads
        let pipeline = try library.pipeline("matmul_row", constants: [
            0: Int32(w.type.rawValue), 1: Int32((units + threads - 1) / threads), 2: units % threads == 0 ? 1 : 0,
            3: Int32(Self.simdgroups),
        ])
        try Self.check(pipeline, threads: threads)
        return pipeline
    }

    func encode(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer, inputOffset: Int,
                output: any MTLBuffer, outputOffset: Int, rows: Int) throws {
        let pipeline = try pipeline(w)
        var inputs = UInt32(w.inputs)
        e.setComputePipelineState(pipeline)
        e.setBuffer(w.buffer, offset: w.offset, index: 0)
        e.setBytes(&inputs, length: 4, index: 3)
        e.setThreadgroupMemoryLength(16 * 4, index: 0)
        for row in 0..<rows {
            e.setBuffer(input, offset: inputOffset + row * w.inputs * 4, index: 1)
            e.setBuffer(output, offset: outputOffset + row * w.outputs * 4, index: 2)
            e.dispatchThreadgroups(MTLSize(width: w.outputs, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: Self.threads, height: 1, depth: 1))
        }
    }
}
