import DendriteMetal
import Metal

/// The place of the best of one row of scores, as the output table finds it (argmax.metal).
public final class Argmax {
    /// Matches `argmax_chunk` in argmax.metal.
    private static let chunk = 4096
    public let scores: any MTLBuffer
    private let best, picks: any MTLBuffer
    private let findChunks, findRows: any MTLComputePipelineState
    private let columns, chunks: Int

    public init(gpu: GPU, columns: Int) throws {
        self.columns = columns
        chunks = (columns + Self.chunk - 1) / Self.chunk
        scores = try gpu.buffer(bytes: columns * 4)
        best = try gpu.buffer(bytes: chunks * 8)
        picks = try gpu.buffer(bytes: 4)
        let library = try KernelLibrary(gpu: gpu, sources: ["argmax.metal"], bundle: OpsKernels.bundle())
        findChunks = try library.pipeline("argmax_chunks", constants: [:])
        findRows = try library.pipeline("argmax_rows", constants: [:])
    }

    public func encode(_ e: any MTLComputeCommandEncoder) {
        e.orderAfterEarlierDispatches()
        var shape = (UInt32(columns), UInt32(chunks))
        e.setComputePipelineState(findChunks)
        e.setBuffer(scores, offset: 0, index: 0)
        e.setBuffer(best, offset: 0, index: 1)
        e.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 2)
        e.setThreadgroupMemoryLength(256 * 8, index: 0)
        e.dispatchThreadgroups(MTLSize(width: chunks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(findRows)
        e.setBuffer(best, offset: 0, index: 0)
        e.setBuffer(picks, offset: 0, index: 1)
        e.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 2)
        e.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
