import DendriteGGUF
import DendriteMetal
import DendriteOps
import Metal

/// The last rows of a step: `output · RMSNorm(x, output_norm)`, and the best token of each row, found on the GPU.
final class OutputTable {
    /// Matches `argmax_chunk` in argmax.metal.
    private static let chunk = 4096

    private let gpu: GPU
    private let workspace: LayerWorkspace
    let weights: WeightMatrix
    private let normWeight: any MTLBuffer
    private let epsilon: Float
    private let vocabulary: Int
    private let chunks: Int
    private let findChunks, findRows: any MTLComputePipelineState
    private let best: any MTLBuffer
    /// The best token of each scored row.
    private let picks: any MTLBuffer
    /// [scored rows, vocabulary]. Made for the rows of one check of guesses; it grows when more rows are scored than
    /// before, which only a comparison does: 512 rows of a large model take 500 MB.
    private(set) var scores: any MTLBuffer

    init(gpu: GPU, file: GGUFFile, mapped: (any MTLBuffer)? = nil, workspace: LayerWorkspace,
         configuration: QwenConfiguration, rows: Int) throws {
        self.gpu = gpu
        self.workspace = workspace
        vocabulary = configuration.vocabulary
        epsilon = configuration.epsilon
        chunks = (vocabulary + Self.chunk - 1) / Self.chunk
        weights = try WeightMatrix(gpu: gpu, file: file, name: configuration.outputTensor, mapped: mapped)
        normWeight = try file.withBytes(of: file.tensor("output_norm.weight")) { try gpu.buffer(copying: $0) }
        let library = try KernelLibrary(gpu: gpu, sources: ["argmax.metal"], bundle: OpsKernels.bundle)
        findChunks = try library.pipeline("argmax_chunks", constants: [:])
        findRows = try library.pipeline("argmax_rows", constants: [:])
        best = try gpu.buffer(bytes: workspace.maxRows * chunks * 8)
        picks = try gpu.buffer(bytes: workspace.maxRows * MemoryLayout<Int32>.stride)
        scores = try gpu.buffer(bytes: rows * vocabulary * MemoryLayout<Float>.stride)
    }

    /// Makes room for the scores of so many rows. Not while a step is running.
    func reserve(rows: Int) throws {
        let bytes = rows * vocabulary * MemoryLayout<Float>.stride
        if scores.length < bytes { scores = try gpu.buffer(bytes: bytes) }
    }

    /// Scores the rows `first ..< first + count` of `input`, [_, width]. It uses the layers' norm buffer, so no layer
    /// may run beside it. The caller has ordered what comes before; it ends ordered.
    func encode(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, first: Int, count: Int) throws {
        encodeNorm(e, input: input, inputOffset: first * workspace.width * 4, output: workspace.attnNorm, rows: count)
        try score(e, normed: workspace.attnNorm, count: count, into: scores)
    }

    /// `RMSNorm(x, output_norm)` of `rows` rows. Offsets are in bytes. It ends ordered.
    func encodeNorm(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, inputOffset: Int, output: any MTLBuffer,
                    outputOffset: Int = 0, rows: Int) {
        workspace.rmsNorm.encode(e, input: input, inputOffset: inputOffset, weight: normWeight, output: output,
                                 outputOffset: outputOffset, rows: rows, width: workspace.width, epsilon: epsilon)
        e.orderAfterEarlierDispatches()
    }

    /// The scores of `count` rows that are normed already, into `scores`, and the best token of each. It ends ordered.
    func score(_ e: any MTLComputeCommandEncoder, normed: any MTLBuffer, offset: Int = 0, count: Int,
               into scores: any MTLBuffer) throws {
        try workspace.matmul.encode(e, weights, input: normed, inputOffset: offset, output: scores,
                                    outputOffset: 0, rows: count, path: nil)
        e.orderAfterEarlierDispatches()
        var shape = (UInt32(vocabulary), UInt32(chunks))
        e.setComputePipelineState(findChunks)
        e.setBuffer(scores, offset: 0, index: 0)
        e.setBuffer(best, offset: 0, index: 1)
        e.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 2)
        e.setThreadgroupMemoryLength(256 * 8, index: 0)
        e.dispatchThreadgroups(MTLSize(width: chunks * count, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(findRows)
        e.setBuffer(best, offset: 0, index: 0)
        e.setBuffer(picks, offset: 0, index: 1)
        e.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 2)
        e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        e.orderAfterEarlierDispatches()
    }

    /// The best token of each of the first `count` scored rows, -1 for a row with a score that is not a number. The
    /// GPU must be done.
    func topTokens(count: Int) -> [Int32] {
        let start = picks.contents().bindMemory(to: Int32.self, capacity: count)
        return Array(UnsafeBufferPointer(start: start, count: count))
    }
}
