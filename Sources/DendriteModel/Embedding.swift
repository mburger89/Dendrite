import DendriteGGUF
import DendriteMetal
import DendriteOps
import Metal

/// The first rows of a step: the row of `token_embd` of each token.
///
/// The GPU is not given the table, which would then be wired whole (675 MB of the 27B model) for a row or a few of
/// each step. The CPU reads the rows of the step's tokens, as they are packed in the file, and the GPU unpacks them.
/// They are read from the file and not from its mapping: a page of the mapping that can no longer be had, after the
/// drive was unplugged or the file shortened, would end the process.
package final class Embedding {
    /// The types of a word table that the kernel unpacks.
    package static let types: Set<TensorType> = [.f32, .q8_0, .q4_K, .q6_K, .iq4_XS]

    private let pipeline: any MTLComputePipelineState
    private let copy: any MTLComputePipelineState
    private let file: GGUFFile
    private let table: TensorInfo
    private let rowBytes: Int
    private let words: Int
    /// The rows of the last step's tokens, one after another, and the numbers 0, 1, 2, ... that pick them.
    private let picked, numbers: any MTLBuffer
    private let width: Int
    /// Along a row: one for each block of a packed table, one for each value of a plain one.
    private let threads: Int

    /// The kernel that unpacks rows of a table of `type`, and the one that copies floats.
    package static func pipelines(gpu: GPU, type: TensorType) throws(GPUError)
        -> (rows: any MTLComputePipelineState, copy: any MTLComputePipelineState) {
        let library = try KernelLibrary(gpu: gpu, sources: ["unpack.h.metal", "embedding.metal"],
                                        bundle: OpsKernels.bundle())
        return (try library.pipeline("embed_rows", constants: [0: Int32(type.rawValue)]),
                try library.pipeline("copy_floats", constants: [:]))
    }

    /// The bytes of one row of a table of `type`, as the file packs it.
    private static func rowBytes(type: TensorType, width: Int) -> Int { width / type.blockElements * type.blockBytes }
    private static func numbersBytes(maxRows: Int) -> Int { maxRows * MemoryLayout<Int32>.stride }

    /// What the buffers take.
    package static func bytes(type: TensorType, width: Int, maxRows: Int) -> Int {
        maxRows * rowBytes(type: type, width: width) + numbersBytes(maxRows: maxRows)
    }

    package init(gpu: GPU, file: GGUFFile, width: Int, maxRows: Int) throws {
        let info = try file.tensor("token_embd.weight")
        guard Self.types.contains(info.type) else {
            throw ModelError.unsupportedType(tensor: info.name, type: info.type)
        }
        (pipeline, copy) = try Self.pipelines(gpu: gpu, type: info.type)
        self.file = file
        table = info
        self.width = width
        threads = width / info.type.blockElements
        rowBytes = Self.rowBytes(type: info.type, width: width)
        words = info.byteCount / rowBytes
        picked = try gpu.buffer(bytes: maxRows * rowBytes)
        numbers = try gpu.buffer(bytes: Self.numbersBytes(maxRows: maxRows))
        let start = numbers.contents().bindMemory(to: Int32.self, capacity: maxRows)
        for row in 0..<maxRows { start[row] = Int32(row) }
    }

    /// Writes [tokens, width] to `output`. All tokens are in the table, and there are at most `maxRows`. The rows are
    /// read now, so the last step's commands must have run. Where a row cannot be read, nothing is encoded.
    package func encode(_ e: any MTLComputeCommandEncoder, tokens: [Int32],
                        output: any MTLBuffer) throws(GGUFError) {
        precondition(tokens.count <= numbers.length / MemoryLayout<Int32>.stride, "too many tokens")
        let start = file.absoluteOffset(of: table)
        for (row, token) in tokens.enumerated() {
            precondition(token >= 0 && Int(token) < words, "a token outside the table")
            let at = start + Int(token) * rowBytes
            try file.read(at..<at + rowBytes, into: picked.contents() + row * rowBytes)
        }
        var width = UInt32(width)
        e.setComputePipelineState(pipeline)
        e.setBuffer(picked, offset: 0, index: 0)
        e.setBuffer(numbers, offset: 0, index: 1)
        e.setBuffer(output, offset: 0, index: 2)
        e.setBytes(&width, length: 4, index: 3)
        e.dispatchThreads(MTLSize(width: threads, height: tokens.count, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Copies `count` floats. Only for tests that look at the values between layers.
    package func encodeCopy(_ e: any MTLComputeCommandEncoder, _ from: any MTLBuffer, to: any MTLBuffer, count: Int) {
        e.setComputePipelineState(copy)
        e.setBuffer(from, offset: 0, index: 0)
        e.setBuffer(to, offset: 0, index: 1)
        e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
