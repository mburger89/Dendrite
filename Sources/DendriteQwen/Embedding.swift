import DendriteGGUF
import DendriteMetal
import DendriteOps
import Metal

/// The first rows of a step: the row of `token_embd` of each token.
///
/// The GPU is not given the table, which would then be wired whole (675 MB of the 27B model) for a row or a few of
/// each step. The CPU copies the rows of the step's tokens, as they are packed in the file, and the GPU unpacks them.
final class Embedding {
    /// The types of a word table that the kernel unpacks.
    static let types: Set<TensorType> = [.f32, .q8_0, .q4_K, .q6_K, .iq4_XS]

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

    init(gpu: GPU, file: GGUFFile, width: Int, maxRows: Int) throws {
        let info = try file.tensor("token_embd.weight")
        guard Self.types.contains(info.type) else {
            throw QwenError.unsupportedType(tensor: info.name, type: info.type)
        }
        let library = try KernelLibrary(gpu: gpu, sources: ["unpack.h.metal", "embedding.metal"],
                                        bundle: OpsKernels.bundle)
        pipeline = try library.pipeline("embed_rows", constants: [0: Int32(info.type.rawValue)])
        copy = try library.pipeline("copy_floats", constants: [:])
        self.file = file
        table = info
        self.width = width
        threads = width / info.type.blockElements
        rowBytes = threads * info.type.blockBytes
        words = info.byteCount / rowBytes
        picked = try gpu.buffer(bytes: maxRows * rowBytes)
        numbers = try gpu.buffer(bytes: maxRows * MemoryLayout<Int32>.stride)
        let start = numbers.contents().bindMemory(to: Int32.self, capacity: maxRows)
        for row in 0..<maxRows { start[row] = Int32(row) }
    }

    /// Writes [tokens, width] to `output`. All tokens are in the table, and there are at most `maxRows`. The rows are
    /// copied now, so the last step's commands must have run.
    func encode(_ e: any MTLComputeCommandEncoder, tokens: [Int32], output: any MTLBuffer) {
        precondition(tokens.count <= numbers.length / MemoryLayout<Int32>.stride, "too many tokens")
        file.withBytes(of: table) { bytes in
            guard let start = bytes.baseAddress else { return }
            for (row, token) in tokens.enumerated() {
                precondition(token >= 0 && Int(token) < words, "a token outside the table")
                (picked.contents() + row * rowBytes).copyMemory(
                    from: start + Int(token) * rowBytes, byteCount: rowBytes)
            }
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
    func encodeCopy(_ e: any MTLComputeCommandEncoder, _ from: any MTLBuffer, to: any MTLBuffer, count: Int) {
        e.setComputePipelineState(copy)
        e.setBuffer(from, offset: 0, index: 0)
        e.setBuffer(to, offset: 0, index: 1)
        e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
