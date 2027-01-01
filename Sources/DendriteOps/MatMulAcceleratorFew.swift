import DendriteGGUF
import DendriteMetal
import Metal
import os

/// The `acceleratorFew` path, for up to 16 rows, on the neural accelerators. Its kernels are in
/// `Kernels/matmul_accelerator_few.metal`.
final class MatMulAcceleratorFew: MatMulKernel {
    /// One threadgroup makes 16 outputs. From memory on an M6, 32 were slower; why is not known.
    private static let tile = 16
    /// The inputs of one step of the kernel.
    private static let step = 128
    /// The simdgroups of a threadgroup, which take the inputs in turn.
    private static let simdgroups = 8

    /// One element of the weights' cooperative tensor, as one lane of a simdgroup holds it.
    struct Element: Equatable, Sendable {
        var valid: Bool
        var input, output: Int
    }

    /// Asks the GPU how it lays that tensor out: for each lane of a simdgroup, its elements.
    typealias LayoutReader = (GPU) throws -> [[Element]]

    /// What `matmul_few` assumes of each of the 32 lanes: element `8j + 4nq + e` is (input `16j + c + e`, output
    /// `r + 8nq`), with `c` the lane's column group (0, 4, 8 or 12) and `r` its row (0 to 7), no other element is
    /// valid, and no two lanes are alike.
    static func matches(_ lanes: [[Element]]) -> Bool {
        var seen = Set<Int>()
        for held in lanes {
            guard held.count >= 64, !held.dropFirst(64).contains(where: \.valid) else { return false }
            let c = held[0].input, r = held[0].output
            guard c >= 0, c < 16, c % 4 == 0, r >= 0, r < 8, seen.insert(16 * r + c).inserted else { return false }
            for i in 0..<64 {
                let assumed = Element(valid: true, input: 16 * (i / 8) + c + i % 4, output: r + 8 * (i / 4 % 2))
                guard held[i] == assumed else { return false }
            }
        }
        return lanes.count == 32
    }

    /// Runs a layout kernel on one simdgroup, on a queue of its own: `matmul_few_layout` for weights that go in as
    /// halves, `matmul_few_layout_bf16` for BF16. Without a `library` one is compiled for it.
    static func readLayout(_ gpu: GPU, kernel: String = "matmul_few_layout",
                           library: KernelLibrary? = nil) throws -> [[Element]] {
        let pipeline = try (library ?? makeLibrary(gpu)).pipeline(kernel, constants: [:])
        try MatMulRow.check(pipeline, threads: 32)
        // Room for twice the elements the kernel expects, so that a larger tensor shows. A moment's work: a model being
        // made must not take it for one of its own buffers.
        var slots: UInt32 = 128
        let count = 32 * Int(slots)
        let table = try gpu.scratchBuffer(bytes: count * 16)
        _ = try CommandStream(gpu: gpu).run { e in
            e.setComputePipelineState(pipeline)
            e.setBuffer(table, offset: 0, index: 0)
            e.setBytes(&slots, length: 4, index: 1)
            e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        // Nothing else holds the table, and `words` alone does not keep it from being released.
        defer { withExtendedLifetime(table) {} }
        let words = table.contents().bindMemory(to: SIMD4<UInt32>.self, capacity: count)
        // A tensor with more elements than there is room for would not be seen whole.
        guard words[0].w <= slots else { return [] }
        return (0..<32).map { lane in
            (0..<Int(slots)).map { i in
                let word = words[lane * Int(slots) + i]
                return Element(valid: word.x != 0, input: Int(word.y), output: Int(word.z))
            }
        }
    }

    /// The answer for each GPU already asked, by its registry ID.
    private static let layoutFits = OSAllocatedUnfairLock(initialState: [UInt64: Bool]())

    /// Asks with the caller's library: compiling it takes long, and it holds the layout kernels.
    private static func deviceFits(_ gpu: GPU, _ library: KernelLibrary) throws -> Bool {
        let id = gpu.device.registryID
        if let known = layoutFits.withLock({ $0[id] }) { return known }
        let fits = try matches(readLayout(gpu, library: library))
            && matches(readLayout(gpu, kernel: "matmul_few_layout_bf16", library: library))
        layoutFits.withLock { $0[id] = fits }
        return fits
    }

    private static func makeLibrary(_ gpu: GPU) throws -> KernelLibrary {
        // Tensors need Metal 4. MatMul only gets here on a chip with accelerators, which has it.
        guard #available(macOS 26, *) else { throw MatMulError.needsNewerChip }
        return try KernelLibrary(gpu: gpu, sources: ["unpack.h.metal", "large_inputs.h.metal", "matmul_accelerator_few.metal"],
                                 bundle: MatMul.kernels, languageVersion: .version4_0)
    }

    private let gpu: GPU
    private let library: KernelLibrary
    /// The activations as halves, in the kernel's order. Reused: the encoder runs its dispatches one after another.
    private var ordered: (any MTLBuffer)?
    /// For large inputs: each row's power of two, of one block of 16 rows. Reused like the ordered activations.
    private var exponents: (any MTLBuffer)?
    private var buffersMade = 0
    /// All that was made: the model keeps a smaller buffer that a larger one has replaced, too.
    private(set) var scratchHeldBytes = 0

    private static let exponentBytes = 16 * 4

    /// Room for 16 rows of activations, which the kernels take whatever the row count.
    private static func orderedBytes(inputs: Int) -> Int { (inputs + step - 1) / step * 16 * step * 2 }

    static func scratchBytes(inputs: Int, maxRows: Int, largeInputs: Bool) -> Int {
        orderedBytes(inputs: inputs) + (largeInputs ? exponentBytes : 0)
    }

    /// Throws `unexpectedLayout` on a GPU the kernel would compute wrongly on.
    init(gpu: GPU) throws {
        self.gpu = gpu
        library = try Self.makeLibrary(gpu)
        guard try Self.deviceFits(gpu, library) else { throw MatMulError.unexpectedLayout }
    }

    init(gpu: GPU, readLayout: LayoutReader) throws {
        self.gpu = gpu
        library = try Self.makeLibrary(gpu)
        guard Self.matches(try readLayout(gpu)) else { throw MatMulError.unexpectedLayout }
    }

    var made: Int { library.pipelineCount + buffersMade }

    func prepare(_ w: WeightMatrix, maxRows: Int, largeInputs: Bool) throws {
        _ = try pipelines(w, largeInputs: false)
        _ = try buffer(w)
        if largeInputs {
            _ = try pipelines(w, largeInputs: true)
            _ = try largePipelines()
            _ = try exponentBuffer()
        }
    }

    /// The threads that look through one row, or scale its results back.
    private static let rowThreads = 256

    /// What large inputs take before the ordering and after the multiply.
    private func largePipelines() throws -> (exponents: any MTLComputePipelineState,
                                             back: any MTLComputePipelineState) {
        let exponents = try library.pipeline("matmul_few_exponents", constants: [:])
        try MatMulRow.check(exponents, threads: Self.rowThreads)
        let back = try library.pipeline("matmul_few_scale_back", constants: [:])
        try MatMulRow.check(back, threads: Self.rowThreads)
        return (exponents, back)
    }

    private func exponentBuffer() throws -> any MTLBuffer {
        if let exponents { return exponents }
        let made = try gpu.buffer(bytes: Self.exponentBytes)
        scratchHeldBytes += made.length
        exponents = made
        buffersMade += 1
        return made
    }

    private func pipelines(_ w: WeightMatrix, largeInputs: Bool) throws -> (order: any MTLComputePipelineState,
                                                                            multiply: any MTLComputePipelineState) {
        let format: String
        switch w.type {
        case .iq4_XS: format = "iq4"
        case .q4_K: format = "q4"
        case .q8_0: format = "q8"
        case .bf16: format = "bf16"
        case .q5_K: format = "q5"
        case .q6_K: format = "q6"
        case .f32: format = "f32"
        default: throw MatMulError.unsupportedType(w.type)
        }
        let ordering = largeInputs ? "matmul_few_order_large" : "matmul_few_order"
        let order = try library.pipeline("\(ordering)_\(format)", constants: [:])
        try MatMulRow.check(order, threads: Self.step / 4)
        let multiply = try library.pipeline("matmul_few_\(format)", constants: [:])
        try MatMulRow.check(multiply, threads: Self.simdgroups * 32)
        return (order, multiply)
    }

    private func buffer(_ w: WeightMatrix) throws -> any MTLBuffer {
        let bytes = Self.orderedBytes(inputs: w.inputs)
        if let ordered, ordered.length >= bytes { return ordered }
        let made = try gpu.buffer(bytes: bytes)
        scratchHeldBytes += made.length
        ordered = made
        buffersMade += 1
        return made
    }

    func encode(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer, inputOffset: Int,
                output: any MTLBuffer, outputOffset: Int, rows: Int, largeInputs: Bool) throws {
        // More rows than a tile holds are done 16 at a time. That is not what this path is for, but it keeps it usable.
        for first in stride(from: 0, to: rows, by: 16) {
            try encodeBlock(e, w, input: input, inputOffset: inputOffset + first * w.inputs * 4,
                            output: output, outputOffset: outputOffset + first * w.outputs * 4, rows: min(16, rows - first),
                            largeInputs: largeInputs)
        }
    }

    private func encodeBlock(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer,
                             inputOffset: Int, output: any MTLBuffer, outputOffset: Int, rows: Int,
                             largeInputs: Bool) throws {
        // The kernels always take 16 rows of activations; see the note on rounding in the Metal file.
        let block = 16
        let (order, multiply) = try pipelines(w, largeInputs: largeInputs)
        let large = try largeInputs ? (pipelines: largePipelines(), exponents: exponentBuffer()) : nil
        let ordered = try buffer(w)
        let chunks = (w.inputs + Self.step - 1) / Self.step
        var arguments = (UInt32(w.inputs), UInt32(w.outputs), UInt32(rows), UInt32(w.rowBytes))

        let perRow = MTLSize(width: Self.rowThreads, height: 1, depth: 1)
        // On a concurrent encoder: an earlier multiply may still be reading the ordered activations, which are reused,
        // as are the rows' powers of two of large inputs.
        e.orderAfterEarlierDispatches()
        if let large {
            e.setComputePipelineState(large.pipelines.exponents)
            e.setBuffer(input, offset: inputOffset, index: 0)
            e.setBuffer(large.exponents, offset: 0, index: 1)
            e.setBytes(&arguments, length: MemoryLayout.size(ofValue: arguments), index: 2)
            e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: perRow)
            e.orderAfterEarlierDispatches()
        }
        e.setComputePipelineState(order)
        if let large { e.setBuffer(large.exponents, offset: 0, index: 3) }
        e.setBuffer(input, offset: inputOffset, index: 0)
        e.setBuffer(ordered, offset: 0, index: 1)
        e.setBytes(&arguments, length: MemoryLayout.size(ofValue: arguments), index: 2)
        e.dispatchThreads(MTLSize(width: Self.step / 4, height: block, depth: chunks),
                          threadsPerThreadgroup: MTLSize(width: Self.step / 4, height: 1, depth: 1))

        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(multiply)
        e.setBuffer(w.buffer, offset: w.offset, index: 0)
        e.setBuffer(ordered, offset: 0, index: 1)
        e.setBuffer(output, offset: outputOffset, index: 2)
        e.setBytes(&arguments, length: MemoryLayout.size(ofValue: arguments), index: 3)
        e.setThreadgroupMemoryLength(Self.simdgroups * block * Self.tile * 4, index: 0)
        e.dispatchThreadgroups(MTLSize(width: (w.outputs + Self.tile - 1) / Self.tile, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: Self.simdgroups * 32, height: 1, depth: 1))
        if let large {
            e.orderAfterEarlierDispatches()
            e.setComputePipelineState(large.pipelines.back)
            e.setBuffer(output, offset: outputOffset, index: 0)
            e.setBuffer(large.exponents, offset: 0, index: 1)
            e.setBytes(&arguments, length: MemoryLayout.size(ofValue: arguments), index: 2)
            e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: perRow)
        }
    }
}
