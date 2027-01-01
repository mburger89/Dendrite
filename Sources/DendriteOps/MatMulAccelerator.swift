import DendriteGGUF
import DendriteMetal
import Metal

/// The `accelerator` path: many rows on the neural accelerators of an M5 or newer.
final class MatMulAccelerator: MatMulKernel {
    /// One threadgroup's share of the work. The kernels of the same names are in the kernel file.
    private struct Tile {
        let rows, outputs, inputs, simdgroups: Int
    }

    /// Few rows leave a tall tile part empty, and it costs nearly what a full one does; many rows want a tall
    /// tile, so that the unpacked weights serve as many of them as possible. Found by timing on an M6.
    private static func tile(rows: Int) -> Tile {
        switch rows {
        case ...32: Tile(rows: 32, outputs: 64, inputs: 64, simdgroups: 2)
        case ...64: Tile(rows: 64, outputs: 64, inputs: 64, simdgroups: 2)
        case ...128: Tile(rows: 128, outputs: 32, inputs: 128, simdgroups: 4)
        default: Tile(rows: 256, outputs: 32, inputs: 128, simdgroups: 4)
        }
    }

    private let library: KernelLibrary
    private let device: any MTLDevice
    /// The activations as half. One buffer for every product: dispatches of an encoder run one after another.
    private var halves: (any MTLBuffer)?
    /// For large inputs: each row's power of two. Reused like the halves.
    private var exponents: (any MTLBuffer)?
    private var buffersMade = 0

    init(gpu: GPU) throws {
        guard #available(macOS 26, *) else { throw MatMulError.needsNewerChip }
        device = gpu.device
        library = try KernelLibrary(gpu: gpu, sources: ["unpack.h.metal", "large_inputs.h.metal",
                                                    "matmul_accelerator.metal"],
                                    bundle: MatMul.kernels, languageVersion: .version4_0)
    }

    var made: Int { library.pipelineCount + buffersMade }

    var ownBuffers: [any MTLBuffer] { [halves, exponents].compactMap { $0 } }

    private static func halvesBytes(values: Int) -> Int { values * 2 }
    private static func exponentBytes(rows: Int) -> Int { rows * 4 }

    static func scratchBytes(inputs: Int, maxRows: Int, largeInputs: Bool) -> Int {
        halvesBytes(values: maxRows * inputs) + (largeInputs ? exponentBytes(rows: maxRows) : 0)
    }

    func prepare(_ w: WeightMatrix, maxRows: Int, largeInputs: Bool) throws {
        _ = try converter()
        // One row count of each tile.
        for rows in [1, 33, 65, 129] where rows <= maxRows { _ = try multiplier(Self.tile(rows: rows), w.type) }
        _ = try buffer(values: maxRows * w.inputs)
        if largeInputs {
            _ = try largePipelines()
            _ = try exponentBuffer(rows: maxRows)
        }
    }

    /// The threads that look through one row, or scale its results back.
    private static let rowThreads = 256

    /// What large inputs take in place of the converter, and after the multiply.
    private func largePipelines() throws -> (convert: any MTLComputePipelineState, back: any MTLComputePipelineState) {
        let convert = try library.pipeline("accel_half_large", constants: [:])
        try MatMulRow.check(convert, threads: Self.rowThreads)
        let back = try library.pipeline("accel_scale_back", constants: [:])
        try MatMulRow.check(back, threads: Self.rowThreads)
        return (convert, back)
    }

    private func exponentBuffer(rows: Int) throws -> any MTLBuffer {
        let bytes = Self.exponentBytes(rows: rows)
        if let exponents, exponents.length >= bytes { return exponents }
        guard let made = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw GPUError.allocationFailed(bytes: bytes)
        }
        exponents = made
        buffersMade += 1
        return made
    }

    private func converter() throws -> any MTLComputePipelineState {
        let pipeline = try library.pipeline("accel_half", constants: [:])
        try MatMulRow.check(pipeline, threads: 32)
        return pipeline
    }

    /// One pipeline for each tile and type of weights. BF16 goes in as it is, the others are unpacked.
    private func multiplier(_ tile: Tile, _ type: TensorType) throws -> any MTLComputePipelineState {
        let pipeline: any MTLComputePipelineState
        switch type {
        case .bf16:
            pipeline = try library.pipeline("matmul_accel_bf16_\(tile.rows)", constants: [:])
        case .f32, .q8_0, .q4_K, .q5_K, .q6_K, .iq4_XS:
            pipeline = try library.pipeline("matmul_accel_\(tile.rows)", constants: [0: Int32(type.rawValue)])
        default:
            throw MatMulError.unsupportedType(type)
        }
        try MatMulRow.check(pipeline, threads: tile.simdgroups * 32)
        return pipeline
    }

    private func buffer(values: Int) throws -> any MTLBuffer {
        let bytes = Self.halvesBytes(values: values)
        if let halves, halves.length >= bytes { return halves }
        guard let made = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw GPUError.allocationFailed(bytes: bytes)
        }
        halves = made
        buffersMade += 1
        return made
    }

    func encode(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer, inputOffset: Int,
                output: any MTLBuffer, outputOffset: Int, rows: Int, largeInputs: Bool) throws {
        let large = try largeInputs ? (pipelines: largePipelines(), exponents: exponentBuffer(rows: rows)) : nil
        let convert = try large?.pipelines.convert ?? converter()
        let tile = Self.tile(rows: rows)
        let pipeline = try multiplier(tile, w.type)
        let values = rows * w.inputs
        let halves = try buffer(values: values)
        // On a concurrent encoder: an earlier multiply may still be reading the halves, which are reused, and the
        // multiply below has to wait for them. The same holds for the rows' powers of two of large inputs.
        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(convert)
        e.setBuffer(input, offset: inputOffset, index: 0)
        e.setBuffer(halves, offset: 0, index: 1)
        let perRow = MTLSize(width: Self.rowThreads, height: 1, depth: 1)
        if let large {
            var inputs = UInt32(w.inputs)
            e.setBuffer(large.exponents, offset: 0, index: 2)
            e.setBytes(&inputs, length: 4, index: 3)
            e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: perRow)
        } else {
            e.dispatchThreads(MTLSize(width: values, height: 1, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        var shape = (UInt32(w.inputs), UInt32(w.outputs), UInt32(rows))
        var rowBytes = UInt32(w.rowBytes)
        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(pipeline)
        e.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 0)
        e.setBytes(&rowBytes, length: 4, index: 2)
        e.setBuffer(w.buffer, offset: w.offset, index: 3)
        e.setBuffer(halves, offset: 0, index: 4)
        e.setBuffer(output, offset: outputOffset, index: 5)
        // The BF16 kernel unpacks nothing and has no threadgroup memory.
        if w.type != .bf16 { e.setThreadgroupMemoryLength(tile.outputs * tile.inputs * 2, index: 0) }
        e.dispatchThreadgroups(MTLSize(width: (rows + tile.rows - 1) / tile.rows,
                                       height: (w.outputs + tile.outputs - 1) / tile.outputs, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: tile.simdgroups * 32, height: 1, depth: 1))
        if let large {
            var outputs = UInt32(w.outputs)
            e.orderAfterEarlierDispatches()
            e.setComputePipelineState(large.pipelines.back)
            e.setBuffer(output, offset: outputOffset, index: 0)
            e.setBuffer(large.exponents, offset: 0, index: 1)
            e.setBytes(&outputs, length: 4, index: 2)
            e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: perRow)
        }
    }
}
