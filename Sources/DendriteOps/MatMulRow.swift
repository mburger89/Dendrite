import DendriteGGUF
import DendriteMetal
import Metal

/// The `row` path: for one token, where the work is reading the weights. One threadgroup makes one output.
/// It takes any number of rows, one after another, each reading the weights again.
final class MatMulRow: MatMulKernel {
    private let library: KernelLibrary
    /// The split the speed measurements try in place of the table's, for every matrix; nil outside them.
    var tried: Int?

    /// The simdgroups that share one output row. Three read the weights of one token about 3 % faster than one, on an M6.
    static let simdgroups = 3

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

    /// This path computes in float, so large inputs need nothing of their own here.
    func prepare(_ w: WeightMatrix, maxRows: Int, largeInputs: Bool) throws {
        _ = try pipeline(w)
    }

    /// The simdgroups that share one output of a matrix of this type and width. Timed on an M6: Q4_K at 2560, 4096 and
    /// 5120, Q5_K at 2560 and 4096, Q6_K at 2560, 9216 and 17408, Q8_0 at 4096 and 12288, BF16 at 4096. Q8_0 at 2560,
    /// which only a very small matrix has, was not timed. Where nothing was clearly faster than three, it is three.
    /// Eight are about 3 % faster than three for Q8_0 and Q4_K at 4096, for Q6_K at 9216 and 17408, and about 6 % for
    /// Q5_K at 2560; six about 4 % for Q5_K at 4096; two about 8 % for Q4_K at 2560. At most eight: the kernel adds up
    /// that many parts.
    static func simdgroups(_ type: TensorType, inputs: Int) -> Int {
        switch (type, inputs) {
        case (.q8_0, 4096), (.q4_K, 4096), (.q5_K, 2560), (.q6_K, 9216), (.q6_K, 17408): 8
        case (.q5_K, 4096): 6
        case (.q4_K, 2560): 2
        default: simdgroups
        }
    }

    /// What this kernel shares a row among: the table's, or the one tried.
    func split(_ type: TensorType, inputs: Int) -> Int { tried ?? Self.simdgroups(type, inputs: inputs) }

    /// The split a pipeline can hold: the wanted one, or three where it allows too few threads for that.
    static func simdgroups(_ wanted: Int, mostThreads: Int) -> Int {
        32 * wanted <= mostThreads ? wanted : simdgroups
    }

    /// The split `w` is really shared by.
    func used(_ w: WeightMatrix) throws -> Int { threadsPerRow(w, try pipeline(w)) / 32 }

    /// The threads that make one output of this matrix with this pipeline.
    private func threadsPerRow(_ w: WeightMatrix, _ pipeline: any MTLComputePipelineState) -> Int {
        32 * Self.simdgroups(split(w.type, inputs: w.inputs), mostThreads: pipeline.maxTotalThreadsPerThreadgroup)
    }

    /// The name of a type in the second row kernel's, or nil for the types of the first one.
    private static func newer(_ type: TensorType) -> String? {
        switch type {
        case .q4_K: "q4"
        case .q8_0: "q8"
        case .bf16: "bf16"
        default: nil
        }
    }

    private func pipeline(_ w: WeightMatrix) throws -> any MTLComputePipelineState {
        if let format = Self.newer(w.type) {
            let pipeline = try library.pipeline("matmul_rows_\(format)", constants: [:])
            try Self.check(pipeline, threads: threadsPerRow(w, pipeline))
            return pipeline
        }
        switch w.type {
        case .f32, .q5_K, .q6_K, .iq4_XS: break
        default: throw MatMulError.unsupportedType(w.type)
        }
        let wanted = split(w.type, inputs: w.inputs)
        var pipeline = try firstRows(w, simdgroups: wanted)
        if Self.simdgroups(wanted, mostThreads: pipeline.maxTotalThreadsPerThreadgroup) != wanted {
            pipeline = try firstRows(w, simdgroups: Self.simdgroups)
        }
        try Self.check(pipeline, threads: threadsPerRow(w, pipeline))
        return pipeline
    }

    /// The first row kernel, with the split built in. Every packed type is shared among the threadgroup's threads in
    /// units of 32 weights. F32 rows are of any width and use neither of the two numbers about units.
    private func firstRows(_ w: WeightMatrix, simdgroups: Int) throws -> any MTLComputePipelineState {
        let units = w.inputs / 32, threads = 32 * simdgroups
        return try library.pipeline("matmul_row", constants: [
            0: Int32(w.type.rawValue), 1: Int32((units + threads - 1) / threads), 2: units % threads == 0 ? 1 : 0,
            3: Int32(simdgroups),
        ])
    }

    func encode(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer, inputOffset: Int,
                output: any MTLBuffer, outputOffset: Int, rows: Int, largeInputs: Bool) throws {
        let pipeline = try pipeline(w)
        var inputs = UInt32(w.inputs)
        if Self.newer(w.type) != nil {
            var rowBytes = UInt32(w.rowBytes)
            let threads = threadsPerRow(w, pipeline)
            e.setComputePipelineState(pipeline)
            e.setBuffer(w.buffer, offset: w.offset, index: 0)
            e.setBytes(&inputs, length: 4, index: 3)
            e.setBytes(&rowBytes, length: 4, index: 4)
            for row in 0..<rows {
                e.setBuffer(input, offset: inputOffset + row * w.inputs * 4, index: 1)
                e.setBuffer(output, offset: outputOffset + row * w.outputs * 4, index: 2)
                e.dispatchThreadgroups(MTLSize(width: w.outputs, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
            return
        }
        let threads = threadsPerRow(w, pipeline)
        e.setComputePipelineState(pipeline)
        e.setBuffer(w.buffer, offset: w.offset, index: 0)
        e.setBytes(&inputs, length: 4, index: 3)
        e.setThreadgroupMemoryLength(16 * 4, index: 0)
        for row in 0..<rows {
            e.setBuffer(input, offset: inputOffset + row * w.inputs * 4, index: 1)
            e.setBuffer(output, offset: outputOffset + row * w.outputs * 4, index: 2)
            e.dispatchThreadgroups(MTLSize(width: w.outputs, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }
    }
}
