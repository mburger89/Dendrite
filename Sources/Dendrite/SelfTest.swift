import DendriteGGUF
import DendriteMetal
import DendriteModel
import DendriteOps
import Metal

/// That this Mac can run Dendrite and that all of it is there: every kernel file compiles, and the three ways of
/// multiplying give results that are known exactly.
enum SelfTest {
    /// The GPU's results are not the ones worked out here.
    struct WrongResult: Error {}

    private static let inputs = 64, outputs = 32
    /// One for each way of multiplying.
    private static let rowCounts = [1, 8, 32]

    /// Small whole numbers, so that every product and sum is exact, in half precision too.
    private static func weight(_ output: Int, _ input: Int) -> Float { Float((output + 2 * input) % 5 - 2) }
    private static func activation(_ row: Int, _ input: Int) -> Float { Float((3 * row + input) % 7 - 3) }

    /// [rows, outputs], worked out on the CPU.
    static func products(rows: Int) -> [Float] {
        (0..<rows).flatMap { row in
            (0..<outputs).map { output in
                (0..<inputs).reduce(0) { $0 + activation(row, $1) * weight(output, $1) }
            }
        }
    }

    static func run(gpu: GPU, expecting: (Int) -> [Float] = products) throws {
        guard gpu.hasAccelerators else { throw ModelError.needsNewerSystem }
        try makeKernels(gpu: gpu)
        try multiply(gpu: gpu, expecting: expecting)
    }

    /// The kernels of every op but the multiplies, each for one small shape; the multiplies make theirs as they run.
    private static func makeKernels(gpu: GPU) throws {
        // The smallest of the shapes that have been tried will do, and so will the fewer head counts.
        guard let shape = AttentionShape.tried.last, let heads = HeadCounts.tried.last else {
            throw GPUError.missingKernel("attention")
        }
        _ = try KernelLibrary(gpu: gpu, sources: ["probe.metal"], bundle: KernelLibrary.metalKernels())
        _ = try RMSNorm(gpu: gpu)
        _ = try FeedForward(gpu: gpu)
        let positions = try PositionTable(gpu: gpu, shape: shape, base: 10_000, arithmetic: .exact, maxTokens: 1)
        _ = try QueryKeyPrepare(gpu: gpu, shape: shape, positions: positions)
        // Enough rows for the accelerators' kernel to be made beside the other.
        _ = try Attention(gpu: gpu, shape: shape, maxRows: 8)
        _ = try DeltaNet(gpu: gpu, heads: heads, maxRows: 1)
        _ = try Argmax(gpu: gpu, columns: outputs)
        _ = try Embedding.pipelines(gpu: gpu, type: .f32)
        // The quick head takes only rows of a multiple of 1024 weights.
        let table = [Float16](repeating: 0, count: 1024 * outputs)
        _ = try table.withUnsafeBytes {
            try QuickHead(gpu: gpu, weights: WeightMatrix(gpu: gpu, name: "self-test table", inputs: 1024,
                                                          outputs: outputs, type: .bf16, copying: $0))
        }
    }

    private static func multiply(gpu: GPU, expecting: (Int) -> [Float]) throws {
        let weights = (0..<outputs).flatMap { output in (0..<inputs).map { weight(output, $0) } }
        let matrix = try weights.withUnsafeBytes {
            try WeightMatrix(gpu: gpu, name: "self-test matrix", inputs: inputs, outputs: outputs, type: .f32,
                             copying: $0)
        }
        let matmul = try MatMul(gpu: gpu)
        let stream = try CommandStream(gpu: gpu)
        for rows in rowCounts {
            let activations = (0..<rows).flatMap { row in (0..<inputs).map { activation(row, $0) } }
            let input = try activations.withUnsafeBytes { try gpu.buffer(copying: $0) }
            let output = try gpu.buffer(bytes: rows * outputs * MemoryLayout<Float>.stride)
            _ = try stream.run { encoder in
                try matmul.encode(encoder, matrix, input: input, inputOffset: 0, output: output, outputOffset: 0,
                                  rows: rows, path: nil)
            }
            let found = UnsafeBufferPointer(start: output.contents().bindMemory(to: Float.self, capacity: rows * outputs),
                                            count: rows * outputs)
            // `found` alone does not keep the buffer from being released.
            guard withExtendedLifetime(output, { found.elementsEqual(expecting(rows)) }) else { throw WrongResult() }
        }
    }
}
