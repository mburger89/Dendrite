import DendriteMetal
import DendriteOps
import Metal

/// The kernels with the buffers around them, for tests: arrays in, arrays out.
struct DeltaNetRig {
    let heads: HeadCounts
    let shape: DeltaNetShape
    let net: DeltaNet
    let state: DeltaNetState
    let gpu: GPU
    let stream: CommandStream
    private let qkv, z, alpha, beta, output, delta: any MTLBuffer

    /// Give `sharing` for a second layer on another rig's kernels and scratch.
    init(heads: HeadCounts, weights: DeltaNetWeights, maxRows: Int = 512, maxRollback: Int = 5,
         rowsPerSIMDGroup: Int? = nil, sharing other: DeltaNetRig? = nil) throws {
        self.heads = heads
        shape = DeltaNetShape(heads)
        gpu = try other?.gpu ?? GPU()
        stream = try CommandStream(gpu: gpu)
        net = try other?.net
            ?? DeltaNet(gpu: gpu, heads: heads, maxRows: maxRows, rowsPerSIMDGroup: rowsPerSIMDGroup, writesDelta: true)
        state = try DeltaNetState(gpu: gpu, heads: heads, weights: weights, maxRollback: maxRollback)
        let row = maxRows * 4
        qkv = try gpu.buffer(bytes: row * shape.channels)
        z = try gpu.buffer(bytes: row * shape.outputs)
        alpha = try gpu.buffer(bytes: row * shape.valueHeads)
        beta = try gpu.buffer(bytes: row * shape.valueHeads)
        output = try gpu.buffer(bytes: row * shape.outputs)
        delta = try gpu.buffer(bytes: row * shape.outputs)
    }

    func step(_ input: DeltaNetInput) throws -> DeltaNetReference.Outputs {
        fill(input)
        _ = try stream.run(advancing: [state]) { try encode($0, rows: input.rows) }
        return outputs(rows: input.rows)
    }

    /// The parts of `step`, for tests that put several steps into one command buffer.
    func fill(_ input: DeltaNetInput) {
        for (values, buffer) in [(input.qkv, qkv), (input.z, z), (input.alpha, alpha), (input.beta, beta)] {
            values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
    }

    func encode(_ encoder: any MTLComputeCommandEncoder, rows: Int) throws {
        try net.encode(encoder, state, qkv: qkv, z: z, alpha: alpha, beta: beta, output: output,
                       delta: delta, rows: rows)
    }

    func outputs(rows: Int) -> DeltaNetReference.Outputs {
        let count = rows * shape.outputs
        return DeltaNetReference.Outputs(delta: Self.floats(delta, count), normGated: Self.floats(output, count))
    }

    var committed: [Float] { Self.floats(state.recurrent, shape.stateCount) }

    private static func floats(_ buffer: any MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }
}
