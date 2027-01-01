import DendriteGGUF
import DendriteMetal
import Foundation
import Metal

public enum DeltaNetError: Error, CustomStringConvertible {
    case needsSIMDWidth32(Int)
    case threadgroupTooSmall(Int)
    case badTensor(String)
    case stateInvalid

    public var description: String {
        switch self {
        case .needsSIMDWidth32(let width): "the delta-net kernels need SIMD-groups of 32, this GPU has \(width)"
        case .threadgroupTooSmall(let limit): "a threadgroup of \(limit) threads is too small for the delta-net kernel"
        case .badTensor(let name): "\(name) does not have the shape or type a delta-net needs"
        case .stateInvalid: "the delta-net state counts rows whose commands did not run; reset() or load() it first"
        }
    }
}

/// The shapes of a model's delta-net layers. Only the value heads differ between models.
public struct DeltaNetShape: Sendable, Equatable {
    public let keyHeads = 16
    public let valueHeads: Int
    public let headSize = 128
    /// q, k and v side by side: the width of `qkv` and of the convolution.
    public var channels: Int { (2 * keyHeads + valueHeads) * headSize }
    /// The width of `z` and of the step's output.
    public var outputs: Int { valueHeads * headSize }
    public var stateCount: Int { valueHeads * headSize * headSize }
    var record: Int { channels + 2 * valueHeads }

    public init(_ heads: HeadCounts) {
        valueHeads = heads.deltaValues
    }
}

/// The small per-layer weights that are not matrices.
public struct DeltaNetWeights: Sendable {
    /// `ssm_conv1d` as the file has it: 4 values for each channel, the oldest column first.
    public var convolution: [Float]
    public var a: [Float]
    public var dtBias: [Float]
    public var norm: [Float]

    public init(convolution: [Float], a: [Float], dtBias: [Float], norm: [Float]) {
        self.convolution = convolution
        self.a = a
        self.dtBias = dtBias
        self.norm = norm
    }

    /// Reads the tensors of layer `index`.
    public init(file: GGUFFile, index: Int, heads: HeadCounts) throws {
        let shape = DeltaNetShape(heads)
        func floats(_ name: String, _ count: Int) throws -> [Float] {
            let full = "blk.\(index).\(name)"
            let info = try file.tensor(full)
            guard info.type == .f32, info.byteCount == count * 4 else { throw DeltaNetError.badTensor(full) }
            return file.withBytes(of: info) { bytes in
                (0..<count).map { bytes.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
            }
        }
        convolution = try floats("ssm_conv1d.weight", 4 * shape.channels)
        a = try floats("ssm_a", shape.valueHeads)
        dtBias = try floats("ssm_dt.bias", shape.valueHeads)
        norm = try floats("ssm_norm.weight", shape.headSize)
    }
}

/// What one layer remembers between steps.
///
/// The committed state never contains a row that could still be rejected. The last rows of a step, at most
/// `maxRollback` of them, are only computed; their records are kept, and the next step applies the accepted ones
/// before its own rows. Rejecting rows therefore restores nothing: they are just never applied.
///
/// The bookkeeping moves on when a step is encoded, not when it runs. If the commands are then dropped or fail,
/// the state is no longer what it counts as, and `invalidate()` has to say so: `CommandStream.run(advancing:)`
/// does it.
public final class DeltaNetState {
    public let shape: DeltaNetShape
    /// `[head][value row][key]`, Float32.
    public let recurrent: any MTLBuffer
    public let maxRollback: Int
    let weights, a, dt, norm: any MTLBuffer
    // Each step reads one of a pair and writes the other.
    let pending: [any MTLBuffer]
    let history: [any MTLBuffer]
    var current = 0
    /// Rows kept from the last step and not yet in `recurrent`. The conv history starts at the same row.
    package private(set) var carried = 0
    /// The rows of the last step that still stand: all of them, or what `keep` left.
    private var lastRows = 0
    private var lastBase = 0
    /// False after `invalidate()`: no step can be encoded until `reset()` or `load`.
    public private(set) var isValid = true

    private static func recurrentBytes(_ shape: DeltaNetShape) -> Int { shape.stateCount * 4 }
    /// The last raw rows that the convolution and the rows still to be applied need.
    private static func historyBytes(_ shape: DeltaNetShape, maxRollback: Int) -> Int {
        (maxRollback + 3) * shape.channels * 4
    }
    private static func recordBytes(_ shape: DeltaNetShape) -> Int { shape.record * 4 }

    /// What a copy of one layer's state takes: the recurrent state, the history and the records not yet applied.
    package static func fixedBytes(shape: DeltaNetShape, maxRollback: Int) -> Int {
        recurrentBytes(shape) + historyBytes(shape, maxRollback: maxRollback) + maxRollback * recordBytes(shape)
    }

    /// The lengths of the buffers. `pending` and `history` are two each.
    private static func lengths(_ shape: DeltaNetShape, maxRollback: Int)
        -> (recurrent: Int, weights: Int, a: Int, dt: Int, norm: Int, pending: Int, history: Int) {
        (recurrentBytes(shape), 4 * shape.channels * 4, shape.valueHeads * 4, shape.valueHeads * 4, shape.headSize * 4,
         max(maxRollback, 1) * recordBytes(shape), historyBytes(shape, maxRollback: maxRollback))
    }

    /// What the buffers of one layer's state take.
    package static func bytes(heads: HeadCounts, maxRollback: Int) -> Int {
        let lengths = lengths(DeltaNetShape(heads), maxRollback: maxRollback)
        return lengths.recurrent + lengths.weights + lengths.a + lengths.dt + lengths.norm
            + 2 * (lengths.pending + lengths.history)
    }

    public init(gpu: GPU, heads: HeadCounts, weights: DeltaNetWeights, maxRollback: Int) throws {
        precondition(maxRollback >= 0)
        let shape = DeltaNetShape(heads)
        self.shape = shape
        let channels = shape.channels
        precondition(weights.convolution.count == 4 * channels && weights.a.count == shape.valueHeads
            && weights.dtBias.count == shape.valueHeads && weights.norm.count == shape.headSize)
        self.maxRollback = maxRollback
        let lengths = Self.lengths(shape, maxRollback: maxRollback)
        recurrent = try gpu.buffer(bytes: lengths.recurrent)
        // The kernel wants the four columns apart, each with all its channels together.
        var transposed = [Float](repeating: 0, count: 4 * channels)
        for c in 0..<channels {
            for j in 0..<4 { transposed[j * channels + c] = weights.convolution[c * 4 + j] }
        }
        self.weights = try transposed.withUnsafeBytes { try gpu.buffer(copying: $0) }
        a = try weights.a.withUnsafeBytes { try gpu.buffer(copying: $0) }
        dt = try weights.dtBias.withUnsafeBytes { try gpu.buffer(copying: $0) }
        norm = try weights.norm.withUnsafeBytes { try gpu.buffer(copying: $0) }
        pending = [try gpu.buffer(bytes: lengths.pending), try gpu.buffer(bytes: lengths.pending)]
        history = [try gpu.buffer(bytes: lengths.history), try gpu.buffer(bytes: lengths.history)]
        reset()
    }

    /// Back to an empty sequence. Only while no step is running.
    public func reset() {
        memset(recurrent.contents(), 0, recurrent.length)
        memset(history[current].contents(), 0, history[current].length)
        carried = 0
        lastRows = 0
        lastBase = 0
        isValid = true
    }

    /// Says that commands which count as run did not.
    public func invalidate() {
        isValid = false
    }

    /// Starts from a saved state: `recurrent` as above, `history` the last 3 raw qkv rows, oldest first.
    /// Only while no step is running.
    public func load(recurrent state: [Float], history rows: [Float]) {
        precondition(state.count == shape.stateCount && rows.count == 3 * shape.channels)
        reset()
        _ = state.withUnsafeBytes { memcpy(recurrent.contents(), $0.baseAddress, $0.count) }
        _ = rows.withUnsafeBytes { memcpy(history[current].contents(), $0.baseAddress, $0.count) }
    }

    /// Copies the `fixedBytes` of this layer's state: the recurrent state, the history and the records not yet applied,
    /// with zeros for what is not in use, so that equal states have equal bytes. Only while no step is running.
    package func copyFixed(to bytes: UnsafeMutableRawPointer) {
        let parts = fixedParts(carried: carried)
        var at = bytes
        for part in parts {
            at.copyMemory(from: part.buffer.contents(), byteCount: part.used)
            (at + part.used).initializeMemory(as: UInt8.self, repeating: 0, count: part.size - part.used)
            at += part.size
        }
    }

    /// The other way round, with the count of carried rows that was `carried` then. An invalidated state stays one:
    /// `reset()` comes first. Only while no step is running.
    package func takeFixed(_ bytes: UnsafeRawPointer, carried: Int) {
        precondition(carried >= 0 && carried <= maxRollback, "at most \(maxRollback) rows are carried")
        var at = bytes
        for part in fixedParts(carried: carried) {
            part.buffer.contents().copyMemory(from: at, byteCount: part.size)
            at += part.size
        }
        self.carried = carried
        // The taken rows are of no step here: no count satisfies `keep` until the next one.
        lastRows = carried
        lastBase = carried + 1
    }

    /// The buffers of a fixed part in its order, what each takes of it, and how much of that is in use.
    private func fixedParts(carried: Int) -> [(buffer: any MTLBuffer, size: Int, used: Int)] {
        let recurrentBytes = Self.recurrentBytes(shape)
        return [
            (recurrent, recurrentBytes, recurrentBytes),
            (history[current], Self.historyBytes(shape, maxRollback: maxRollback), (carried + 3) * shape.channels * 4),
            (pending[current], maxRollback * Self.recordBytes(shape), carried * Self.recordBytes(shape)),
        ]
    }

    /// Of the last step's rows, the first `accepted` stay. Without a call, all of them do.
    /// Only the last `maxRollback` rows of a step can be rejected, and a rejected row does not come back:
    /// a second call can only keep fewer.
    public func keep(_ accepted: Int) {
        precondition(accepted >= lastBase && accepted <= lastRows,
                     "keep(\(accepted)) where \(lastRows) rows stand, of which \(lastBase) are already final")
        carried = accepted - lastBase
        lastRows = accepted
    }

    /// Pretends that `count` rows are waiting to be applied. For timing only: what they hold is whatever is there.
    @_spi(Timing) public func assumePending(_ count: Int) {
        precondition(count >= 0 && count <= maxRollback)
        carried = count
        lastRows = count
        lastBase = 0
    }

    func stepped(rows: Int, base: Int) {
        current = 1 - current
        lastRows = rows
        lastBase = base
        carried = rows - base
    }
}

/// The kernels of the delta-net step and the scratch space they share. One is enough for all layers.
public final class DeltaNet {
    /// Tokens whose outputs are normed together: sizes the threadgroup memory. Must match `kChunk` in deltanet.metal.
    private static let chunk = 16

    public let maxRows: Int
    public let shape: DeltaNetShape
    private let writesDelta: Bool
    /// How many of a head's 128 state rows one SIMD-group takes.
    public let rowsPerSIMDGroup: Int
    private let carry, prepare, state: any MTLComputePipelineState
    private let records: any MTLBuffer

    private static func recordsBytes(_ shape: DeltaNetShape, maxRows: Int) -> Int { maxRows * shape.record * 4 }

    /// What the scratch of the kernels takes.
    package static func bytes(heads: HeadCounts, maxRows: Int) -> Int {
        recordsBytes(DeltaNetShape(heads), maxRows: maxRows)
    }

    /// With `writesDelta`, `encode` also needs a buffer for the delta-net's own output, before norm and gate.
    public init(gpu: GPU, heads: HeadCounts, maxRows: Int, rowsPerSIMDGroup: Int? = nil,
                writesDelta: Bool = false) throws {
        precondition(maxRows > 0)
        self.maxRows = maxRows
        self.writesDelta = writesDelta
        let shape = DeltaNetShape(heads)
        self.shape = shape
        let library = try KernelLibrary(gpu: gpu, sources: ["deltanet.metal"], bundle: OpsKernels.bundle(),
                                        macros: heads.macros)
        let constants: [Int: Int32] = [0: writesDelta ? 1 : 0]
        carry = try library.pipeline("dn_carry", constants: constants)
        prepare = try library.pipeline("dn_prepare", constants: constants)
        guard prepare.threadExecutionWidth == 32 else {
            throw DeltaNetError.needsSIMDWidth32(prepare.threadExecutionWidth)
        }
        // 16 rows each was fastest or within 3 % of it at every row count on an M6; 32 spills out of the registers
        // and is several times slower. The smaller counts are for timing against it.
        var chosen: (Int, any MTLComputePipelineState)?
        var limit = 0
        for rows in rowsPerSIMDGroup.map({ [$0] }) ?? [16, 8, 4] {
            let pipeline = try library.pipeline("dn_state_\(rows)", constants: constants)
            limit = pipeline.maxTotalThreadsPerThreadgroup
            if 128 / rows * 32 <= limit {
                chosen = (rows, pipeline)
                break
            }
        }
        guard let chosen else { throw DeltaNetError.threadgroupTooSmall(limit) }
        (self.rowsPerSIMDGroup, state) = chosen
        guard state.threadExecutionWidth == 32 else {
            throw DeltaNetError.needsSIMDWidth32(state.threadExecutionWidth)
        }
        records = try gpu.buffer(bytes: Self.recordsBytes(shape, maxRows: maxRows))
    }

    /// One step of one layer. All buffers hold Float32, one row per token: `qkv` [rows, channels], `z` and `output`
    /// [rows, outputs], `alpha` and `beta` [rows, value heads] as the projections give them (see `DeltaNetShape`).
    /// On a concurrent encoder the step orders its own dispatches, but not those before and after it. The state counts
    /// as advanced at once, so the commands have to be run, or the state invalidated. Throws `stateInvalid` for an
    /// invalidated state.
    public func encode(_ encoder: any MTLComputeCommandEncoder, _ layer: DeltaNetState,
                       qkv: any MTLBuffer, qkvOffset: Int = 0,
                       z: any MTLBuffer, zOffset: Int = 0,
                       alpha: any MTLBuffer, alphaOffset: Int = 0,
                       beta: any MTLBuffer, betaOffset: Int = 0,
                       output: any MTLBuffer, outputOffset: Int = 0,
                       delta: (any MTLBuffer)? = nil, rows: Int) throws(DeltaNetError) {
        precondition(rows > 0 && rows <= maxRows, "1 to \(maxRows) rows")
        precondition((delta != nil) == writesDelta, "a delta buffer goes with writesDelta, and only with it")
        precondition(layer.shape == shape, "the state is of a model with other head counts")
        func holds(_ buffer: any MTLBuffer, _ offset: Int, _ columns: Int, alignment: Int, _ name: String) {
            precondition(offset >= 0 && offset % alignment == 0, "\(name) offset must be a multiple of \(alignment)")
            precondition(offset + rows * columns * MemoryLayout<Float>.stride <= buffer.length,
                         "\(name) is too short for \(rows) rows")
        }
        // qkv is read four values at a time, the rest one by one.
        holds(qkv, qkvOffset, shape.channels, alignment: 16, "qkv")
        holds(z, zOffset, shape.outputs, alignment: 4, "z")
        holds(alpha, alphaOffset, shape.valueHeads, alignment: 4, "alpha")
        holds(beta, betaOffset, shape.valueHeads, alignment: 4, "beta")
        holds(output, outputOffset, shape.outputs, alignment: 4, "output")
        if let delta { holds(delta, 0, shape.outputs, alignment: 4, "delta") }
        guard layer.isValid else { throw .stateInvalid }
        let channels = shape.channels
        let base = max(0, rows - layer.maxRollback)
        var step = (UInt32(rows), UInt32(base), UInt32(layer.carried))
        let length = MemoryLayout.size(ofValue: step)
        let old = layer.current, new = 1 - old
        let simd = MTLSize(width: 32, height: 1, depth: 1)

        encoder.setComputePipelineState(carry)
        encoder.setBytes(&step, length: length, index: 0)
        encoder.setBuffer(layer.history[old], offset: 0, index: 1)
        encoder.setBuffer(qkv, offset: qkvOffset, index: 2)
        encoder.setBuffer(layer.history[new], offset: 0, index: 3)
        encoder.dispatchThreads(MTLSize(width: channels / 4, height: rows - base + 3, depth: 1),
                                threadsPerThreadgroup: simd)

        encoder.setComputePipelineState(prepare)
        encoder.setBytes(&step, length: length, index: 0)
        encoder.setBuffer(layer.history[old], offset: 0, index: 1)
        encoder.setBuffer(qkv, offset: qkvOffset, index: 2)
        encoder.setBuffer(layer.weights, offset: 0, index: 3)
        encoder.setBuffer(alpha, offset: alphaOffset, index: 4)
        encoder.setBuffer(beta, offset: betaOffset, index: 5)
        encoder.setBuffer(layer.dt, offset: 0, index: 6)
        encoder.setBuffer(layer.a, offset: 0, index: 7)
        encoder.setBuffer(records, offset: 0, index: 8)
        encoder.setBuffer(layer.pending[new], offset: 0, index: 9)
        encoder.dispatchThreadgroups(MTLSize(width: channels / shape.headSize, height: rows, depth: 1),
                                     threadsPerThreadgroup: simd)

        encoder.orderAfterEarlierDispatches()  // The first two are independent; the state needs the records.
        encoder.setComputePipelineState(state)
        encoder.setBytes(&step, length: length, index: 0)
        encoder.setBuffer(layer.recurrent, offset: 0, index: 1)
        encoder.setBuffer(layer.pending[old], offset: 0, index: 2)
        encoder.setBuffer(records, offset: 0, index: 3)
        encoder.setBuffer(z, offset: zOffset, index: 4)
        encoder.setBuffer(layer.norm, offset: 0, index: 5)
        encoder.setBuffer(output, offset: outputOffset, index: 6)
        if let delta { encoder.setBuffer(delta, offset: 0, index: 7) }
        encoder.setThreadgroupMemoryLength(Self.chunk * shape.headSize * 4, index: 0)
        encoder.dispatchThreadgroups(
            MTLSize(width: shape.valueHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128 / rowsPerSIMDGroup * 32, height: 1, depth: 1))

        layer.stepped(rows: rows, base: base)
    }
}

extension CommandStream {
    /// `run` for commands that advance delta-net states: if the body throws or the GPU reports an error, the states
    /// count rows that never ran, so they are invalidated.
    public func run(advancing states: [DeltaNetState], dispatchType: MTLDispatchType = .serial,
                    _ body: (any MTLComputeCommandEncoder) throws -> Void) throws -> GPUTime {
        do {
            return try run(dispatchType: dispatchType, body)
        } catch {
            for state in states { state.invalidate() }
            throw error
        }
    }
}
