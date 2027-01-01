import DendriteMetal
import Foundation
import Metal

/// The stored keys and values of one attention layer, as halves: [kvHead][token][head width].
public final class KVCache {
    public let shape: AttentionShape
    /// Rounded up, so that the attention kernel may load whole tiles at the end.
    public let capacity: Int
    public let keyBuffer: any MTLBuffer
    public let valueBuffer: any MTLBuffer

    private static func capacity(maxTokens: Int) -> Int { (maxTokens + 63) / 64 * 64 }
    /// The length of the keys' buffer, which is that of the values'.
    private static func bufferBytes(shape: AttentionShape, maxTokens: Int) -> Int {
        shape.kvHeads * capacity(maxTokens: maxTokens) * shape.headWidth * MemoryLayout<Float16>.stride
    }
    /// What the buffers of a cache for so many tokens take.
    package static func bytes(shape: AttentionShape, maxTokens: Int) -> Int {
        2 * bufferBytes(shape: shape, maxTokens: maxTokens)
    }

    public init(gpu: GPU, shape: AttentionShape, maxTokens: Int) throws(GPUError) {
        precondition(maxTokens > 0, "room for at least one token")
        self.shape = shape
        capacity = Self.capacity(maxTokens: maxTokens)
        let bytes = Self.bufferBytes(shape: shape, maxTokens: maxTokens)
        keyBuffer = try gpu.buffer(bytes: bytes)
        valueBuffer = try gpu.buffer(bytes: bytes)
    }

    /// One stored key, for tests and captures: the GPU must be done writing.
    public func keys(head: Int, position: Int) -> [Float] { read(keyBuffer, head, position) }
    public func values(head: Int, position: Int) -> [Float] { read(valueBuffer, head, position) }

    /// Zeroes the stored values of these tokens, in every head. Only while the GPU does not write them.
    func clearValues(_ positions: Range<Int>) {
        let token = shape.headWidth * MemoryLayout<Float16>.stride
        for head in 0..<shape.kvHeads {
            memset(valueBuffer.contents() + (head * capacity + positions.lowerBound) * token, 0, positions.count * token)
        }
    }

    private func read(_ buffer: any MTLBuffer, _ head: Int, _ position: Int) -> [Float] {
        precondition(head < shape.kvHeads && position < capacity)
        let start = (head * capacity + position) * shape.headWidth
        let halves = buffer.contents().bindMemory(to: Float16.self, capacity: buffer.length / 2)
        return (start..<start + shape.headWidth).map { Float(halves[$0]) }
    }
}

/// Everything between the three matrix multiplies and attention, in one dispatch: the biases where the model has them,
/// the RMS norm and rotary positions of the queries and keys, and storing keys and values. Text only, so the three
/// rotary sections share one position.
public final class QueryKeyPrepare {
    /// The biases the multiplies leave out: query heads × head width values, and key/value heads × head width each
    /// for keys and values.
    public struct Biases {
        public let query, key, value: any MTLBuffer

        public init(query: any MTLBuffer, key: any MTLBuffer, value: any MTLBuffer) {
            self.query = query
            self.key = key
            self.value = value
        }
    }

    private let shape: AttentionShape
    private let hasBiases: Bool
    private let pipeline: any MTLComputePipelineState
    private let positions: PositionTable
    public var maxTokens: Int { positions.maxTokens }

    public init(gpu: GPU, shape: AttentionShape, positions: PositionTable,
                hasBiases: Bool = false) throws(GPUError) {
        precondition(positions.rotated == shape.rotated, "the table was made for another shape")
        self.shape = shape
        self.hasBiases = hasBiases
        self.positions = positions
        var macros = shape.macros
        macros["DNR_BIASES"] = hasBiases ? 1 : 0
        macros["DNR_QUERY_SCALE"] = positions.scales == nil ? 0 : 1
        let library = try KernelLibrary(gpu: gpu, sources: ["rotary.metal"], bundle: OpsKernels.bundle(), macros: macros)
        pipeline = try library.pipeline("prepare_qkv", constants: [:])
    }

    private struct Parameters {
        var position: UInt32
        var capacity: UInt32
        var epsilon: Float
        var rows: UInt32
        var firstHead: UInt32
    }

    /// The heads of a row: the queries', then those of keys and of values.
    private var headsPerRow: Int { shape.queryHeads + 2 * shape.kvHeads }

    /// Where the query of head `head` of row `row` starts in `queries`, in floats. The heads that share a key/value
    /// head lie together, row after row, which is the order attention reads them in.
    public func queryOffset(head: Int, row: Int, rows: Int) -> Int {
        let shared = shape.queriesPerKVHead
        return ((head / shared * rows + row) * shared + head % shared) * shape.headWidth
    }

    /// `qg` is [rows, query heads × head width], with a gate twice that (per head the query, then the gate); `k` and
    /// `v` are [rows, key/value heads × head width]. The weights of the norms only where the shape has norms, the
    /// biases only where this was made with them. Writes `queries` (see `queryOffset`) and the cache from `position`
    /// on.
    public func encode(_ e: any MTLComputeCommandEncoder, qg: any MTLBuffer, k: any MTLBuffer, v: any MTLBuffer,
                       queryWeight: (any MTLBuffer)? = nil, keyWeight: (any MTLBuffer)? = nil, epsilon: Float,
                       biases: Biases? = nil, queries: any MTLBuffer, cache: KVCache, rows: Int, position: Int) {
        precondition((queryWeight != nil) == shape.hasNorms && (keyWeight != nil) == shape.hasNorms,
                     "the norms' weights go with a shape with norms")
        encode(e, firstHead: 0, buffers: [qg, k, v, queryWeight, keyWeight, positions.angles, queries], biases: biases,
               epsilon: epsilon, cache: cache, rows: rows, position: position)
    }

    /// Only stores the keys and values: what `encode` does for them, and nothing for queries.
    public func encodeStore(_ e: any MTLComputeCommandEncoder, k: any MTLBuffer, v: any MTLBuffer,
                            keyWeight: (any MTLBuffer)? = nil, epsilon: Float, biases: Biases? = nil, cache: KVCache,
                            rows: Int, position: Int) {
        precondition((keyWeight != nil) == shape.hasNorms, "the norms' weights go with a shape with norms")
        // The kernel's bindings for queries are filled with others; the heads that would touch them do not run.
        encode(e, firstHead: shape.queryHeads, buffers: [k, k, v, keyWeight, keyWeight, positions.angles, v],
               biases: biases, epsilon: epsilon, cache: cache, rows: rows, position: position)
    }

    /// `buffers` are those of bindings 0 to 6, nil where the kernel has none.
    private func encode(_ e: any MTLComputeCommandEncoder, firstHead: Int, buffers: [(any MTLBuffer)?],
                        biases: Biases?, epsilon: Float, cache: KVCache, rows: Int, position: Int) {
        precondition(rows > 0 && position >= 0 && position + rows <= min(maxTokens, cache.capacity),
                     "the rows must fit the cache")
        precondition(cache.shape == shape && (biases != nil) == hasBiases, "made for another shape")
        var parameters = Parameters(position: UInt32(position), capacity: UInt32(cache.capacity), epsilon: epsilon,
                                    rows: UInt32(rows), firstHead: UInt32(firstHead))
        e.setComputePipelineState(pipeline)
        for (index, buffer) in buffers.enumerated() where buffer != nil { e.setBuffer(buffer, offset: 0, index: index) }
        e.setBuffer(cache.keyBuffer, offset: 0, index: 7)
        e.setBuffer(cache.valueBuffer, offset: 0, index: 8)
        e.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: 9)
        if let biases {
            for (index, buffer) in [biases.query, biases.key, biases.value].enumerated() {
                e.setBuffer(buffer, offset: 0, index: 10 + index)
            }
        }
        if let scales = positions.scales { e.setBuffer(scales, offset: 0, index: 13) }
        // A threadgroup for each head of each row, a head's values shared by 32 threads.
        e.dispatchThreadgroups(MTLSize(width: headsPerRow - firstHead, height: rows, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
