import DendriteMetal
import Foundation
import Metal

/// The stored keys and values of one attention layer, as halves: [kvHead][token][256].
public final class KVCache {
    public static let kvHeads = 4
    public static let headWidth = 256

    /// Rounded up, so that the attention kernel may load whole tiles at the end.
    public let capacity: Int
    public let keyBuffer: any MTLBuffer
    public let valueBuffer: any MTLBuffer

    public init(gpu: GPU, maxTokens: Int) throws(GPUError) {
        precondition(maxTokens > 0, "room for at least one token")
        capacity = (maxTokens + 63) / 64 * 64
        let bytes = Self.kvHeads * capacity * Self.headWidth * MemoryLayout<Float16>.stride
        keyBuffer = try gpu.buffer(bytes: bytes)
        valueBuffer = try gpu.buffer(bytes: bytes)
    }

    /// One stored key, for tests and captures: the GPU must be done writing.
    public func keys(head: Int, position: Int) -> [Float] { read(keyBuffer, head, position) }
    public func values(head: Int, position: Int) -> [Float] { read(valueBuffer, head, position) }

    /// Zeroes the stored values of these tokens, in every head. Only while the GPU does not write them.
    func clearValues(_ positions: Range<Int>) {
        let token = Self.headWidth * MemoryLayout<Float16>.stride
        for head in 0..<Self.kvHeads {
            memset(valueBuffer.contents() + (head * capacity + positions.lowerBound) * token, 0, positions.count * token)
        }
    }

    private func read(_ buffer: any MTLBuffer, _ head: Int, _ position: Int) -> [Float] {
        precondition(head < Self.kvHeads && position < capacity)
        let start = (head * capacity + position) * Self.headWidth
        let halves = buffer.contents().bindMemory(to: Float16.self, capacity: buffer.length / 2)
        return (start..<start + Self.headWidth).map { Float(halves[$0]) }
    }
}

/// Everything between the three matrix multiplies and attention, in one dispatch: the RMS norm and rotary positions of
/// the queries and keys, and storing keys and values. Text only, so the three rotary sections share one position.
public final class QueryKeyPrepare {
    /// Only the first 64 of a head's 256 dimensions turn (`qwen35.rope.dimension_count`).
    static let rotated = 64

    private let heads: HeadCounts
    private let pipeline: any MTLComputePipelineState
    /// cos and sin for every position and pair, made once: the GPU's fast sine is not exact enough for large angles.
    private let angles: any MTLBuffer
    public let maxTokens: Int

    public init(gpu: GPU, heads: HeadCounts, maxTokens: Int, rotaryBase: Float = 1e7) throws(GPUError) {
        self.heads = heads
        let library = try KernelLibrary(gpu: gpu, sources: ["rotary.metal"], bundle: .module, macros: heads.macros)
        pipeline = try library.pipeline("prepare_qkv", constants: [:])
        self.maxTokens = maxTokens
        let pairs = Self.rotated / 2
        angles = try gpu.buffer(bytes: maxTokens * pairs * MemoryLayout<SIMD2<Float>>.stride)
        let table = angles.contents().bindMemory(to: SIMD2<Float>.self, capacity: maxTokens * pairs)
        // In Float and step by step, the way llama.cpp makes them.
        let step = powf(rotaryBase, -2 / Float(Self.rotated))
        for position in 0..<maxTokens {
            var theta = Float(position)
            for i in 0..<pairs {
                table[position * pairs + i] = SIMD2(cosf(theta), sinf(theta))
                theta *= step
            }
        }
    }

    private struct Parameters {
        var position: UInt32
        var capacity: UInt32
        var epsilon: Float
        var rows: UInt32
        var firstHead: UInt32
    }

    /// The heads of a row: the queries', then 4 of keys and 4 of values.
    private var headsPerRow: Int { heads.query + 2 * KVCache.kvHeads }

    /// Where the query of head `head` of row `row` starts in `queries`, in floats. The heads that share a key/value
    /// head lie together, row after row, which is the order attention reads them in.
    public func queryOffset(head: Int, row: Int, rows: Int) -> Int {
        let shared = heads.queriesPerKVHead
        return ((head / shared * rows + row) * shared + head % shared) * KVCache.headWidth
    }

    /// `qg` is [rows, query heads × 512] (per head 256 of query, then 256 of gate), `k` and `v` are [rows, 1024].
    /// Writes `queries` [4, rows, query heads / 4, 256] (see `queryOffset`) and the cache from `position` on.
    public func encode(_ e: any MTLComputeCommandEncoder, qg: any MTLBuffer, k: any MTLBuffer, v: any MTLBuffer,
                       queryWeight: any MTLBuffer, keyWeight: any MTLBuffer, epsilon: Float,
                       queries: any MTLBuffer, cache: KVCache, rows: Int, position: Int) {
        encode(e, firstHead: 0, buffers: [qg, k, v, queryWeight, keyWeight, angles, queries, cache.keyBuffer,
                                          cache.valueBuffer],
               epsilon: epsilon, cache: cache, rows: rows, position: position)
    }

    /// Only stores the keys and values: what `encode` does for them, and nothing for queries.
    public func encodeStore(_ e: any MTLComputeCommandEncoder, k: any MTLBuffer, v: any MTLBuffer,
                            keyWeight: any MTLBuffer, epsilon: Float, cache: KVCache, rows: Int, position: Int) {
        // The kernel's bindings for queries are filled with others; the heads that would touch them do not run.
        encode(e, firstHead: heads.query, buffers: [k, k, v, keyWeight, keyWeight, angles, v, cache.keyBuffer,
                                                        cache.valueBuffer],
               epsilon: epsilon, cache: cache, rows: rows, position: position)
    }

    private func encode(_ e: any MTLComputeCommandEncoder, firstHead: Int, buffers: [any MTLBuffer], epsilon: Float,
                        cache: KVCache, rows: Int, position: Int) {
        precondition(rows > 0 && position >= 0 && position + rows <= min(maxTokens, cache.capacity),
                     "the rows must fit the cache")
        var parameters = Parameters(position: UInt32(position), capacity: UInt32(cache.capacity), epsilon: epsilon,
                                    rows: UInt32(rows), firstHead: UInt32(firstHead))
        e.setComputePipelineState(pipeline)
        for (index, buffer) in buffers.enumerated() { e.setBuffer(buffer, offset: 0, index: index) }
        e.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: 9)
        // A threadgroup for each head of each row, 8 elements per thread.
        e.dispatchThreadgroups(MTLSize(width: headsPerRow - firstHead, height: rows, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
}
