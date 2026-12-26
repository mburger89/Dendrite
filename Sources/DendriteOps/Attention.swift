import DendriteMetal
import Metal

/// How the attention work is cut up. The first four are of the path without accelerators; their defaults were the
/// fastest for 5 rows on an M6.
public struct AttentionTuning: Sendable {
    /// Query rows that one threadgroup handles together, at most 5. They share the reading of the keys.
    public var rowsPerBlock: Int
    /// Long caches are split between threadgroups, in chunks of at least this many keys.
    public var minKeysPerChunk: Int
    /// Keys scored before the values are summed: 8 to 64, a multiple of 8.
    public var keysPerStep: Int
    public var threads: Int
    /// From this many rows the accelerators do the products, where the chip has them. With few rows they have too few
    /// threadgroups to fill the GPU: at depth the other path is faster up to 4 rows and this one from 6. Near the start
    /// of a conversation the other one stays faster for longer, by microseconds (docs/proof-results.md).
    public var acceleratorFromRows: Int

    public init(rowsPerBlock: Int = 5, minKeysPerChunk: Int = 64, keysPerStep: Int = 64, threads: Int = 1024,
                acceleratorFromRows: Int = 6) {
        self.acceleratorFromRows = acceleratorFromRows
        self.rowsPerBlock = rowsPerBlock
        self.minKeysPerChunk = minKeysPerChunk
        self.keysPerStep = keysPerStep
        self.threads = threads
    }
}

/// Causal attention with a model's query heads over 4 key/value heads, then the sigmoid gate.
///
/// Many rows on a chip with neural accelerators (`attention_accelerator.metal`): one dispatch writes the queries as
/// halves, one does the rest, a tile of queries to a threadgroup, which reads its key/value head once.
///
/// Otherwise (`attention.metal`), two dispatches: the first takes every (key/value head, block of rows, chunk of keys)
/// and leaves unfinished sums, the second joins them. A block's query heads of one key/value head (6 or 4 a row) share
/// one read of it.
public final class Attention {
    private static let width = 256
    /// More threadgroups than this bring nothing, and each needs its own unfinished sums.
    private static let maxUnits = 128
    /// The queries and simdgroups of a threadgroup of the accelerators' kernel, which its file sets as `MT` and `NSG`.
    private static let tile = 32, simdgroups = 8

    private struct Accelerated {
        let convert, attend: any MTLComputePipelineState
        /// The queries as halves and what that rounding took away: 24 MB per thousand rows with 24 heads.
        let halves: any MTLBuffer
    }

    private let heads: HeadCounts
    private let attend: any MTLComputePipelineState
    private let merge: any MTLComputePipelineState
    private let tuning: AttentionTuning
    private let maxRows: Int
    private let sums: any MTLBuffer
    private let statistics: any MTLBuffer
    private let accelerated: Accelerated?

    public init(gpu: GPU, heads: HeadCounts, maxRows: Int,
                tuning: AttentionTuning = AttentionTuning()) throws(GPUError) {
        precondition((1...5).contains(tuning.rowsPerBlock) && tuning.minKeysPerChunk > 0)
        precondition(tuning.keysPerStep % 8 == 0 && (8...64).contains(tuning.keysPerStep))
        precondition(tuning.threads % 32 == 0 && tuning.threads >= 64)
        precondition(maxRows > 0 && tuning.acceleratorFromRows > 0)
        self.heads = heads
        let library = try KernelLibrary(gpu: gpu, sources: ["attention.metal"], bundle: .module, macros: heads.macros)
        attend = try library.pipeline("attend", constants: [:])
        merge = try library.pipeline("attend_merge", constants: [:])
        self.tuning = tuning
        self.maxRows = maxRows
        var accelerated: Accelerated?
        if gpu.hasAccelerators, maxRows >= tuning.acceleratorFromRows, #available(macOS 26, *) {
            let tensors = try KernelLibrary(gpu: gpu, sources: ["attention_accelerator.metal"], bundle: .module,
                                            languageVersion: .version4_0, macros: heads.macros)
            let attend = try tensors.pipeline("attend_accel", constants: [:])
            // A chip that cannot give the kernel its threadgroup does the attention in float, like one without
            // accelerators.
            if Self.acceleratorKernelFits(threads: attend.maxTotalThreadsPerThreadgroup,
                                          simdWidth: attend.threadExecutionWidth) {
                accelerated = Accelerated(
                    convert: try tensors.pipeline("attend_accel_queries", constants: [:]), attend: attend,
                    halves: try gpu.buffer(bytes: 2 * maxRows * heads.query * Self.width
                        * MemoryLayout<Float16>.stride))
            }
        }
        self.accelerated = accelerated

        // The most rows the float path can see, which is what its unfinished sums are sized for.
        let floatRows = accelerated == nil ? maxRows : min(maxRows, tuning.acceleratorFromRows - 1)
        let blocks = (floatRows + tuning.rowsPerBlock - 1) / tuning.rowsPerBlock
        let units = max(Self.maxUnits, KVCache.kvHeads * blocks)
        let queries = (heads.queriesPerKVHead * tuning.rowsPerBlock + 7) / 8 * 8
        sums = try gpu.buffer(bytes: units * queries * Self.width * MemoryLayout<Float>.stride)
        statistics = try gpu.buffer(bytes: units * queries * MemoryLayout<SIMD2<Float>>.stride)
    }

    static func acceleratorKernelFits(threads: Int, simdWidth: Int) -> Bool {
        threads >= simdgroups * 32 && simdWidth == 32
    }

    /// Whether a step of so many rows goes to the accelerators' kernel.
    func usesAccelerators(rows: Int) -> Bool {
        accelerated != nil && rows >= tuning.acceleratorFromRows
    }

    /// The bytes of the float path's unfinished sums, for the test of their size.
    var sumsLength: Int { sums.length }

    /// The size of the `queries` buffer for this many rows: their queries, and 8 spare ones, because the kernel loads
    /// queries in tiles of 8 and the last tile may reach past the last query.
    public static func queryBytes(rows: Int, heads: HeadCounts) -> Int {
        (rows * heads.query + 8) * width * MemoryLayout<Float>.stride
    }

    private struct Parameters {
        var rows: UInt32
        var position: UInt32
        var capacity: UInt32
        var rowsPerBlock: UInt32
        var blocks: UInt32
        var chunks: UInt32
        var keysPerChunk: UInt32
        var keysPerStep: UInt32
        var queriesPerUnit: UInt32
    }

    private func parameters(rows: Int, position: Int, capacity: Int) -> Parameters {
        let perBlock = min(tuning.rowsPerBlock, rows)
        let blocks = (rows + perBlock - 1) / perBlock
        let total = position + rows
        let wanted = (total + tuning.minKeysPerChunk - 1) / tuning.minKeysPerChunk
        let chunks = min(wanted, max(1, Self.maxUnits / (KVCache.kvHeads * blocks)))
        let step = tuning.keysPerStep
        let perChunk = ((total + chunks - 1) / chunks + step - 1) / step * step
        return Parameters(rows: UInt32(rows), position: UInt32(position), capacity: UInt32(capacity),
                          rowsPerBlock: UInt32(perBlock), blocks: UInt32(blocks),
                          chunks: UInt32((total + perChunk - 1) / perChunk), keysPerChunk: UInt32(perChunk),
                          keysPerStep: UInt32(step), queriesPerUnit: UInt32((heads.queriesPerKVHead * perBlock + 7) / 8 * 8))
    }

    /// `queries` is what `QueryKeyPrepare` writes, in a buffer of `queryBytes(rows:)`; `qg` still holds the gates. By
    /// the time the commands run, the cache must contain the rows' own keys and values, from `position` on. Commands of
    /// an earlier step on this cache must have finished: this writes to it from the CPU. Writes
    /// [rows, query heads × 256].
    public func encode(_ e: any MTLComputeCommandEncoder, queries: any MTLBuffer, qg: any MTLBuffer, cache: KVCache,
                       output: any MTLBuffer, rows: Int, position: Int) {
        precondition(rows > 0 && rows <= maxRows && position >= 0 && position + rows <= cache.capacity,
                     "the rows must fit")
        precondition(queries.length >= Self.queryBytes(rows: rows, heads: heads),
                     "the query buffer needs its spare room")
        if let accelerated, usesAccelerators(rows: rows) {
            encode(accelerated, e, queries: queries, qg: qg, cache: cache, output: output,
                   rows: rows, position: position)
            return
        }
        // This path loads keys and values in tiles of 8, so it reads places behind the last row, which get weight 0.
        // But 0 x NaN is NaN, and a reset or a `keep` leaves what was there: the values are zeroed, here and not by the
        // GPU, as the step's own commands write none of these places. A key that is not a number only spoils a score
        // that is not used.
        let stored = position + rows
        cache.clearValues(stored..<(stored + 7) / 8 * 8)

        var p = parameters(rows: rows, position: position, capacity: cache.capacity)
        let length = MemoryLayout<Parameters>.stride

        e.setComputePipelineState(attend)
        for (index, buffer) in [queries, cache.keyBuffer, cache.valueBuffer, sums, statistics].enumerated() {
            e.setBuffer(buffer, offset: 0, index: index)
        }
        e.setBytes(&p, length: length, index: 5)
        e.dispatchThreadgroups(
            MTLSize(width: Int(p.chunks), height: Int(p.blocks), depth: KVCache.kvHeads),
            threadsPerThreadgroup: MTLSize(width: min(tuning.threads, attend.maxTotalThreadsPerThreadgroup),
                                           height: 1, depth: 1))
        e.orderAfterEarlierDispatches()

        e.setComputePipelineState(merge)
        for (index, buffer) in [sums, statistics, qg, output].enumerated() {
            e.setBuffer(buffer, offset: 0, index: index)
        }
        e.setBytes(&p, length: length, index: 4)
        e.dispatchThreadgroups(MTLSize(width: heads.query, height: rows, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    private func encode(_ kernels: Accelerated, _ e: any MTLComputeCommandEncoder, queries: any MTLBuffer,
                        qg: any MTLBuffer, cache: KVCache, output: any MTLBuffer, rows: Int, position: Int) {
        var count = UInt32(rows * heads.query * Self.width)
        e.setComputePipelineState(kernels.convert)
        e.setBuffer(queries, offset: 0, index: 0)
        e.setBuffer(kernels.halves, offset: 0, index: 1)
        e.setBytes(&count, length: 4, index: 2)
        e.dispatchThreads(MTLSize(width: Int(count), height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        e.orderAfterEarlierDispatches()

        var shape = (UInt32(rows), UInt32(position), UInt32(cache.capacity))
        e.setComputePipelineState(kernels.attend)
        for (index, buffer) in [kernels.halves, cache.keyBuffer, cache.valueBuffer, qg, output].enumerated() {
            e.setBuffer(buffer, offset: 0, index: index)
        }
        e.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 5)
        e.dispatchThreadgroups(
            MTLSize(width: (rows * heads.queriesPerKVHead + Self.tile - 1) / Self.tile, height: KVCache.kvHeads,
                    depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.simdgroups * 32, height: 1, depth: 1))
    }
}
