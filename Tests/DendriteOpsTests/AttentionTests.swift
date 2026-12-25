import Foundation
import Metal
import Testing
import DendriteMetal
@testable import DendriteOps

private let width = Reference.width

/// Cached keys and values as floats that a half holds exactly, so that the reference reads the same numbers.
private func halves(_ random: inout SeededFloats, _ count: Int, scale: Float) -> [Float16] {
    (0..<count).map { _ in Float16(random.next() * scale) }
}

@Suite struct PrepareTests {
    /// Query norm and rotary, key norm, rotary and store, value store: one dispatch.
    @Test(arguments: [(1, 0), (5, 512), (17, 4000)])
    func prepareMatchesSwift(rows: Int, position: Int) throws {
        let gpu = try GPU()
        var random = SeededFloats(state: 5)
        let qg = random.floats(rows * 12288, scale: 4), k = random.floats(rows * 1024, scale: 4)
        let v = random.floats(rows * 1024, scale: 4)
        let qWeight = random.floats(width, scale: 2), kWeight = random.floats(width, scale: 2)
        let prepare = try QueryKeyPrepare(gpu: gpu, maxTokens: 8192)
        let cache = try KVCache(gpu: gpu, maxTokens: 8192)
        let q = try gpu.buffer(bytes: Attention.queryBytes(rows: rows))
        let qgBuffer = try floatBuffer(gpu, qg), kBuffer = try floatBuffer(gpu, k), vBuffer = try floatBuffer(gpu, v)
        let qWeights = try floatBuffer(gpu, qWeight), kWeights = try floatBuffer(gpu, kWeight)
        _ = try CommandStream(gpu: gpu).run { e in
            prepare.encode(e, qg: qgBuffer, k: kBuffer, v: vBuffer, queryWeight: qWeights, keyWeight: kWeights,
                           epsilon: Reference.epsilon, queries: q, cache: cache, rows: rows, position: position)
        }
        var expectedQ: [Float] = []
        for r in 0..<rows {
            for h in 0..<24 {
                let start = r * 12288 + h * 512
                let normed = Reference.norm(Array(qg[start..<start + width]), qWeight)
                expectedQ += Reference.rotate(normed, position: position + r)
            }
        }
        var ourQ: [Float] = []
        for r in 0..<rows {
            for h in 0..<24 {
                let offset = QueryKeyPrepare.queryOffset(head: h, row: r, rows: rows)
                ourQ += floats(q, offset: offset * 4, count: width)
            }
        }
        #expect(relativeError(ourQ, expectedQ) < 1e-5)
        for h in 0..<4 {
            var ourKeys: [Float] = [], expectedKeys: [Float] = [], ourValues: [Float] = [], expectedValues: [Float] = []
            for r in 0..<rows {
                let start = r * 1024 + h * width
                let normed = Reference.norm(Array(k[start..<start + width]), kWeight)
                expectedKeys += Reference.rotate(normed, position: position + r).map { Float(Float16($0)) }
                expectedValues += v[start..<start + width].map { Float(Float16($0)) }
                ourKeys += cache.keys(head: h, position: position + r)
                ourValues += cache.values(head: h, position: position + r)
            }
            #expect(relativeError(ourKeys, expectedKeys) < 1e-3)
            #expect(ourValues == expectedValues)
        }
    }
}

@Suite struct AttentionTests {
    static let cases: [(rows: Int, position: Int)] = [
        (1, 0), (5, 0), (1, 512), (5, 512), (17, 63), (511, 1), (512, 0), (5, 4096), (1, 4096), (64, 1000),
    ]

    @Test(arguments: cases, [AttentionTuning(), AttentionTuning(rowsPerBlock: 4, minKeysPerChunk: 64, keysPerStep: 32),
                             AttentionTuning(acceleratorFromRows: 1)])
    func attentionMatchesSwift(shape: (rows: Int, position: Int), tuning: AttentionTuning) throws {
        let (rows, position) = shape
        let gpu = try GPU()
        var random = SeededFloats(state: 6)
        let cache = try KVCache(gpu: gpu, maxTokens: position + rows)
        let capacity = cache.capacity
        let keys = halves(&random, 4 * capacity * width, scale: 2)
        let values = halves(&random, 4 * capacity * width, scale: 2)
        keys.withUnsafeBytes { cache.keyBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        values.withUnsafeBytes { cache.valueBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        // Large enough that the softmax is peaked, as it is in a real model.
        let q = random.floats(rows * 6144, scale: 3)
        let qg = random.floats(rows * 12288, scale: 3)
        let attention = try Attention(gpu: gpu, maxRows: rows, tuning: tuning)
        #expect(attention.usesAccelerators(rows: rows) == (gpu.hasAccelerators && rows >= tuning.acceleratorFromRows))
        let output = try gpu.buffer(bytes: rows * 6144 * 4)
        let qBuffer = try gpu.buffer(bytes: Attention.queryBytes(rows: rows)), qgBuffer = try floatBuffer(gpu, qg)
        let stored = qBuffer.contents().bindMemory(to: Float.self, capacity: rows * 6144)
        for r in 0..<rows {
            for h in 0..<24 {
                let offset = QueryKeyPrepare.queryOffset(head: h, row: r, rows: rows)
                for d in 0..<width { stored[offset + d] = q[(r * 24 + h) * width + d] }
            }
        }
        _ = try CommandStream(gpu: gpu).run { e in
            attention.encode(e, queries: qBuffer, qg: qgBuffer, cache: cache, output: output,
                             rows: rows, position: position)
        }
        // Every row when that is quick in a debug build, otherwise the edges of the blocks.
        let checked = rows <= 17 ? Array(0..<rows) : [0, 1, 4, 5, 63, rows / 2, rows - 2, rows - 1].filter { $0 < rows }
        let floatKeys = keys.map { Float($0) }, floatValues = values.map { Float($0) }
        var ours: [Float] = [], expected: [Float] = []
        for r in checked {
            ours += floats(output, offset: r * 6144 * 4, count: 6144)
            for h in 0..<24 {
                let query = Array(q[(r * 24 + h) * width..<(r * 24 + h + 1) * width])
                let out = Reference.attention(query: query, keys: floatKeys, values: floatValues, capacity: capacity,
                                              kvHead: h / 6, visible: position + r + 1)
                let gate = r * 12288 + h * 512 + width
                expected += (0..<width).map { out[$0] / (1 + exp(-qg[gate + $0])) }
            }
        }
        #expect(relativeError(ours, expected) < 2e-5)
    }
}

/// The accelerators' path for many rows against the float one, row by row, on made-up values: at depths no capture
/// reaches, and where the softmax is hard.
@Suite(.serialized) struct AttentionAcceleratorTests {
    struct Shape: Sendable, CustomTestStringConvertible {
        var rows: Int, position: Int
        var queries: Float = 3, keys: Float = 2, values: Float = 2
        var testDescription: String { "\(rows) rows at \(position), q \(queries), k \(keys)" }
    }

    static let shapes: [Shape] = [
        // Depth, and row counts that leave a tile of queries part empty.
        Shape(rows: 512, position: 4096), Shape(rows: 33, position: 7000), Shape(rows: 1, position: 7680),
        Shape(rows: 8, position: 4097), Shape(rows: 130, position: 4159),
        // No stored keys: every query but the last is masked in most steps of its tile.
        Shape(rows: 512, position: 0), Shape(rows: 1, position: 0),
        // The first row sees exactly the first step of 192 keys: all of the next is masked for it, not for the others.
        Shape(rows: 40, position: 191),
        // A very peaked softmax, and scores far beyond the range of a half.
        Shape(rows: 40, position: 4096, queries: 40), Shape(rows: 40, position: 700, queries: 3000, keys: 200),
        // Values as large as a model's get.
        Shape(rows: 40, position: 4096, values: 300),
    ]

    /// A cache and the queries and gates of one step, with made-up values.
    private struct Rig {
        let gpu: GPU
        let cache: KVCache
        let queries, gates: any MTLBuffer
        let rows, position: Int

        init(_ shape: Shape) throws {
            gpu = try GPU()
            var random = SeededFloats(state: 7)
            rows = shape.rows
            position = shape.position
            cache = try KVCache(gpu: gpu, maxTokens: position + rows)
            let count = 4 * cache.capacity * width
            for (buffer, scale) in [(cache.keyBuffer, shape.keys), (cache.valueBuffer, shape.values)] {
                let values = halves(&random, count, scale: scale)
                values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            }
            queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows))
            let stored = queries.contents().bindMemory(to: Float.self, capacity: rows * 6144)
            for i in 0..<rows * 6144 { stored[i] = random.next() * shape.queries }
            gates = try floatBuffer(gpu, random.floats(rows * 12288, scale: 3))
        }

        /// The path the rows take when the accelerators start at `from` rows.
        func attention(from: Int) throws -> Attention {
            let attention = try Attention(gpu: gpu, maxRows: rows, tuning: AttentionTuning(acceleratorFromRows: from))
            #expect(attention.usesAccelerators(rows: rows) == (rows >= from))
            return attention
        }

        func run(_ attention: Attention, into output: any MTLBuffer, _ stream: CommandStream) throws {
            _ = try stream.run { e in
                attention.encode(e, queries: queries, qg: gates, cache: cache, output: output,
                                 rows: rows, position: position)
            }
        }

        func output(from: Int) throws -> [Float] {
            let output = try gpu.buffer(bytes: rows * 6144 * 4)
            try run(attention(from: from), into: output, CommandStream(gpu: gpu))
            return floats(output, count: rows * 6144)
        }
    }

    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true), arguments: shapes)
    func matchesTheFloatPath(shape: Shape) throws {
        let rig = try Rig(shape)
        let error = worstRowError(try rig.output(from: 1), try rig.output(from: .max), outputs: 6144)
        print("accelerated attention, \(shape): worst row \(error)")
        #expect(error < 1e-3)
    }

    /// The kernel runs some of its cooperative operations with no barrier between them, which the language allows. The
    /// same step has to give the same bits every time. `DENDRITE_REPEATS` asks for a longer run.
    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true),
          arguments: [Shape(rows: 512, position: 4096), Shape(rows: 33, position: 7000)])
    func givesTheSameBitsEveryTime(shape: Shape) throws {
        let repeats = ProcessInfo.processInfo.environment["DENDRITE_REPEATS"].flatMap(Int.init) ?? 100
        let rig = try Rig(shape)
        let attention = try rig.attention(from: 1)
        let stream = try CommandStream(gpu: rig.gpu)
        let bytes = shape.rows * 6144 * 4
        let first = try rig.gpu.buffer(bytes: bytes), again = try rig.gpu.buffer(bytes: bytes)
        try rig.run(attention, into: first, stream)
        var differing = 0
        for _ in 1..<repeats {
            memset(again.contents(), 0, bytes)
            try rig.run(attention, into: again, stream)
            if memcmp(first.contents(), again.contents(), bytes) != 0 { differing += 1 }
        }
        print("accelerated attention, \(shape): \(differing) of \(repeats - 1) repeats differ")
        #expect(differing == 0)
    }

    /// A NaN must reach the output, where the sampler's caller can see it, rather than be dropped by the `max` of the
    /// softmax or by the matrix unit.
    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true))
    func aNaNReachesTheOutput() throws {
        let rows = 8, position = 300
        func isNaN(_ output: [Float], row: Int, head: Int) -> Bool {
            output[(row * 24 + head) * width..<(row * 24 + head + 1) * width].allSatisfy(\.isNaN)
        }
        func isFinite(_ output: [Float], row: Int, head: Int) -> Bool {
            output[(row * 24 + head) * width..<(row * 24 + head + 1) * width].allSatisfy(\.isFinite)
        }

        let query = try Rig(Shape(rows: rows, position: position))
        query.queries.contents().bindMemory(to: Float.self, capacity: rows * 6144)[
            QueryKeyPrepare.queryOffset(head: 7, row: 3, rows: rows) + 5] = .nan
        let fromQuery = try query.output(from: 1)
        for row in 0..<rows {
            for head in 0..<24 {
                let expected = row == 3 && head == 7
                #expect(expected ? isNaN(fromQuery, row: row, head: head) : isFinite(fromQuery, row: row, head: head),
                        "a NaN query of row 3, head 7: output of row \(row), head \(head)")
            }
        }

        // A stored key of key/value head 2, which the query heads 12 to 17 read.
        let key = try Rig(Shape(rows: rows, position: position))
        key.cache.keyBuffer.contents().bindMemory(to: Float16.self, capacity: key.cache.keyBuffer.length / 2)[
            (2 * key.cache.capacity + 100) * width + 9] = .nan
        let fromKey = try key.output(from: 1)
        for row in 0..<rows {
            for head in 0..<24 {
                let expected = (12..<18).contains(head)
                #expect(expected ? isNaN(fromKey, row: row, head: head) : isFinite(fromKey, row: row, head: head),
                        "a NaN key of kv head 2: output of row \(row), head \(head)")
            }
        }
    }

    @Test func aPipelineWithTooFewThreadsIsNotUsed() {
        #expect(Attention.acceleratorKernelFits(threads: 256, simdWidth: 32))
        #expect(Attention.acceleratorKernelFits(threads: 1024, simdWidth: 32))
        #expect(!Attention.acceleratorKernelFits(threads: 224, simdWidth: 32))
        #expect(!Attention.acceleratorKernelFits(threads: 1024, simdWidth: 16))
    }

    /// With accelerators the float path only sees rows below the limit, and its sums are no larger than those need.
    @Test func theFloatPathsSumsAreSizedForItsRows() throws {
        let gpu = try GPU()
        let attention = try Attention(gpu: gpu, maxRows: 512)
        let units = gpu.hasAccelerators ? 128 : 412
        #expect(attention.sumsLength == units * 32 * width * 4)
    }
}
