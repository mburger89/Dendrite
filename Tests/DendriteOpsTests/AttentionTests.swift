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
    @Test(arguments: bothSizes, [(1, 0), (5, 512), (17, 4000)])
    func prepareMatchesSwift(heads: HeadCounts, shape: (rows: Int, position: Int)) throws {
        let (rows, position) = shape, count = heads.query
        let gpu = try GPU()
        var random = SeededFloats(state: 5)
        let qg = random.floats(rows * count * 512, scale: 4), k = random.floats(rows * 1024, scale: 4)
        let v = random.floats(rows * 1024, scale: 4)
        let qWeight = random.floats(width, scale: 2), kWeight = random.floats(width, scale: 2)
        let table = try PositionTable(gpu: gpu, shape: heads.attention, base: Reference.base, arithmetic: .llamaSteps,
                                      maxTokens: 8192)
        let prepare = try QueryKeyPrepare(gpu: gpu, shape: heads.attention, positions: table)
        let cache = try KVCache(gpu: gpu, shape: heads.attention, maxTokens: 8192)
        let q = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: heads.attention))
        let qgBuffer = try floatBuffer(gpu, qg), kBuffer = try floatBuffer(gpu, k), vBuffer = try floatBuffer(gpu, v)
        let qWeights = try floatBuffer(gpu, qWeight), kWeights = try floatBuffer(gpu, kWeight)
        _ = try CommandStream(gpu: gpu).run { e in
            prepare.encode(e, qg: qgBuffer, k: kBuffer, v: vBuffer, queryWeight: qWeights, keyWeight: kWeights,
                           epsilon: Reference.epsilon, queries: q, cache: cache, rows: rows, position: position)
        }
        var expectedQ: [Float] = []
        for r in 0..<rows {
            for h in 0..<count {
                let start = (r * count + h) * 512
                let normed = Reference.norm(Array(qg[start..<start + width]), qWeight)
                expectedQ += Reference.rotate(normed, position: position + r)
            }
        }
        var ourQ: [Float] = []
        for r in 0..<rows {
            for h in 0..<count {
                let offset = prepare.queryOffset(head: h, row: r, rows: rows)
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

    /// The shape's own tuning, the largest block it can have, a block of 4 with a shorter step, and the accelerators
    /// from the first row. Each different setting once: for Qwen3.5 the first two are the same.
    static func tunings(_ shape: AttentionShape) -> [AttentionTuning] {
        let largest = AttentionTuning(rowsPerBlock: shape.maxRowsPerBlock)
        let smaller = AttentionTuning(rowsPerBlock: min(4, shape.maxRowsPerBlock), minKeysPerChunk: 64, keysPerStep: 32)
        var accelerated = shape.defaultTuning
        accelerated.acceleratorFromRows = 1
        var seen: Set<[Int]> = []
        return [shape.defaultTuning, largest, smaller, accelerated].filter {
            seen.insert([$0.rowsPerBlock, $0.minKeysPerChunk, $0.keysPerStep, $0.threads, $0.acceleratorFromRows]).inserted
        }
    }

    @Test(arguments: allShapes, cases)
    func attentionMatchesSwift(attention: AttentionShape, shape: (rows: Int, position: Int)) throws {
        for tuning in Self.tunings(attention) { try check(attention, shape, tuning) }
    }

    private func check(_ heads: AttentionShape, _ shape: (rows: Int, position: Int), _ tuning: AttentionTuning) throws {
        let width = heads.headWidth, count = heads.queryHeads, queryWidth = count * width
        let (rows, position) = shape
        let gpu = try GPU()
        var random = SeededFloats(state: 6)
        let cache = try KVCache(gpu: gpu, shape: heads, maxTokens: position + rows)
        let capacity = cache.capacity
        let keys = halves(&random, heads.kvHeads * capacity * width, scale: 2)
        let values = halves(&random, heads.kvHeads * capacity * width, scale: 2)
        keys.withUnsafeBytes { cache.keyBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        values.withUnsafeBytes { cache.valueBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        // Large enough that the softmax is peaked, as it is in a real model.
        let q = random.floats(rows * queryWidth, scale: 3)
        let qg = heads.hasGate ? random.floats(rows * 2 * queryWidth, scale: 3) : []
        let attention = try Attention(gpu: gpu, shape: heads, maxRows: rows, tuning: tuning)
        let table = try PositionTable(gpu: gpu, shape: heads, base: Reference.base, arithmetic: .llamaSteps, maxTokens: 1)
        let prepare = try QueryKeyPrepare(gpu: gpu, shape: heads, positions: table)
        #expect(attention.usesAccelerators(rows: rows) == (gpu.hasAccelerators && rows >= tuning.acceleratorFromRows))
        let output = try gpu.buffer(bytes: rows * queryWidth * 4)
        let qBuffer = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: heads))
        let qgBuffer = heads.hasGate ? try floatBuffer(gpu, qg) : nil
        let stored = qBuffer.contents().bindMemory(to: Float.self, capacity: rows * queryWidth)
        for r in 0..<rows {
            for h in 0..<count {
                let offset = prepare.queryOffset(head: h, row: r, rows: rows)
                for d in 0..<width { stored[offset + d] = q[(r * count + h) * width + d] }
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
            ours += floats(output, offset: r * queryWidth * 4, count: queryWidth)
            for h in 0..<count {
                let query = Array(q[(r * count + h) * width..<(r * count + h + 1) * width])
                let out = Reference.attention(query: query, keys: floatKeys, values: floatValues, capacity: capacity,
                                              kvHead: h / heads.queriesPerKVHead, visible: position + r + 1)
                guard heads.hasGate else {
                    expected += out
                    continue
                }
                let gate = (r * count + h) * 2 * width + width
                expected += (0..<width).map { out[$0] / (1 + exp(-qg[gate + $0])) }
            }
        }
        #expect(relativeError(ours, expected) < 2e-5, "\(tuning)")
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
        let heads: AttentionShape
        /// The queries' numbers in a row.
        let gatedWidth: Int
        let cache: KVCache
        let queries: any MTLBuffer
        /// Nil without a gate.
        let gates: (any MTLBuffer)?
        let rows, position: Int

        init(_ heads: AttentionShape, _ shape: Shape) throws {
            gpu = try GPU()
            self.heads = heads
            gatedWidth = heads.queryHeads * heads.headWidth
            var random = SeededFloats(state: 7)
            rows = shape.rows
            position = shape.position
            cache = try KVCache(gpu: gpu, shape: heads, maxTokens: position + rows)
            let count = heads.kvHeads * cache.capacity * heads.headWidth
            for (buffer, scale) in [(cache.keyBuffer, shape.keys), (cache.valueBuffer, shape.values)] {
                let values = halves(&random, count, scale: scale)
                values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            }
            queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: heads))
            let stored = queries.contents().bindMemory(to: Float.self, capacity: rows * gatedWidth)
            for i in 0..<rows * gatedWidth { stored[i] = random.next() * shape.queries }
            gates = heads.hasGate ? try floatBuffer(gpu, random.floats(rows * 2 * gatedWidth, scale: 3)) : nil
        }

        /// The path the rows take when the accelerators start at `from` rows.
        func attention(from: Int) throws -> Attention {
            var tuning = heads.defaultTuning
            tuning.acceleratorFromRows = from
            let attention = try Attention(gpu: gpu, shape: heads, maxRows: rows, tuning: tuning)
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
            let output = try gpu.buffer(bytes: rows * gatedWidth * 4)
            try run(attention(from: from), into: output, CommandStream(gpu: gpu))
            return floats(output, count: rows * gatedWidth)
        }
    }

    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true), arguments: allShapes, shapes)
    func matchesTheFloatPath(heads: AttentionShape, shape: Shape) throws {
        let rig = try Rig(heads, shape)
        let error = worstRowError(try rig.output(from: 1), try rig.output(from: .max), outputs: rig.gatedWidth)
        print("accelerated attention, \(shape): worst row \(error)")
        #expect(error < 1e-3)
    }

    /// The kernel runs some of its cooperative operations with no barrier between them, which the language allows. The
    /// same step has to give the same bits every time. `DENDRITE_REPEATS` asks for a longer run.
    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true),
          arguments: allShapes, [Shape(rows: 512, position: 4096), Shape(rows: 33, position: 7000)])
    func givesTheSameBitsEveryTime(heads: AttentionShape, shape: Shape) throws {
        let repeats = ProcessInfo.processInfo.environment["DENDRITE_REPEATS"].flatMap(Int.init) ?? 100
        let rig = try Rig(heads, shape)
        let attention = try rig.attention(from: 1)
        let stream = try CommandStream(gpu: rig.gpu)
        let bytes = shape.rows * rig.gatedWidth * 4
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
    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true), arguments: allShapes)
    func aNaNReachesTheOutput(heads: AttentionShape) throws {
        let rows = 8, position = 300, count = heads.queryHeads, perKVHead = heads.queriesPerKVHead
        let width = heads.headWidth
        func isNaN(_ output: [Float], row: Int, head: Int) -> Bool {
            output[(row * count + head) * width..<(row * count + head + 1) * width].allSatisfy(\.isNaN)
        }
        func isFinite(_ output: [Float], row: Int, head: Int) -> Bool {
            output[(row * count + head) * width..<(row * count + head + 1) * width].allSatisfy(\.isFinite)
        }

        let query = try Rig(heads, Shape(rows: rows, position: position))
        let table = try PositionTable(gpu: query.gpu, shape: heads, base: Reference.base, arithmetic: .llamaSteps, maxTokens: 1)
        let prepare = try QueryKeyPrepare(gpu: query.gpu, shape: heads, positions: table)
        query.queries.contents().bindMemory(to: Float.self, capacity: rows * query.gatedWidth)[
            prepare.queryOffset(head: 7, row: 3, rows: rows) + 5] = .nan
        let fromQuery = try query.output(from: 1)
        for row in 0..<rows {
            for head in 0..<count {
                let expected = row == 3 && head == 7
                #expect(expected ? isNaN(fromQuery, row: row, head: head) : isFinite(fromQuery, row: row, head: head),
                        "a NaN query of row 3, head 7: output of row \(row), head \(head)")
            }
        }

        // A stored key of key/value head 2, which the third group of query heads reads.
        let key = try Rig(heads, Shape(rows: rows, position: position))
        key.cache.keyBuffer.contents().bindMemory(to: Float16.self, capacity: key.cache.keyBuffer.length / 2)[
            (2 * key.cache.capacity + 100) * width + 9] = .nan
        let fromKey = try key.output(from: 1)
        for row in 0..<rows {
            for head in 0..<count {
                let expected = (2 * perKVHead..<3 * perKVHead).contains(head)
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

    /// With accelerators the float path only sees rows below the limit, and its sums are no larger than those need:
    /// a block's queries, rounded up to the tiles of 8, in each unit.
    @Test(arguments: [(AttentionShape.qwen27B, 32), (.qwen9B, 24), (.plain32, 24), (.qwen3, 24), (.qwen25, 32)])
    func theFloatPathsSumsAreSizedForItsRows(heads: AttentionShape, queries: Int) throws {
        let gpu = try GPU()
        var tuning = heads.defaultTuning
        tuning.rowsPerBlock = min(5, heads.maxRowsPerBlock)
        let attention = try Attention(gpu: gpu, shape: heads, maxRows: 512, tuning: tuning)
        let blocks = (512 + tuning.rowsPerBlock - 1) / tuning.rowsPerBlock
        let units = gpu.hasAccelerators ? 128 : max(128, heads.kvHeads * blocks)
        #expect(attention.sumsLength == units * queries * heads.headWidth * 4)
    }

    /// Several shapes in one process, each made before another runs and then run in turns, in one command buffer: a
    /// kernel compiled for one must never serve another.
    @Test(arguments: [bothSizes.map(\.attention), [.qwen27B, .plain32], [.plain32, .qwen3], [.qwen25, .plain32]],
          [1, 8])
    func twoShapesInOneProcess(pair: [AttentionShape], rows: Int) throws {
        let gpu = try GPU()
        let shape = Shape(rows: rows, position: 300)
        let rigs = try pair.map { try Rig($0, shape) }
        // One row takes the float kernel and eight the accelerators', so that both kernels are run in turns.
        let from = rows == 1 ? Int.max : rows
        let attentions = try rigs.map { try $0.attention(from: from) }
        let alone = try rigs.map { try $0.output(from: from) }
        let outputs = try rigs.map { try gpu.buffer(bytes: rows * $0.gatedWidth * 4) }
        _ = try CommandStream(gpu: gpu).run { e in
            for index in [0, 1, 0, 1] {
                attentions[index].encode(e, queries: rigs[index].queries, qg: rigs[index].gates,
                                         cache: rigs[index].cache, output: outputs[index], rows: rows,
                                         position: shape.position)
            }
        }
        for (index, rig) in rigs.enumerated() {
            #expect(floats(outputs[index], count: rows * rig.gatedWidth) == alone[index], "\(rig.heads)")
        }
    }
}
