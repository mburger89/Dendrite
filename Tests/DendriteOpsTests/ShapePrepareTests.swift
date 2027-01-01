import DendriteMetal
@testable import DendriteOps
import Foundation
import Metal
import Testing

/// The preparing kernel for the shapes that are not Qwen3.5's, against plain Swift written from the formulas: the
/// norm where there is one, biases, the positions as llama.cpp makes them, the query scale, and what is stored.
@Suite struct ShapePrepareTests {
    struct Setting: Sendable, CustomTestStringConvertible {
        let shape: AttentionShape
        let positions: PositionReference
        var scale: PositionTable.QueryScale?
        var testDescription: String { "\(shape.testDescription), base \(positions.base)" }
    }

    static let settings = [
        Setting(shape: .plain32, positions: ReferenceSettings.devstral, scale: ReferenceSettings.devstralScale),
        Setting(shape: .plain32, positions: ReferenceSettings.llama),
        Setting(shape: .qwen3, positions: ReferenceSettings.qwen),
        Setting(shape: .qwen25, positions: ReferenceSettings.qwen),
    ]
    /// Single rows at the positions where the scale steps, and a step of 512 rows over 8,192.
    static let steps: [(rows: Int, position: Int)] = [(1, 0), (1, 1), (1, 8191), (1, 8192), (1, 20_000), (5, 8190),
                                                      (512, 7936)]

    @Test(arguments: settings, [false, true])
    func matchesSwift(setting: Setting, biased: Bool) throws {
        for step in Self.steps { try check(setting, biased: biased, rows: step.rows, position: step.position) }
    }

    private func check(_ setting: Setting, biased: Bool, rows: Int, position: Int) throws {
        let shape = setting.shape, width = shape.headWidth, count = shape.queryHeads, kv = shape.kvHeads
        let gpu = try GPU()
        var random = SeededFloats(state: 9)
        let q = random.floats(rows * count * width, scale: 4), k = random.floats(rows * kv * width, scale: 4)
        let v = random.floats(rows * kv * width, scale: 4)
        let qWeight = random.floats(width, scale: 2), kWeight = random.floats(width, scale: 2)
        let qBias = biased ? random.floats(count * width, scale: 3) : [Float](repeating: 0, count: count * width)
        let kBias = biased ? random.floats(kv * width, scale: 3) : [Float](repeating: 0, count: kv * width)
        let vBias = biased ? random.floats(kv * width, scale: 3) : [Float](repeating: 0, count: kv * width)
        let table = try PositionTable(gpu: gpu, shape: shape, base: setting.positions.base,
                                      arithmetic: .llamaSteps, maxTokens: position + rows, stretch: setting.positions.stretch,
                                      queryScale: setting.scale)
        let prepare = try QueryKeyPrepare(gpu: gpu, shape: shape, positions: table, hasBiases: biased)
        let cache = try KVCache(gpu: gpu, shape: shape, maxTokens: position + rows)
        let queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: shape))
        let inputs = try [q, k, v].map { try floatBuffer(gpu, $0) }
        let weights = shape.hasNorms ? try [qWeight, kWeight].map { try floatBuffer(gpu, $0) } : []
        let biases = biased ? QueryKeyPrepare.Biases(query: try floatBuffer(gpu, qBias),
                                                     key: try floatBuffer(gpu, kBias),
                                                     value: try floatBuffer(gpu, vBias)) : nil
        _ = try CommandStream(gpu: gpu).run { e in
            prepare.encode(e, qg: inputs[0], k: inputs[1], v: inputs[2], queryWeight: weights.first,
                           keyWeight: weights.last, epsilon: Reference.epsilon, biases: biases, queries: queries,
                           cache: cache, rows: rows, position: position)
        }
        func head(_ values: [Float], _ index: Int, _ bias: [Float], _ biasIndex: Int) -> [Float] {
            (0..<width).map { values[index * width + $0] + bias[biasIndex * width + $0] }
        }
        func turned(_ x: [Float], _ weight: [Float], _ token: Int) -> [Float] {
            setting.positions.rotate(shape.hasNorms ? Reference.norm(x, weight) : x, position: token,
                                     pairs: shape.pairs)
        }
        var ourQ: [Float] = [], expectedQ: [Float] = []
        var ourK: [Float] = [], expectedK: [Float] = [], ourV: [Float] = [], expectedV: [Float] = []
        // Every row when the step is small, otherwise those around the edges and 8,192.
        let checked = rows <= 5 ? Array(0..<rows) : [0, 1, 255, 256, 257, rows - 1]
        for r in checked {
            let token = position + r
            let factor = setting.scale.map {
                Float(log(Double(floorf(Float(token) / Float($0.length))) + 1) * Double($0.scale) + 1)
            } ?? 1
            for h in 0..<count {
                expectedQ += turned(head(q, r * count + h, qBias, h), qWeight, token).map { $0 * factor }
                ourQ += floats(queries, offset: prepare.queryOffset(head: h, row: r, rows: rows) * 4, count: width)
            }
            for h in 0..<kv {
                expectedK += turned(head(k, r * kv + h, kBias, h), kWeight, token).map { Float(Float16($0)) }
                expectedV += head(v, r * kv + h, vBias, h).map { Float(Float16($0)) }
                ourK += cache.keys(head: h, position: token)
                ourV += cache.values(head: h, position: token)
            }
        }
        let message = Comment(rawValue: "\(rows) rows at \(position)")
        #expect(relativeError(ourQ, expectedQ) < 1e-5, message)
        #expect(relativeError(ourK, expectedK) < 1e-3, message)
        #expect(relativeError(ourV, expectedV) < 1e-3, message)
        if !biased { #expect(ourV == expectedV, message) }
    }

    /// `encodeStore`, which the guessing layer takes, stores what `encode` does, bit for bit: without norms, with
    /// them and with biases.
    @Test(arguments: [AttentionShape.plain32, .qwen3, .qwen25], [false, true])
    func encodeStoreStoresWhatEncodeDoes(shape: AttentionShape, biased: Bool) throws {
        let width = shape.headWidth, kv = shape.kvHeads, rows = 5, position = 8190
        let gpu = try GPU()
        var random = SeededFloats(state: 11)
        func buffer(_ count: Int) throws -> any MTLBuffer { try floatBuffer(gpu, random.floats(count, scale: 3)) }
        let q = try buffer(rows * shape.queryHeads * width), k = try buffer(rows * kv * width)
        let v = try buffer(rows * kv * width)
        let qWeight = shape.hasNorms ? try buffer(width) : nil, kWeight = shape.hasNorms ? try buffer(width) : nil
        let biases = biased ? QueryKeyPrepare.Biases(query: try buffer(shape.queryHeads * width),
                                                     key: try buffer(kv * width), value: try buffer(kv * width)) : nil
        let table = try PositionTable(gpu: gpu, shape: shape, base: 1e6, arithmetic: .llamaSteps,
                                      maxTokens: position + rows)
        let prepare = try QueryKeyPrepare(gpu: gpu, shape: shape, positions: table, hasBiases: biased)
        let whole = try KVCache(gpu: gpu, shape: shape, maxTokens: position + rows)
        let stored = try KVCache(gpu: gpu, shape: shape, maxTokens: position + rows)
        for cache in [whole, stored] {
            memset(cache.keyBuffer.contents(), 0, cache.keyBuffer.length)
            memset(cache.valueBuffer.contents(), 0, cache.valueBuffer.length)
        }
        let queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: shape))
        _ = try CommandStream(gpu: gpu).run { e in
            prepare.encode(e, qg: q, k: k, v: v, queryWeight: qWeight, keyWeight: kWeight, epsilon: Reference.epsilon,
                           biases: biases, queries: queries, cache: whole, rows: rows, position: position)
            prepare.encodeStore(e, k: k, v: v, keyWeight: kWeight, epsilon: Reference.epsilon, biases: biases,
                                cache: stored, rows: rows, position: position)
        }
        #expect(memcmp(whole.keyBuffer.contents(), stored.keyBuffer.contents(), whole.keyBuffer.length) == 0)
        #expect(memcmp(whole.valueBuffer.contents(), stored.valueBuffer.contents(), whole.valueBuffer.length) == 0)
        // And that something was stored at all.
        #expect(stored.keys(head: kv - 1, position: position + rows - 1).contains { $0 != 0 })
        #expect(stored.values(head: kv - 1, position: position + rows - 1).contains { $0 != 0 })
    }
}
