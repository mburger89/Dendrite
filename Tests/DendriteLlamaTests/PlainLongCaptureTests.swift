import DendriteGGUF
import DendriteMetal
import DendriteModel
import Foundation
import Metal
import Testing
@testable import DendriteLlama
@testable import DendriteOps

private let environment = ProcessInfo.processInfo.environment
private let haveLongCaptures = plainModel?.configuration.queryScale != nil
    && environment["DENDRITE_CAPTURES"] != nil && environment["DENDRITE_CAPTURES_LONG"] != nil

/// Layer 0's queries and keys at positions past 8,192, against llama.cpp's, and both against angles in `Double`.
/// `DENDRITE_CAPTURES_LONG` holds the case `c8000` of `capture --long`, `DENDRITE_CAPTURES` the short cases.
@Suite(.enabled(if: haveLongCaptures), .serialized) struct PlainLongCaptureTests {
    /// Our and llama.cpp's largest row error of one capture, for each tensor.
    private func compare(_ capture: PlainCapture) throws -> [String: Float] {
        let configuration = try #require(plainModel).configuration
        let shape = configuration.shape
        let rows = capture.index.rows, depth = capture.index.depth
        let rig = try PlainLayerRig(index: 0, depth: depth, rows: rows)
        let embedding = try Embedding(gpu: rig.gpu, file: #require(plainModel).file, width: configuration.width,
                                      maxRows: rows)
        let words = try rig.gpu.buffer(bytes: rows * configuration.width * 4)
        _ = try rig.stream.run { e in try embedding.encode(e, tokens: capture.index.tokens, output: words) }
        _ = try rig.run(values(words, rows * configuration.width), rows: rows, path: .row)

        let queryColumns = shape.queryHeads * shape.headWidth, keyColumns = shape.kvHeads * shape.headWidth
        let positions = depth..<depth + rows
        let ours = (q: rig.queries(rows: rows), k: rig.stored(keys: true, rows: rows))
        let ourRaw = (q: values(rig.workspace.q, rows * queryColumns), k: values(rig.workspace.kRaw, rows * keyColumns))
        let theirQ = try capture.floats("0.q_attn"), theirK = try capture.floats("0.k")
        func halves(_ values: [Float]) -> [Float] { values.map { Float(Float16($0)) } }
        func exact(_ values: [Float], keys: Bool) -> [Float] {
            turnedInDouble(values.map(Double.init), heads: keys ? shape.kvHeads : shape.queryHeads,
                           positions: positions, scaled: !keys, configuration: configuration).map { Float($0) }
        }
        return [
            "q": worstCaptureRow(ours.q, theirQ, columns: queryColumns),
            "k stored": worstCaptureRow(ours.k, halves(theirK), columns: keyColumns),
            "q, ours from Double": worstCaptureRow(ours.q, exact(ourRaw.q, keys: false), columns: queryColumns),
            // Both engines' queries and keys are held against ours from before the turn, turned in `Double`.
            "q, llama.cpp from Double": worstCaptureRow(theirQ, exact(ourRaw.q, keys: false), columns: queryColumns),
            "k, ours from Double": worstCaptureRow(ours.k, halves(exact(ourRaw.k, keys: true)), columns: keyColumns),
            // Both rounded to half, as ours are stored.
            "k, llama.cpp from Double": worstCaptureRow(halves(theirK), halves(exact(ourRaw.k, keys: true)),
                                                        columns: keyColumns),
        ]
    }

    /// The limits are those of a short step's layer: 1e-4 for the queries and the stored keys. Where the later positions
    /// are further apart than the first, our turns must be nearer to the angles in `Double` than llama.cpp's.
    ///
    /// The stored keys from 8,000 on are a known difference: llama.cpp's Metal code takes a `Float` `pow` for each
    /// angle, ours are made in `Double` (`PlainDoubleTests` holds them to the angles). Measured: ours from llama.cpp's
    /// 2.05e-4, llama.cpp's from `Double` 2.05e-4, ours from `Double` 6.4e-5, all as halves.
    @Test func queriesAndKeysPast8192() throws {
        let first = try compare(PlainCapture("c512"))
        let later = try compare(PlainCapture("c8000", in: "DENDRITE_CAPTURES_LONG"))
        for name in first.keys.sorted() {
            print("positions, worst row \(name): first 512 \(first[name] ?? .nan), from 8000 \(later[name] ?? .nan)")
        }
        #expect(later["q", default: .infinity] < 1e-4)
        let keys = later["k stored", default: .infinity]
        if keys < 1e-4 { print("stale known issue positions from 8000, stored k: \(keys) is under the limit 1e-4") }
        withKnownIssue("llama.cpp's angles: its stored keys are 2.05e-4 from Double, ours 6.4e-5, 2.05e-4 apart") {
            #expect(keys < 1e-4)
        } when: {
            keys >= 1e-4 && keys < 2.05e-4 * 1.15
        }
        for part in ["q", "k"] {
            let apart = part == "q" ? "q" : "k stored"
            guard later[apart, default: .infinity] > first[apart, default: 0] else { continue }
            let ours = later["\(part), ours from Double", default: .infinity]
            let theirs = later["\(part), llama.cpp from Double", default: 0]
            #expect(ours <= theirs, "\(part): ours \(ours) from the angles in Double, llama.cpp's \(theirs)")
        }
    }
}
