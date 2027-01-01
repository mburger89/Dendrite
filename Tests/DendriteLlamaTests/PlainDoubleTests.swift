import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteLlama
@testable import DendriteOps

private let environment = ProcessInfo.processInfo.environment
private let haveCaptures = plainModel != nil && environment["DENDRITE_CAPTURES"] != nil
private let haveLongCaptures = haveCaptures && environment["DENDRITE_CAPTURES_LONG"] != nil
private let layers: [Int] = plainModel.map { [0, 1, $0.configuration.layers - 1] } ?? []

/// Our two places that differ from llama.cpp by more than a short step's limits, each held on its own against the same
/// work done in `Double`: turning and storing queries and keys, and attention from half queries.
@Suite(.enabled(if: haveCaptures), .serialized) struct PlainDoubleTests {
    @Test(arguments: layers, ["c1", "c5", "r5", "c512"])
    func preparedFromCapturedMatchesDouble(layer: Int, name: String) throws {
        try prepared(layer: layer, capture: PlainCapture(name))
    }

    /// Positions 8,000 and on: llama.cpp's reading there where there is one (`capture --long`), else the 512-row
    /// case's queries and keys turned as if they stood there.
    @Test func preparedPast8192MatchesDouble() throws {
        if haveLongCaptures {
            try prepared(layer: 0, capture: PlainCapture("c8000", in: "DENDRITE_CAPTURES_LONG"))
        } else {
            try prepared(layer: 0, capture: PlainCapture("c512"), at: 8000)
        }
    }

    /// `QueryKeyPrepare` alone, from llama.cpp's own queries and keys before the turn, against the turn in `Double`.
    /// The multiplies have the biases in these already, so ours are zero. A shape with norms gets weights of one, and
    /// the `Double` side the same norm.
    private func prepared(layer index: Int, capture: PlainCapture, at moved: Int? = nil) throws {
        let configuration = try #require(plainModel).configuration
        let shape = configuration.shape
        let depth = moved ?? capture.index.depth
        let label = "\(index) \(capture.folder.lastPathComponent)" + (moved.map { " at \($0)" } ?? "")
        let width = shape.headWidth
        let alone = try preparedAlone(capture, layer: index, at: depth)
        let (ourQueries, ourKeys, unrounded) = (alone.queries, alone.keys, alone.unroundedKeys)
        let queryColumns = shape.queryHeads * width, keyColumns = shape.kvHeads * width
        let exactQueries = alone.unroundedQueries.map { Float($0) }
        let exactKeys = unrounded.map { Float(Float16($0)) }
        let queryError = worstCaptureRow(ourQueries, exactQueries, columns: queryColumns)
        let keyError = worstCaptureRow(ourKeys, exactKeys, columns: keyColumns)
        let rowLargest = largestPerRow(unrounded, columns: keyColumns)
        func misplaced(_ keys: [Float]) -> Int {
            keys.indices.count { !fitsRoundingOnce(keys[$0], unrounded[$0], rowLargest: rowLargest[$0 / keyColumns]) }
        }
        let flipped = zip(ourKeys, exactKeys).count { $0 != $1 }
        // That the check can fail: the largest key moved two halves on.
        var wrong = ourKeys
        let large = wrong.indices.max { abs(wrong[$0]) < abs(wrong[$1]) } ?? 0
        wrong[large] = Float(Float16(wrong[large]).nextUp.nextUp)
        let (out, outWhenWrong) = (misplaced(ourKeys), misplaced(wrong))
        print("prepare \(label): queries \(queryError), stored keys \(keyError), "
            + "\(flipped) of \(ourKeys.count) stored keys another half, \(out) further than rounding allows, "
            + "\(outWhenWrong) with the largest key, \(ourKeys[large]), moved to \(wrong[large])")
        if !shape.hasNorms, moved == nil {
            let theirKeys = try capture.floats("\(index).k").map { Float(Float16($0)) }
            print("prepare \(label): llama.cpp from Double: queries "
                + "\(worstCaptureRow(try capture.floats("\(index).q_attn"), exactQueries, columns: queryColumns)), "
                + "stored keys \(worstCaptureRow(theirKeys, exactKeys, columns: keyColumns))")
        }
        #expect(queryError < 1e-5, "layer \(index) queries")
        #expect(out == 0, "layer \(index) stored keys further than rounding allows")
        #expect(outWhenWrong == out + 1, "layer \(index): a key two halves off must be noticed")
    }

    /// Attention from llama.cpp's queries rounded to half and its keys and values as it stores them, ours and
    /// llama.cpp's against the same in `Double`.
    @Test(arguments: layers, ["c1", "c5", "r5"])
    func attentionFromHalvesMatchesDouble(layer index: Int, name: String) throws {
        let capture = try PlainCapture(name)
        let configuration = try #require(plainModel).configuration
        let shape = configuration.shape
        let rows = capture.index.rows
        func halves(_ values: [Float]) -> [Float] { values.map { Float(Float16($0)) } }
        let queries = halves(try capture.floats("\(index).q_attn"))
        let keys = halves(try capture.floats("\(index).state_k") + capture.floats("\(index).k"))
        let stored = halves(try capture.floats("\(index).state_v") + capture.floats("\(index).v"))
        let exact = attendedInDouble(queries: queries.map(Double.init), keys: keys.map(Double.init),
                                     values: stored.map(Double.init), rows: rows, shape: shape).map { Float($0) }
        let ours = try attendCaptured(capture, layer: index, queries: queries)
        let columns = shape.queryHeads * shape.headWidth
        let ourError = worstCaptureRow(ours, exact, columns: columns)
        let theirError = worstCaptureRow(try capture.floats("\(index).attn_pregate"), exact, columns: columns)
        print("attention \(index) \(name) against Double: ours \(ourError), llama.cpp \(theirError)")
        let plain = attendedInFloat(queries: queries, keys: keys, values: stored, rows: rows, shape: shape)
        let worst = stride(from: 0, to: rows * columns, by: columns).max {
            captureError(ours[$0..<$0 + columns], exact[$0..<$0 + columns])
                < captureError(ours[$1..<$1 + columns], exact[$1..<$1 + columns])
        } ?? 0
        let largest = largestScoreSum(queries: queries, keys: keys, row: worst / columns, rows: rows, shape: shape)
        print("attention \(index) \(name) limit of Float: plain Float from Double "
            + "\(worstCaptureRow(plain, exact, columns: columns)), worst row's largest sum of |q k| / sqrt(d) "
            + "\(largest), times 2^-24 \(largest * Float.ulpOfOne / 2)")
        expectAttention(ourError, layer: index, case: name, against: "Double", within: 5e-6)
    }
}
