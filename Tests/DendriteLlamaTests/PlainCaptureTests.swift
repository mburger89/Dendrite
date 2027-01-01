import DendriteGGUF
import DendriteMetal
import DendriteTestSupport
import Foundation
import Metal
import Testing
@testable import DendriteLlama
@testable import DendriteModel
@testable import DendriteOps

private let environment = ProcessInfo.processInfo.environment
private let haveCaptures = plainModel != nil && environment["DENDRITE_CAPTURES"] != nil
private let layers = plainModel.map { [0, 1, $0.configuration.layers - 1] } ?? []
private let cases = ["c512", "c1", "c5", "r5"]

/// The limits of the Qwen3.5 attention layer (`CaptureTests` there): at 1 and 5 rows the output within
/// `Limits.shortLayerThreeOutput`, what comes before attention within 1e-5 and the rest within 1e-4; at 512 rows within
/// 2e-3, and the stored keys and values within 1e-3.
private struct StepLimits {
    let output, beforeAttention, step, stored: Float

    init(rows: Int) {
        let many = rows > 16
        output = many ? 2e-3 : Limits.named.shortLayerThreeOutput
        beforeAttention = many ? 2e-3 : 1e-5
        step = many ? 2e-3 : 1e-4
        stored = many ? 1e-3 : 1e-4
    }
}

private func expectClose(_ ours: [Float], _ reference: [Float], _ what: String, within limit: Float,
                         sourceLocation: SourceLocation = #_sourceLocation) {
    let error = captureError(ours, reference)
    print("error \(what) \(error) limit \(limit)")
    #expect(error < limit, "\(what): \(error)", sourceLocation: sourceLocation)
}

/// Layers 0, 1 and the last of the plain files, and the output table, against llama.cpp's reading of one token at a
/// time. Each layer starts from llama.cpp's own input and stored keys and values, so that no difference is carried in.
@Suite(.enabled(if: haveCaptures), .serialized) struct PlainCaptureTests {
    private func prepared(_ index: Int, _ capture: PlainCapture) throws -> PlainLayerRig {
        let depth = capture.index.depth
        let rig = try PlainLayerRig(index: index, depth: depth, rows: capture.index.rows)
        if depth > 0 {
            let cache = rig.layer.cache
            storeCaptured(try capture.floats("\(index).state_k"), in: cache.keyBuffer, cache: cache)
            storeCaptured(try capture.floats("\(index).state_v"), in: cache.valueBuffer, cache: cache)
        }
        return rig
    }

    /// Every step of the layer, multiplying in float, in the order they are computed.
    @Test(arguments: layers, cases)
    func wholeLayerMatches(layer index: Int, name: String) throws {
        let capture = try PlainCapture(name)
        let rows = capture.index.rows
        let rig = try prepared(index, capture)
        let limits = StepLimits(rows: rows)
        func captured(_ step: String) throws -> [Float] { try capture.floats("\(index).\(step)") }
        func expect(_ ours: [Float], _ step: String, _ what: String, within limit: Float) throws {
            expectStep(captureError(ours, try captured(step)), layer: index, step: what, case: name, within: limit)
        }
        if index == 0 {
            let embedding = try Embedding(gpu: rig.gpu, file: #require(plainModel).file, width: rig.configuration.width,
                                          maxRows: rows)
            let words = try rig.gpu.buffer(bytes: rows * rig.configuration.width * 4)
            _ = try rig.stream.run { e in try embedding.encode(e, tokens: capture.index.tokens, output: words) }
            try expect(values(words, rows * rig.configuration.width), "input", "embedding", within: 1e-6)
        }
        let output = try rig.run(try captured("input"), rows: rows, path: .row)
        for step in PlainWorkspace.Step.allCases {
            let ours = values(rig.workspace.buffer(step), rows * rig.workspace.columns(step))
            let named = step.rawValue
            switch step {
            case .q:
                // What the query matrix gives; llama.cpp's is saved after the bias or the head's norm.
                try expect(try finished(ours, layer: index), "q_norm", named, within: limits.beforeAttention)
            case .queries:
                try expect(rig.queries(rows: rows), "q_attn", named, within: limits.step)
            case .attended:
                try expect(ours, "attn_pregate", named, within: limits.step)
            case .attnNorm:
                try expect(ours, named, named, within: limits.beforeAttention)
            default:
                try expect(ours, named, named, within: limits.step)
            }
        }
        try expect(output, "output", "output", within: limits.output)
        for (keys, part) in [(true, "k"), (false, "v")] {
            let theirs = try captured(part).map { Float(Float16($0)) }
            expectClose(rig.stored(keys: keys, rows: rows), theirs, "layer \(index) \(name) stored \(part)",
                        within: limits.stored)
        }
    }

    /// What comes before attention, from llama.cpp's input, and what comes after it, from llama.cpp's own attention
    /// result: llama.cpp's rounded queries are in neither, so both are held to 1e-5 at 1 and 5 rows. The steps after
    /// attention are chained, each from ours before it (`afterAttention`). That chain is written out here, so it is
    /// also run from the layer's own attention result and must give what the layer's buffers hold: it is then the
    /// layer's own wiring that is held to llama.cpp.
    @Test(arguments: layers, cases)
    func restOfLayerMatches(layer index: Int, name: String) throws {
        let capture = try PlainCapture(name)
        let rows = capture.index.rows
        let rig = try prepared(index, capture)
        let configuration = rig.configuration, width = configuration.width
        let many = rows > 16
        func expect(_ ours: [Float], _ step: String, _ what: String, within limit: Float? = nil) throws {
            let error = captureError(ours, try capture.floats("\(index).\(step)"))
            let bound = limit ?? (many ? 2e-3 : 1e-5)
            print("error rest \(index) \(name) \(what) \(error) limit \(bound)")
            #expect(error < bound, "layer \(index) \(name) \(what): \(error)")
        }
        let input = try capture.floats("\(index).input")
        let layerOutput = try rig.run(input, rows: rows, path: .row)
        try expect(values(rig.workspace.buffer(.attnNorm), rows * width), "attn_norm", "attn_norm")
        try expect(rig.queries(rows: rows), "q_attn", "queries")
        for (keys, part) in [(true, "k"), (false, "v")] {
            let theirs = try capture.floats("\(index).\(part)")
            let ours = rig.stored(keys: keys, rows: rows)
            // `Double` can decide only where the shape has no norms: with them, llama.cpp's input to the turn has been
            // through the model's weights, and `preparedAlone` would norm it a second time.
            let decides = keys && !configuration.shape.hasNorms
            let double = try decides ? preparedAlone(capture, layer: index, at: capture.index.depth) : nil
            expectStored(ours, theirs, columns: configuration.shape.kvHeads * configuration.shape.headWidth,
                         "rest \(index) \(name) \(part)", double: double)
            let error = captureError(ours, theirs.map { Float(Float16($0)) })
            let bound: Float = many ? 1e-3 : 1e-4
            print("error rest \(index) \(name) stored \(part) \(error) limit \(bound)")
            #expect(error < bound, "layer \(index) \(name) stored \(part): \(error)")
        }

        let from = try input.withUnsafeBytes { try rig.gpu.buffer(copying: $0) }
        let attended = try capture.floats("\(index).attn_pregate")
            .withUnsafeBytes { try rig.gpu.buffer(copying: $0) }
        for (step, ours) in try afterAttention(rig, layer: index, rows: rows, input: from, attended: attended) {
            try expect(ours, step?.rawValue ?? "output", step?.rawValue ?? "output")
        }
        let own = rig.workspace.buffer(.attended)
        for (step, ours) in try afterAttention(rig, layer: index, rows: rows, input: from, attended: own) {
            let theirs = step.map { values(rig.workspace.buffer($0), rows * rig.workspace.columns($0)) } ?? layerOutput
            let differing = zip(ours, theirs).count { $0.bitPattern != $1.bitPattern }
            let what = "layer \(index) \(name) \(step?.rawValue ?? "output")"
            print("copy against the layer's run \(what): \(differing) of \(theirs.count) values differ")
            #expect(ours.count == theirs.count && differing == 0, "\(what): the copied chain is not the layer's")
        }
    }

    /// The layer's steps after attention, written out again: from `attended`, each result in a buffer of its own, so
    /// that the layer's buffers stay as they are. The last, without a step, is the output.
    private func afterAttention(_ rig: PlainLayerRig, layer index: Int, rows: Int, input from: any MTLBuffer,
                                attended: any MTLBuffer) throws -> [(PlainWorkspace.Step?, [Float])] {
        let configuration = rig.configuration, width = configuration.width
        let gpu = rig.gpu, base = rig.workspace.base, stream = rig.stream
        let matrices = rig.layer.matrices, down = rig.layer.largeInputMatrices[0]
        let file = try #require(plainModel).file
        let normInfo = try file.tensor("blk.\(index).ffn_norm.weight")
        let weight = try file.withBytes(of: normInfo) { try gpu.buffer(copying: $0) }
        let ff = configuration.feedForwardWidth
        func empty(_ columns: Int) throws -> any MTLBuffer { try gpu.buffer(bytes: rows * columns * 4) }
        let attnOut = try empty(width), residual = try empty(width), postNorm = try empty(width)
        let gate = try empty(ff), up = try empty(ff), swiglu = try empty(ff), ffnOut = try empty(width)
        let output = try empty(width)
        _ = try stream.run { e in
            func multiply(_ weights: WeightMatrix, _ x: any MTLBuffer, _ y: any MTLBuffer, large: Bool = false) throws {
                try base.matmul.encode(e, weights, input: x, inputOffset: 0, output: y, outputOffset: 0, rows: rows,
                                       path: .row, largeInputs: large)
                e.orderAfterEarlierDispatches()
            }
            try multiply(matrices[3], attended, attnOut)
            base.rmsNorm.encode(e, input: attnOut, adding: from, sum: residual, weight: weight, output: postNorm,
                                rows: rows, width: width, epsilon: configuration.epsilon)
            e.orderAfterEarlierDispatches()
            try multiply(matrices[4], postNorm, gate)
            try multiply(matrices[5], postNorm, up)
            base.feedForward.encodeActivation(e, gate: gate, up: up, output: swiglu, count: rows * ff)
            e.orderAfterEarlierDispatches()
            try multiply(down, swiglu, ffnOut, large: true)
            base.feedForward.encodeAdd(e, ffnOut, residual, into: output, count: rows * width)
        }
        let results: [(PlainWorkspace.Step?, any MTLBuffer, Int)] = [
            (.attnOut, attnOut, width), (.attnResidual, residual, width), (.postNorm, postNorm, width),
            (.ffnGate, gate, ff), (.ffnUp, up, ff), (.ffnSwiglu, swiglu, ff), (.ffnOut, ffnOut, width),
            (nil, output, width),
        ]
        return results.map { ($0.0, values($0.1, rows * $0.2)) }
    }

    /// The query matrix's output with the layer's bias added, or each head normed, as the preparing kernel does both
    /// on the way to rotating.
    private func finished(_ raw: [Float], layer index: Int) throws -> [Float] {
        let model = try #require(plainModel)
        let shape = model.configuration.shape
        func vector(_ name: String) throws -> [Float] {
            let info = try model.file.tensor("blk.\(index).\(name)")
            return model.file.withBytes(of: info) { Array($0.bindMemory(to: Float.self)) }
        }
        var result = raw
        if model.configuration.hasBiases {
            let bias = try vector("attn_q.bias")
            for i in result.indices { result[i] += bias[i % bias.count] }
        }
        if shape.hasNorms {
            let weight = try vector("attn_q_norm.weight")
            for start in stride(from: 0, to: result.count, by: shape.headWidth) {
                let head = start..<start + shape.headWidth
                let squares = result[head].reduce(0) { $0 + $1 * $1 }
                let scale = 1 / (squares / Float(shape.headWidth) + model.configuration.epsilon).squareRoot()
                for i in head { result[i] *= scale * weight[i - start] }
            }
        }
        return result
    }

    /// Every other multiply path against the same layer multiplying in float, row by row, within what `Limits` allows
    /// or llama.cpp's own distance from float arithmetic at that step, whichever is larger.
    @Test(arguments: layers, cases)
    func otherPathsMatchFloatArithmetic(layer index: Int, name: String) throws {
        let capture = try PlainCapture(name)
        let rows = capture.index.rows
        let rig = try prepared(index, capture)
        let input = try capture.floats("\(index).input")
        let steps: [(PlainWorkspace.Step, String)] = [
            (.attnNorm, "attn_norm"), (.attended, "attn_pregate"), (.attnOut, "attn_out"),
            (.attnResidual, "attn_residual"), (.postNorm, "post_norm"), (.ffnGate, "ffn_gate"), (.ffnUp, "ffn_up"),
            (.ffnSwiglu, "ffn_swiglu"), (.ffnOut, "ffn_out"),
        ]
        func run(_ path: MatMulPath) throws -> [[Float]] {
            let output = try rig.run(input, rows: rows, path: path)
            return steps.map { values(rig.workspace.buffer($0.0), rows * rig.workspace.columns($0.0)) } + [output]
        }
        let exact = try run(.row)
        let limit = Limits.named.otherPaths(name)
        for path in MatMulPath.allCases where path != .row && (rig.gpu.hasAccelerators || !path.needsAccelerators) {
            let ours = try run(path)
            for (i, (step, captured)) in steps.enumerated() {
                let columns = rig.workspace.columns(step)
                let llama = worstCaptureRow(try capture.floats("\(index).\(captured)"), exact[i], columns: columns)
                let error = worstCaptureRow(ours[i], exact[i], columns: columns)
                print("worst row \(path) \(index) \(name) \(captured): \(error), llama.cpp \(llama)")
                expectPath(error, layer: index, step: captured, case: name, path: path, within: max(limit, llama))
            }
            let error = worstCaptureRow(ours[steps.count], exact[steps.count], columns: rig.configuration.width)
            print("worst row \(path) \(index) \(name) output: \(error)")
            expectPath(error, layer: index, step: "output", case: name, path: path, within: limit)
        }
    }

    /// Attention alone, from llama.cpp's queries, keys and values. llama.cpp rounds the queries to half before it
    /// attends and we keep float; rounded the same way, we agree with it, so that the rounding is all that differs.
    @Test(arguments: layers, cases)
    func attentionMatches(layer index: Int, name: String) throws {
        let capture = try PlainCapture(name)
        let rows = capture.index.rows
        let shape = try #require(plainModel).configuration.shape
        let q = try capture.floats("\(index).q_attn")
        let width = shape.queryHeads * shape.headWidth
        let theirs = try capture.floats("\(index).attn_pregate")
        let ours = try attendCaptured(capture, layer: index, queries: q)
        expectClose(ours, theirs, "op \(index) \(name) attended", within: 1e-3)
        if try Attention(gpu: GPU(), shape: shape, maxRows: rows).usesAccelerators(rows: rows) {
            let floats = try attendCaptured(capture, layer: index, queries: q, accelerated: false)
            let apart = worstCaptureRow(ours, floats, columns: width)
            print("worst row \(index) \(name) attention against the float path: \(apart)")
            #expect(apart < 1e-3, "op \(index) \(name) attention against the float path: \(apart)")
        }
        let halves = q.map { Float(Float16($0)) }
        let rounded = try attendCaptured(capture, layer: index, queries: halves)
        expectAttention(captureError(rounded, theirs), layer: index, case: name, against: "llama.cpp",
                        within: rows > 16 ? 1e-4 : 5e-6)
    }

    /// The norm and the output table on llama.cpp's last layer.
    @Test(arguments: cases)
    func outputMatches(name: String) throws {
        let capture = try PlainCapture(name)
        let rows = capture.index.rows
        let model = try #require(plainModel)
        let configuration = model.configuration
        let width = configuration.width, vocabulary = configuration.vocabulary
        let gpu = try GPU()
        let shared = try SharedWorkspace(gpu: gpu, width: width, feedForwardWidth: configuration.feedForwardWidth,
                                         maxRows: rows)
        let table = try OutputTable(gpu: gpu, file: model.file, workspace: shared,
                                    shape: OutputShape(tensor: configuration.outputTensor, width: width,
                                                       vocabulary: vocabulary, epsilon: configuration.epsilon),
                                    rows: 1)
        let stream = try CommandStream(gpu: gpu)
        let input = try capture.floats("output.input").withUnsafeBytes { try gpu.buffer(copying: $0) }
        let normed = try gpu.buffer(bytes: rows * width * 4), scores = try gpu.buffer(bytes: vocabulary * 4)
        _ = try stream.run { e in table.encodeNorm(e, input: input, inputOffset: 0, output: normed, rows: rows) }
        expectClose(values(normed, rows * width), try capture.floats("output.norm"), "output \(name) norm",
                    within: 1e-3)
        let logits = try capture.floats("output.logits"), top = try capture.floats("output.top")
        var worst: Float = 0
        for (place, row) in capture.index.logitRows.enumerated() {
            _ = try stream.run { e in
                try table.score(e, normed: normed, offset: row * width * 4, count: 1, into: scores)
            }
            let ours = values(scores, vocabulary)
            let error = captureError(ours, logits[place * vocabulary..<(place + 1) * vocabulary])
            worst = max(worst, error)
            #expect(error < 1e-3, "\(name) scores of row \(row): \(error)")
            let best = ours.indices.sorted { ours[$0] > ours[$1] }.prefix(2)
            #expect(Array(best) == [Int(top[row * 4]), Int(top[row * 4 + 2])], "\(name) row \(row)")
            #expect(table.topTokens(count: 1) == [Int32(top[row * 4])], "\(name) row \(row): the GPU's pick")
        }
        print("error output \(name) scores \(worst) limit 0.001")
    }
}
