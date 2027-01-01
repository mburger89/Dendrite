import Foundation
import Metal
import Testing
import DendriteGGUF
import DendriteMetal
import DendriteTestSupport
@testable import DendriteOps
@testable import DendriteQwen

private let environment = ProcessInfo.processInfo.environment
private var haveCaptures: Bool { environment["DENDRITE_MODEL"] != nil && environment["DENDRITE_CAPTURES"] != nil }

/// One case of `dendrite-check capture` (Tools/Check/CAPTURES.md).
private struct Capture {
    struct Index: Decodable {
        struct Tensor: Decodable { let shape: [Int] }
        let rows: Int
        let depth: Int
        let tokens: [Int32]
        let logitRows: [Int]
        let tensors: [String: Tensor]
    }

    let folder: URL
    let index: Index

    init(_ name: String) throws {
        folder = URL(filePath: environment["DENDRITE_CAPTURES"] ?? "").appending(path: name)
        try requireFittingCaptures(folder)
        index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: folder.appending(path: "index.json")))
    }

    func floats(_ name: String) throws -> [Float] {
        let data = try Data(contentsOf: folder.appending(path: "\(name).f32"))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}

private func relativeError(_ ours: [Float], _ reference: [Float]) -> Float {
    guard ours.count == reference.count else { return .infinity }
    var difference: Float = 0, norm: Float = 0
    for i in ours.indices {
        difference += (ours[i] - reference[i]) * (ours[i] - reference[i])
        norm += reference[i] * reference[i]
    }
    return (difference / max(norm, .leastNormalMagnitude)).squareRoot()
}

/// The largest `‖ours − reference‖ / ‖reference‖` of any row of `columns` values. A norm over the whole tensor lets one
/// bad row hide among the good ones.
func worstRow(_ ours: [Float], _ reference: [Float], columns: Int) -> Float {
    guard ours.count == reference.count else { return .infinity }
    var worst: Float = 0
    for start in stride(from: 0, to: ours.count, by: columns) {
        let row = start..<start + columns
        let error = relativeError(Array(ours[row]), Array(reference[row]))
        worst = error.isNaN ? .infinity : max(worst, error)
    }
    return worst
}

/// Prints what was measured, so that a passing run shows how close it came.
private func expectClose(_ ours: [Float], _ reference: [Float], _ what: String, within limit: Float = 1e-3,
                         sourceLocation: SourceLocation = #_sourceLocation) {
    let error = relativeError(ours, reference)
    print("error \(what) \(error)")
    #expect(error < limit, "\(what): \(error)", sourceLocation: sourceLocation)
}

private func read(_ buffer: any MTLBuffer, _ count: Int, offset: Int = 0) -> [Float] {
    let start = (buffer.contents() + offset * 4).bindMemory(to: Float.self, capacity: count)
    return Array(UnsafeBufferPointer(start: start, count: count))
}

/// The multiply paths to hold against `row`, which computes in float.
private let otherPaths: [MatMulPath] = {
    let accelerators = (try? GPU().hasAccelerators) ?? false
    return MatMulPath.allCases.filter { $0 != .row && (accelerators || !$0.needsAccelerators) }
}()

/// Puts keys or values as captured, [token][4][256], into the cache from the first token on, rounded to half as
/// llama.cpp stores them.
private func store(_ values: [Float], in buffer: any MTLBuffer, capacity: Int) {
    let halves = buffer.contents().bindMemory(to: Float16.self, capacity: buffer.length / 2)
    for i in values.indices {
        let token = i / 1024, head = i / 256 % 4
        halves[(head * capacity + token) * 256 + i % 256] = Float16(values[i])
    }
}

private let names27BIQ4 = ModelFile.named == .iq4Of27B

/// What the tests below run is read from the file, so a guessing layer that went unseen would drop its tests in
/// silence. For the file the plan is measured on, it is written down.
@Test(.enabled(if: names27BIQ4, "written down from the 27B IQ4_XS file"))
func the27BIQ4FileHasSixtyFourLayersAndAGuessingLayer() {
    #expect(named?.configuration.layers == 64)
    #expect(named?.guessingLayer == 64)
}

/// The sizes of the model file the run names; nil without one. The captures have to be of the same file.
private let named: (configuration: QwenConfiguration, guessingLayer: Int?)? = {
    guard let path = environment["DENDRITE_MODEL"], let file = try? GGUFFile(url: URL(filePath: path)),
          let configuration = try? QwenConfiguration(file: file) else { return nil }
    // The guessing layer lies behind the model's own, so its index is their count.
    let index = configuration.layers
    let guesses = file.tensors["blk.\(index).nextn.eh_proj.weight"] != nil
    return (configuration, guesses ? index : nil)
}()
/// The attention layers the captures hold: layer 3, and the guessing layer of a file that has one.
private let layers = [3] + (named?.guessingLayer.map { [$0] } ?? [])
/// In the order the whole layer can run them: c1 and c5 both follow c512, r5 follows c5.
private let cases = ["c512", "c1", "c5", "r5"]

/// Layer 3 and the guessing layer against llama.cpp. First every operation of our own, fed the captured value before it; then the
/// whole layer. The matrix multiplies have their own tests.
@Suite(.enabled(if: haveCaptures), .serialized) struct CaptureTests {
    private func file() throws -> GGUFFile {
        try GGUFFile(url: URL(filePath: environment["DENDRITE_MODEL"] ?? ""))
    }

    @Test(arguments: layers, cases)
    func eachOperationMatches(layer: Int, name: String) throws {
        let gpu = try GPU()
        let file = try file()
        let capture = try Capture(name)
        let rows = capture.index.rows, depth = capture.index.depth
        func captured(_ step: String) throws -> [Float] { try capture.floats("\(layer).\(step)") }
        func buffer(_ step: String) throws -> any MTLBuffer {
            try captured(step).withUnsafeBytes { try gpu.buffer(copying: $0) }
        }
        func weight(_ tensor: String) throws -> any MTLBuffer {
            let info = try file.tensor("blk.\(layer).\(tensor).weight")
            return try file.withBytes(of: info) { try gpu.buffer(copying: $0) }
        }
        let configuration = try QwenConfiguration(file: file)
        let heads = configuration.heads
        let shape = heads.attention
        let count = heads.query, gatedWidth = count * 256
        let norm = try RMSNorm(gpu: gpu), feed = try FeedForward(gpu: gpu)
        let positions = try PositionTable(gpu: gpu, shape: shape, base: configuration.rotaryBase,
                                          arithmetic: .llamaSteps, maxTokens: depth + rows)
        let prepare = try QueryKeyPrepare(gpu: gpu, shape: shape, positions: positions)
        let attention = try Attention(gpu: gpu, shape: shape, maxRows: rows)
        let cache = try KVCache(gpu: gpu, shape: shape, maxTokens: depth + rows)
        let stream = try CommandStream(gpu: gpu)
        let width = configuration.width, ff = configuration.feedForwardWidth, epsilon = configuration.epsilon
        func output(_ count: Int) throws -> any MTLBuffer { try gpu.buffer(bytes: count * 4) }

        // The two norms, the activation and the last residual.
        let normed = try output(rows * width), sum = try output(rows * width), post = try output(rows * width)
        let swiglu = try output(rows * ff), last = try output(rows * width)
        let input = try buffer("input"), attnOut = try buffer("attn_out"), residual = try buffer("attn_residual")
        let gate = try buffer("ffn_gate"), up = try buffer("ffn_up"), ffnOut = try buffer("ffn_out")
        let normWeight = try weight("attn_norm"), postWeight = try weight("post_attention_norm")
        _ = try stream.run { e in
            norm.encode(e, input: input, weight: normWeight, output: normed, rows: rows, width: width, epsilon: epsilon)
            norm.encode(e, input: attnOut, adding: input, sum: sum, weight: postWeight, output: post,
                        rows: rows, width: width, epsilon: epsilon)
            feed.encodeActivation(e, gate: gate, up: up, output: swiglu, count: rows * ff)
            feed.encodeAdd(e, ffnOut, residual, into: last, count: rows * width)
        }
        expectClose(read(normed, rows * width), try captured("attn_norm"), "op \(layer) \(name) attn_norm")
        expectClose(read(sum, rows * width), try captured("attn_residual"), "op \(layer) \(name) attn_residual")
        expectClose(read(post, rows * width), try captured("post_norm"), "op \(layer) \(name) post_norm")
        expectClose(read(swiglu, rows * ff), try captured("ffn_swiglu"), "op \(layer) \(name) ffn_swiglu")
        expectClose(read(last, rows * width), try captured("output"), "op \(layer) \(name) output")

        // Query norm and rotary. The key's input before its norm is not captured; the whole layer covers it.
        let qg = try buffer("qg"), queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: shape))
        let zeros = try output(rows * 1024)
        let qWeight = try weight("attn_q_norm"), kWeight = try weight("attn_k_norm")
        _ = try stream.run { e in
            prepare.encode(e, qg: qg, k: zeros, v: zeros, queryWeight: qWeight, keyWeight: kWeight, epsilon: 1e-6,
                           queries: queries, cache: cache, rows: rows, position: depth)
        }
        let q = try captured("q")
        var ours: [Float] = []
        for row in 0..<rows {
            for head in 0..<count {
                ours += read(queries, 256, offset: prepare.queryOffset(head: head, row: row, rows: rows))
            }
        }
        expectClose(ours, q, "op \(layer) \(name) q")

        // Attention and gate, from the captured queries and the captured cache.
        let stored = queries.contents().bindMemory(to: Float.self, capacity: rows * gatedWidth)
        for row in 0..<rows {
            for head in 0..<count {
                let offset = prepare.queryOffset(head: head, row: row, rows: rows)
                for d in 0..<256 { stored[offset + d] = q[(row * count + head) * 256 + d] }
            }
        }
        // The saved state before the step, with this step's own keys and values after it.
        for (keys, state, step) in [(cache.keyBuffer, "state_k", "k"), (cache.valueBuffer, "state_v", "v")] {
            store(try (depth > 0 ? captured(state) : []) + captured(step), in: keys, capacity: cache.capacity)
        }
        let gated = try output(rows * gatedWidth)
        func attend() throws {
            _ = try stream.run { e in
                attention.encode(e, queries: queries, qg: qg, cache: cache, output: gated, rows: rows, position: depth)
            }
        }
        try attend()
        expectClose(read(gated, rows * gatedWidth), try captured("gated"), "op \(layer) \(name) gated")
        // Where the accelerators do the attention, the float path on the same real values is the judge of it. The
        // cases of 1 and 5 rows are on the float path already.
        #expect(attention.usesAccelerators(rows: rows) == (gpu.hasAccelerators && rows >= 6))
        if attention.usesAccelerators(rows: rows) {
            let floats = try Attention(gpu: gpu, shape: shape, maxRows: rows,
                                       tuning: AttentionTuning(acceleratorFromRows: .max))
            #expect(!floats.usesAccelerators(rows: rows))
            let inFloat = try output(rows * gatedWidth)
            _ = try stream.run { e in
                floats.encode(e, queries: queries, qg: qg, cache: cache, output: inFloat, rows: rows, position: depth)
            }
            let apart = worstRow(read(gated, rows * gatedWidth), read(inFloat, rows * gatedWidth), columns: gatedWidth)
            print("worst row \(layer) \(name) attention against the float path: \(apart)")
            #expect(apart < 1e-3, "op \(layer) \(name) attention against the float path: \(apart)")
        }
        // llama.cpp rounds the query to half before attention; we keep float. Rounded the same way, we agree with it,
        // so that rounding is the whole difference above: small in layer 3, larger in 64, whose softmax is more peaked.
        for i in 0..<queries.length / 4 { stored[i] = Float(Float16(stored[i])) }
        try attend()
        // Measured: at most 2.2e-6 at 1 and 5 rows; at 512, where llama.cpp multiplies more coarsely, 6.5e-5.
        expectClose(read(gated, rows * gatedWidth), try captured("gated"), "op \(layer) \(name) gated, half query",
                    within: rows > 16 ? 1e-4 : 5e-6)
    }

    /// A layer that has `depth` tokens stored as llama.cpp stored them, and what it takes to run one case.
    private func prepared(_ gpu: GPU, _ index: Int, _ capture: Capture) throws
        -> (layer: AttentionLayer, run: (MatMulPath?) throws -> [Float]) {
        let rows = capture.index.rows, depth = capture.index.depth
        let file = try file()
        let layer = try AttentionLayer(gpu: gpu, file: file, index: index,
                                       heads: QwenConfiguration(file: file).heads, maxTokens: depth + rows,
                                       maxRows: rows)
        if depth > 0 {
            store(try capture.floats("\(index).state_k"), in: layer.cache.keyBuffer, capacity: layer.cache.capacity)
            store(try capture.floats("\(index).state_v"), in: layer.cache.valueBuffer, capacity: layer.cache.capacity)
            layer.assumeStored(depth)
        }
        let stream = try CommandStream(gpu: gpu)
        let input = try capture.floats("\(index).input").withUnsafeBytes { try gpu.buffer(copying: $0) }
        let output = try gpu.buffer(bytes: rows * layer.width * 4)
        return (layer, { path in
            layer.matmulPath = path
            layer.rewind(to: depth)
            _ = try stream.run { e in try layer.encode(e, input: input, output: output, rows: rows, position: depth) }
            return read(output, rows * layer.width)
        })
    }

    private static let steps = AttentionLayer.Step.allCases.filter { $0 != .q }

    /// The whole layer against llama.cpp, from its own saved state, so that no difference is carried in from an
    /// earlier step of ours.
    ///
    /// At 1 and 5 rows we agree with it on the norms and matrix multiplies to 2e-6. What remains comes from the query,
    /// which llama.cpp rounds to half before attention (`eachOperationMatches` shows that this is all of it): up to
    /// 4e-5 on layer 3's gated attention and 3.7e-6 on its output; on layer 64, whose softmax is more peaked, up to
    /// 4.6e-4 and 2.4e-4. The stored keys and values differ by up to 4e-5 where that small difference before rounding
    /// to half lands on the other side of a step. At 512 rows llama.cpp multiplies about 4e-4 from float arithmetic on
    /// every matrix, and several in a row reach 1.5e-3.
    @Test(arguments: layers, cases)
    func wholeLayerMatches(layer index: Int, name: String) throws {
        let gpu = try GPU()
        let capture = try Capture(name)
        let rows = capture.index.rows, depth = capture.index.depth
        let (layer, run) = try prepared(gpu, index, capture)
        let first = try run(.row)

        let many = rows > 16
        let limits: (output: Float, step: Float, stored: Float) =
            many ? (2e-3, 2e-3, 1e-3)
                : index == 3 ? (Limits.named.shortLayerThreeOutput, 1e-4, 1e-4) : (5e-4, 7e-4, 1e-4)
        expectClose(first, try capture.floats("\(index).output"), "layer \(index) \(name) output",
                    within: limits.output)
        for step in Self.steps {
            let (buffer, columns) = layer.step(step)
            // Before attention there is no rounded query yet.
            let beforeAttention = step == .attnNorm || step == .qg
            expectClose(read(buffer, rows * columns), try capture.floats("\(index).\(step.rawValue)"),
                        "layer \(index) \(name) \(step.rawValue)",
                        within: !many && beforeAttention ? 1e-5 : limits.step)
        }
        // The stored keys and values: ours and llama.cpp's, both as halves.
        for (isKey, key) in [(true, "k"), (false, "v")] {
            var ours: [Float] = []
            for row in 0..<rows {
                for head in 0..<layer.cache.shape.kvHeads {
                    ours += isKey ? layer.cache.keys(head: head, position: depth + row)
                        : layer.cache.values(head: head, position: depth + row)
                }
            }
            let theirs = try capture.floats("\(index).\(key)").map { Float(Float16($0)) }
            expectClose(ours, theirs, "layer \(index) \(name) stored \(key)", within: limits.stored)
        }
        if name == "c5" { #expect(try run(.row) == first, "the same five rows again") }
    }

    /// The guessing layer against llama.cpp, from the captured tokens, states and saved keys and values: the front
    /// end, what `follow` stores, the layer on our own input, and the head; then the first row once more as a guess.
    @Test(.enabled(if: named?.guessingLayer != nil, "this file has no guessing layer"), arguments: cases)
    func guessingLayerMatches(name: String) throws {
        let gpu = try GPU()
        let file = try file()
        let capture = try Capture(name)
        let rows = capture.index.rows, depth = capture.index.depth
        let configuration = try QwenConfiguration(file: file)
        let index = configuration.layers
        let width = configuration.width, vocabulary = configuration.vocabulary
        let tokens = capture.index.tokens
        let shared = try LayerWorkspace(gpu: gpu, heads: configuration.heads, width: width,
                                        feedForwardWidth: configuration.feedForwardWidth, maxRows: rows)
        let attention = try AttentionWorkspace(shared: shared, maxTokens: depth + rows,
                                               rotaryBase: configuration.rotaryBase)
        let guessing = try GuessingLayer(gpu: gpu, file: file, workspace: attention, configuration: configuration)
        let layer = guessing.layer
        let embedding = try Embedding(gpu: gpu, file: file, width: width, maxRows: rows)
        let table = try OutputTable(gpu: gpu, file: file, workspace: shared.base, shape: configuration.outputShape, rows: 1)
        let stream = try CommandStream(gpu: gpu)
        if depth > 0 {
            store(try capture.floats("\(index).state_k"), in: layer.cache.keyBuffer, capacity: layer.cache.capacity)
            store(try capture.floats("\(index).state_v"), in: layer.cache.valueBuffer, capacity: layer.cache.capacity)
            layer.assumeStored(depth)
        }
        let many = rows > 16
        func expectRows(_ ours: [Float], _ step: String, columns: Int, within limit: Float = 1e-3) throws {
            let error = worstRow(ours, try capture.floats("\(index).\(step)"), columns: columns)
            print("worst row guessing \(name) \(step): \(error)")
            #expect(error < limit, "\(name) \(step): \(error)")
        }

        // The state of the token before each row's own is what llama.cpp saved.
        try capture.floats("\(index).h").withUnsafeBytes { bytes in
            guessing.states.contents().copyMemory(from: try #require(bytes.baseAddress), byteCount: bytes.count)
        }
        let x = try gpu.buffer(bytes: rows * width * 4)
        _ = try stream.run { e in
            try embedding.encode(e, tokens: tokens, output: x)
        }
        try expectRows(read(x, rows * width), "tok_embd", columns: width, within: 1e-6)
        _ = try stream.run { e in
            guessing.encodeEmbeddingHalf(e, embedded: x, rows: rows)
            try guessing.encodeFollow(e, x: x, rows: rows, position: depth)
        }
        for (half, step) in ["enorm", "hnorm"].enumerated() {
            let ours = (0..<rows).flatMap { read(guessing.joined, width, offset: (2 * $0 + half) * width) }
            try expectRows(ours, step, columns: width)
        }
        try expectRows(read(x, rows * width), "input", columns: width)
        for (isKey, key) in [(true, "k"), (false, "v")] {
            var ours: [Float] = []
            for row in 0..<rows {
                for head in 0..<layer.cache.shape.kvHeads {
                    ours += isKey ? layer.cache.keys(head: head, position: depth + row)
                        : layer.cache.values(head: head, position: depth + row)
                }
            }
            let error = worstRow(ours, try capture.floats("\(index).\(key)").map { Float(Float16($0)) }, columns: 1024)
            print("worst row guessing \(name) followed \(key): \(error)")
            #expect(error < 1e-3, "\(name) followed \(key): \(error)")
        }

        // The layer and the head, on the input we made.
        // At 512 rows llama.cpp's coarser multiplies leave its worst row up to 3.6e-3 from float arithmetic at the
        // steps of this layer (`otherPathsMatchFloatArithmetic`, which holds ours within 1e-3 of float).
        let out = try gpu.buffer(bytes: rows * width * 4), normed = try gpu.buffer(bytes: rows * width * 4)
        _ = try stream.run { e in
            try layer.encode(e, input: x, output: out, rows: rows, position: depth)
            guessing.encodeHeadNorm(e, input: out, output: normed, rows: rows)
        }
        try expectRows(read(out, rows * width), "output", columns: width, within: many ? 4e-3 : 1e-3)
        try expectRows(read(normed, rows * width), "head_norm", columns: width, within: many ? 4e-3 : 1e-3)
        // The wider limit at 512 rows must not hide a mistake of ours: the same layer and head on the same input of
        // ours, multiplying in float.
        let exactOut = try gpu.buffer(bytes: rows * width * 4), exactNormed = try gpu.buffer(bytes: rows * width * 4)
        layer.matmulPath = .row
        layer.rewind(to: depth)
        _ = try stream.run { e in
            try layer.encode(e, input: x, output: exactOut, rows: rows, position: depth)
            guessing.encodeHeadNorm(e, input: exactOut, output: exactNormed, rows: rows)
        }
        layer.matmulPath = nil
        for (step, ours, exact) in [("output", out, exactOut), ("head_norm", normed, exactNormed)] {
            let error = worstRow(read(ours, rows * width), read(exact, rows * width), columns: width)
            print("worst row guessing \(name) \(step) against the float path: \(error)")
            // At 512 rows the faster multiplies, which work in half precision there, were measured 1.09e-3 from float at
            // the worst row. The model never runs the whole layer on more than one row: a step only stores keys and
            // values, which are held to 1e-3 above.
            let limit: Float = !many ? 1e-3 : step == "output" ? 1.5e-3 : Limits.named.guessingHeadNorm
            #expect(error < limit, "\(name) \(step) against the float path: \(error)")
        }
        let logits = try capture.floats("\(index).logits"), top = try capture.floats("\(index).top")
        let scores = try gpu.buffer(bytes: vocabulary * 4)
        var worstLogits: Float = 0
        for (i, row) in capture.index.logitRows.enumerated() {
            _ = try stream.run { e in
                try table.score(e, normed: normed, offset: row * width * 4, count: 1, into: scores)
            }
            let ours = read(scores, vocabulary)
            let error = relativeError(ours, Array(logits[i * vocabulary..<(i + 1) * vocabulary]))
            worstLogits = max(worstLogits, error)
            #expect(error < 1e-3, "\(name) logits of row \(row): \(error)")
            let best = ours.indices.sorted { ours[$0] > ours[$1] }.prefix(2)
            #expect(Array(best) == [Int(top[row * 4]), Int(top[row * 4 + 2])], "\(name) row \(row)")
        }

        print("worst row guessing \(name) logits: \(worstLogits)")

        // The first row once more, the way a draft runs it.
        layer.rewind(to: depth)
        _ = try stream.run { e in
            try embedding.encode(e, tokens: [tokens[0]], output: x)
            try guessing.encodeGuess(e, x: x, position: depth, first: true, table: table)
        }
        #expect(table.topTokens(count: 1) == [Int32(top[0])], "\(name): the guess")
        let ours = read(try #require(guessing.scores), vocabulary)
        let second = ours.indices.sorted { ours[$0] > ours[$1] }.prefix(2)
        #expect(Array(second) == [Int(top[0]), Int(top[2])], "\(name): the guess's best two")
    }

    /// The wider limits above must not hide a mistake of ours: every other multiply path is held against the same
    /// layer multiplying in float, row by row. The output within 1e-3; a step inside the layer within 1e-3 or llama.cpp's
    /// own distance from float arithmetic at that step, whichever is larger. Some files have a wider figure than 1e-3 in
    /// some cases (`Limits`).
    @Test(.enabled(if: !otherPaths.isEmpty, "this GPU has no accelerators"), arguments: layers, cases)
    func otherPathsMatchFloatArithmetic(layer index: Int, name: String) throws {
        let gpu = try GPU()
        let capture = try Capture(name)
        let rows = capture.index.rows
        let (layer, run) = try prepared(gpu, index, capture)
        func values(_ path: MatMulPath) throws -> [[Float]] {
            let output = try run(path)
            return Self.steps.map { step in
                let (buffer, columns) = layer.step(step)
                return read(buffer, rows * columns)
            } + [output]
        }
        let exact = try values(.row)
        let columns = Self.steps.map { layer.step($0).columns }
        let limit = Limits.named.otherPaths(name)
        for path in otherPaths {
            let ours = try values(path)
            for (i, step) in Self.steps.enumerated() {
                let llama = worstRow(try capture.floats("\(index).\(step.rawValue)"), exact[i], columns: columns[i])
                let error = worstRow(ours[i], exact[i], columns: columns[i])
                print("worst row \(path) \(index) \(name) \(step.rawValue): \(error), llama.cpp \(llama)")
                let holds = { #expect(error < max(limit, llama), "\(path) \(index) \(name) \(step.rawValue): \(error)") }
                // Known, and the same on both half paths: layer 64's gated attention at 512 rows has a row 1.36e-3 from
                // float arithmetic, where llama.cpp's worst is 1.19e-3. Its softmax is peaked, so that what the half
                // queries, keys and values are off by grows.
                withKnownIssue("a row of layer 64's gated attention is 1.36e-3 off") {
                    holds()
                } when: {
                    names27BIQ4 && index == 64 && name == "c512" && step == .gated
                        && error >= max(limit, llama) && error < 1.5e-3
                }
            }
            let error = worstRow(ours[Self.steps.count], exact[Self.steps.count], columns: layer.width)
            print("worst row \(path) \(index) \(name) output: \(error)")
            #expect(error < limit, "\(path) \(index) \(name) output: \(error)")
        }
    }
}
