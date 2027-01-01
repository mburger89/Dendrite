import Accelerate
import DendriteGGUF
import DendriteMetal
import DendriteTestSupport
import Foundation
import Metal
import Testing
@testable import DendriteLlama
@testable import DendriteOps

private let environment = ProcessInfo.processInfo.environment

/// The model file the run names, if it is one of the plain layer's; captures of another kind are not for these tests.
let plainModel: (file: GGUFFile, configuration: LlamaConfiguration)? = {
    guard let path = environment["DENDRITE_MODEL"], let file = try? GGUFFile(url: URL(filePath: path)),
          let configuration = try? LlamaConfiguration(file: file) else { return nil }
    return (file, configuration)
}()

/// One case of `dendrite-check capture --rows 1` (Tools/Check/CAPTURES.md).
struct PlainCapture {
    struct Index: Decodable {
        let rows: Int
        let depth: Int
        let tokens: [Int32]
        let logitRows: [Int]
    }

    let folder: URL
    let index: Index

    /// `variable` names the folder of the cases in the environment.
    init(_ name: String, in variable: String = "DENDRITE_CAPTURES") throws {
        folder = URL(filePath: environment[variable] ?? "").appending(path: name)
        try requireFittingCaptures(folder)
        index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: folder.appending(path: "index.json")))
    }

    func floats(_ name: String) throws -> [Float] {
        let data = try Data(contentsOf: folder.appending(path: "\(name).f32"))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}

/// `‖ours − reference‖ / ‖reference‖`; infinite for other lengths and for what is not a number. With Accelerate: these
/// run in a debug build over millions of values.
func captureError<Ours: AccelerateBuffer, Theirs: AccelerateBuffer>(_ ours: Ours, _ reference: Theirs) -> Float
    where Ours.Element == Float, Theirs.Element == Float {
    guard ours.count == reference.count, ours.count >= 1 else { return .infinity }
    let difference = vDSP.sumOfSquares(vDSP.subtract(ours, reference))
    let error = (difference / max(vDSP.sumOfSquares(reference), .leastNormalMagnitude)).squareRoot()
    return error.isNaN ? .infinity : error
}

/// Which stored halves are further from llama.cpp's values than rounding allows, and the most any uses of the bound.
/// Each side rounds once, half the spacing of halves at that value each, together one spacing, and before that our
/// turn may be off by 1e-5 of the row's largest, which is the limit this test has for the queries. The spacing is small
/// beside the turn's error for a key near zero, and large beside it for a large one, so a count of halves alone says
/// nothing.
func storedHalves(_ ours: [Float], _ theirs: [Float], columns: Int) -> (beyond: [Int], mostUsed: Float) {
    var beyond: [Int] = [], mostUsed: Float = 0
    for start in stride(from: 0, to: min(ours.count, theirs.count), by: columns) {
        let row = start..<start + columns
        let largest = theirs[row].reduce(0) { max($0, abs($1)) }
        for i in row {
            let spacing = Float(spacingOfHalves(at: Double(theirs[i])))
            let used = abs(ours[i] - Float(Float16(theirs[i]))) / (spacing + 1e-5 * largest)
            mostUsed = max(mostUsed, used)
            if !(used <= 1) { beyond.append(i) }
        }
    }
    return (beyond, mostUsed)
}

/// Holds stored keys or values against llama.cpp's by `storedHalves`, and shows that the check can fail: the largest
/// moved two halves further from zero.
///
/// Stored keys also have `Double` to decide, because llama.cpp's own turn can be further off than the bound. A key
/// beyond it passes only if ours is the right one: what the preparing step alone makes of llama.cpp's input is the
/// `Double` value rounded once (`fitsRoundingOnce`), and the key of the layer's run, with our multiply before it, is
/// within half the spacing of halves plus 1e-5 of the row's largest of the `Double` value, as one rounded once is.
func expectStored(_ ours: [Float], _ theirs: [Float], columns: Int, _ what: String, double: PreparedAlone? = nil,
                  sourceLocation: SourceLocation = #_sourceLocation) {
    #expect(ours.count == theirs.count, "\(what)", sourceLocation: sourceLocation)
    let found = storedHalves(ours, theirs, columns: columns)
    let rowLargest = double.map { largestPerRow($0.unroundedKeys, columns: columns) } ?? []
    /// Of the values beyond the bound, those that `Double` does not clear.
    func refused(_ keys: [Float], _ beyond: [Int]) -> [Int] {
        guard let double else { return beyond }
        return beyond.filter { i in
            let unrounded = double.unroundedKeys[i], largest = rowLargest[i / columns]
            return !(fitsRoundingOnce(double.keys[i], unrounded, rowLargest: largest)
                && abs(Double(keys[i]) - unrounded) <= spacingOfHalves(at: unrounded) / 2 + 1e-5 * largest)
        }
    }
    let unexplained = refused(ours, found.beyond)
    var wrong = ours
    let large = theirs.indices.max { abs(theirs[$0]) < abs(theirs[$1]) } ?? 0
    let half = Float16(theirs[large])
    wrong[large] = Float(half < 0 ? half.nextDown.nextDown : half.nextUp.nextUp)
    let noticed = refused(wrong, storedHalves(wrong, theirs, columns: columns).beyond).count
    let differing = zip(ours, theirs).count { $0 != Float(Float16($1)) }
    print("halves \(what): \(differing) of \(ours.count) differ, \(found.beyond.count) beyond the bound, most used "
        + "\(found.mostUsed) of it; \(found.beyond.count - unexplained.count) of those cleared by Double, "
        + "\(unexplained.count) not; \(noticed) not cleared with the largest moved to \(wrong[large])")
    if let double {
        func shown(_ i: Int) -> String {
            "row \(i / columns) value \(i % columns): ours \(ours[i]), llama.cpp \(theirs[i]), Double "
                + "\(double.unroundedKeys[i]), the preparing step alone \(double.keys[i])"
        }
        let worst = found.beyond.max { a, b in
            abs(ours[a] - theirs[a]) / rowLargestFloat(theirs, a, columns)
                < abs(ours[b] - theirs[b]) / rowLargestFloat(theirs, b, columns)
        }
        if let worst { print("worst beyond \(what) \(shown(worst))") }
        for i in unexplained.prefix(20) { print("not cleared \(what) \(shown(i))") }
        func fromAlone(_ keys: some Sequence<Int>) -> Double {
            keys.reduce(0) {
                max($0, abs(Double(ours[$1] - double.keys[$1])) / spacingOfHalves(at: double.unroundedKeys[$1]))
            }
        }
        print("the layer's run against the preparing step alone \(what): largest difference, in spacings of halves, "
            + "\(fromAlone(found.beyond)) among those beyond, \(fromAlone(ours.indices)) among all")
    }
    #expect(unexplained.isEmpty, "\(what): \(unexplained.count) stored values further than rounding allows",
            sourceLocation: sourceLocation)
    #expect(noticed == unexplained.count + 1, "\(what): a value two halves off must be noticed",
            sourceLocation: sourceLocation)
}

private func rowLargestFloat(_ values: [Float], _ i: Int, _ columns: Int) -> Float {
    values[i / columns * columns..<(i / columns + 1) * columns].reduce(.leastNormalMagnitude) { max($0, abs($1)) }
}

/// The largest error of any row of `columns` values: a norm over the whole tensor lets one bad row hide.
func worstCaptureRow(_ ours: [Float], _ reference: [Float], columns: Int) -> Float {
    guard ours.count == reference.count, !ours.isEmpty else { return .infinity }
    return stride(from: 0, to: ours.count, by: columns)
        .map { captureError(ours[$0..<$0 + columns], reference[$0..<$0 + columns]) }
        .max() ?? .infinity
}

func values(_ buffer: any MTLBuffer, _ count: Int, offset: Int = 0) -> [Float] {
    let start = (buffer.contents() + offset * 4).bindMemory(to: Float.self, capacity: count)
    return Array(UnsafeBufferPointer(start: start, count: count))
}

/// One layer of the named model, with `depth` tokens counted as stored, ready for a step of at most 512 rows.
struct PlainLayerRig {
    let gpu: GPU
    let configuration: LlamaConfiguration
    let workspace: PlainWorkspace
    let layer: PlainLayer
    let stream: CommandStream
    let depth: Int

    init(index: Int, depth: Int, rows: Int) throws {
        guard let plainModel else { throw CocoaError(.fileNoSuchFile) }
        gpu = try GPU()
        configuration = plainModel.configuration
        workspace = try PlainWorkspace(gpu: gpu, configuration: configuration, maxTokens: depth + rows)
        layer = try PlainLayer(workspace: workspace, file: plainModel.file, index: index)
        stream = try CommandStream(gpu: gpu)
        self.depth = depth
        // The layer counts what it has stored: rows of zeros are read to get there. What they leave in the cache is
        // overwritten where a test needs stored tokens.
        let zeros = try gpu.buffer(bytes: 512 * configuration.width * 4)
        let unused = try gpu.buffer(bytes: 512 * configuration.width * 4)
        memset(zeros.contents(), 0, zeros.length)
        for start in stride(from: 0, to: depth, by: 512) {
            _ = try stream.run { e in
                try layer.encode(e, input: zeros, output: unused, rows: min(512, depth - start), position: start)
            }
        }
    }

    /// Runs the step of the rows of `input`, on the multiply path given (nil: the fastest), and gives the output.
    func run(_ input: [Float], rows: Int, path: MatMulPath?) throws -> [Float] {
        let from = try input.withUnsafeBytes { try gpu.buffer(copying: $0) }
        let output = try gpu.buffer(bytes: rows * configuration.width * 4)
        layer.matmulPath = path
        layer.rewind(to: depth)
        _ = try stream.run { e in
            try layer.encode(e, input: from, output: output, rows: rows, position: depth)
        }
        return values(output, rows * configuration.width)
    }

    /// The queries of the last step of `rows` rows, [row][query head][head width], as attention took them.
    func queries(rows: Int) -> [Float] {
        let shape = configuration.shape
        var ordered: [Float] = []
        for row in 0..<rows {
            for head in 0..<shape.queryHeads {
                ordered += values(workspace.queries, shape.headWidth,
                                  offset: workspace.prepare.queryOffset(head: head, row: row, rows: rows))
            }
        }
        return ordered
    }

    /// The stored keys or values of `rows` rows from `depth` on, [row][key/value head][head width].
    func stored(keys: Bool, rows: Int) -> [Float] {
        var ordered: [Float] = []
        for row in 0..<rows {
            for head in 0..<configuration.shape.kvHeads {
                ordered += keys ? layer.cache.keys(head: head, position: depth + row)
                    : layer.cache.values(head: head, position: depth + row)
            }
        }
        return ordered
    }
}

/// Puts keys or values as captured, [token][key/value head][head width], into the cache from the first token on,
/// rounded to half as llama.cpp stores them.
func storeCaptured(_ captured: [Float], in buffer: any MTLBuffer, cache: KVCache) {
    let width = cache.shape.headWidth, heads = cache.shape.kvHeads
    let halves = buffer.contents().bindMemory(to: Float16.self, capacity: buffer.length / 2)
    for i in captured.indices {
        let token = i / (heads * width), head = i / width % heads
        halves[(head * cache.capacity + token) * width + i % width] = Float16(captured[i])
    }
}

/// Attention alone over the captured keys and values, from `queries`, [row][query head][head width].
func attendCaptured(_ capture: PlainCapture, layer index: Int, queries q: [Float],
                    accelerated: Bool = true) throws -> [Float] {
    guard let plainModel else { throw CocoaError(.fileNoSuchFile) }
    let rows = capture.index.rows, depth = capture.index.depth
    let configuration = plainModel.configuration
    let shape = configuration.shape
    let gpu = try GPU()
    let workspace = try PlainWorkspace(gpu: gpu, configuration: configuration, maxTokens: depth + rows)
    let tuning = accelerated ? nil : AttentionTuning(rowsPerBlock: 4, threads: 256, acceleratorFromRows: .max)
    let attention = try Attention(gpu: gpu, shape: shape, maxRows: rows, tuning: tuning)
    let cache = try KVCache(gpu: gpu, shape: shape, maxTokens: depth + rows)
    let stream = try CommandStream(gpu: gpu)
    for (buffer, state, step) in [(cache.keyBuffer, "state_k", "k"), (cache.valueBuffer, "state_v", "v")] {
        let before = try depth > 0 ? capture.floats("\(index).\(state)") : []
        storeCaptured(before + (try capture.floats("\(index).\(step)")), in: buffer, cache: cache)
    }
    let queries = try gpu.buffer(bytes: Attention.queryBytes(rows: rows, shape: shape))
    let stored = queries.contents().bindMemory(to: Float.self, capacity: queries.length / 4)
    for row in 0..<rows {
        for head in 0..<shape.queryHeads {
            let offset = workspace.prepare.queryOffset(head: head, row: row, rows: rows)
            for d in 0..<shape.headWidth {
                stored[offset + d] = q[(row * shape.queryHeads + head) * shape.headWidth + d]
            }
        }
    }
    let width = shape.queryHeads * shape.headWidth
    let output = try gpu.buffer(bytes: rows * width * 4)
    _ = try stream.run { e in
        attention.encode(e, queries: queries, qg: nil, cache: cache, output: output, rows: rows, position: depth)
    }
    return values(output, rows * width)
}
