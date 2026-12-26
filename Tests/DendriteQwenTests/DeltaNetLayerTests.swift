import DendriteGGUF
import DendriteMetal
import DendriteOps
import DendriteQwen
import DendriteTestSupport
import Foundation
import Metal
import Testing

/// The whole of layer 0 with the model's weights, against what llama.cpp computed for it (Tools/Check/CAPTURES.md).
@Suite(.serialized, .enabled(if: LayerRig.available, "DENDRITE_MODEL and DENDRITE_CAPTURES are not both set"))
struct DeltaNetLayerTests {
    static let limit: Float = 1e-3

    /// At 512 rows llama.cpp multiplies about 4e-4 from float arithmetic on every matrix, and so do we, each in its own
    /// direction. Through the two multiplies of the feed-forward block the two differences add up to 1.24e-3 on
    /// `ffn_out`, so that step alone has a wider limit; docs/proof-results.md records it. The next test holds us to
    /// float arithmetic. This one prints both distances from float arithmetic.
    @Test func promptFromEmpty() throws {
        let exact = try LayerRig()
        exact.layer.path = .row
        _ = try exact.step("c512")
        let rig = try LayerRig()
        let output = try rig.step("c512")
        for value in DeltaNetWorkspace.Value.allCases {
            let count = 512 * rig.layer.workspace.columns(value)
            let float = exact.floats(exact.layer.workspace.buffer(value), count)
            print("c512 \(value.rawValue): from float arithmetic llama.cpp "
                  + "\(relativeError(try rig.read("c512", value.rawValue), float)), ours "
                  + "\(relativeError(rig.floats(rig.layer.workspace.buffer(value), count), float))")
        }
        try rig.compare(output, "c512", widened: [.ffnOut: 2 * Self.limit])
    }

    /// The paths taken by themselves against the same layer multiplying in float.
    @Test func promptFromEmptyMatchesFloatArithmetic() throws {
        /// Every value of the step and then its output, and how wide each is.
        func values(_ path: MatMulPath?) throws -> (values: [[Float]], columns: [Int]) {
            let rig = try LayerRig()
            rig.layer.path = path
            let output = try rig.step("c512")
            let columns = DeltaNetWorkspace.Value.allCases.map(rig.layer.workspace.columns)
            return (zip(DeltaNetWorkspace.Value.allCases, columns).map {
                rig.floats(rig.layer.workspace.buffer($0), 512 * $1)
            } + [output], columns + [rig.layer.workspace.width])
        }
        let ours = try values(nil), exact = try values(.row)
        let names = DeltaNetWorkspace.Value.allCases.map(\.rawValue) + ["output"]
        for (i, name) in names.enumerated() {
            let error = worstRow(ours.values[i], exact.values[i], columns: ours.columns[i])
            print("worst row c512 \(name): \(error) from float arithmetic")
            #expect(error < Limits.named.deltaNetPrompt, "\(name): \(error)")
        }
    }

    @Test(arguments: ["c5", "c1"])
    func shortStep(name: String) throws {
        let rig = try LayerRig()
        try rig.load(name)
        try rig.compare(rig.step(name), name)
    }

    @Test func keptRowsAreAppliedByTheNextStep() throws {
        let rig = try LayerRig()
        try rig.load("c5")
        try rig.compare(rig.step("c5"), "c5")
        rig.layer.keep(5)
        try rig.compare(rig.step("r5"), "r5")
    }

    /// `encodeMultiplies` is what a timing takes for the multiplies' share, so it has to do all of a step's.
    @Test func multipliesAloneGiveTheStepsValuesAgain() throws {
        let rig = try LayerRig()
        try rig.load("c5")
        _ = try rig.step("c5")
        try rig.redoMultiplies("c5", rows: 5)
    }

    /// The row path computes in float and the accelerators in half, so their results differ in the last bits.
    @Test(.enabled(if: runnablePaths.contains(.accelerator))) func aForcedPathIsTheOneUsed() throws {
        let rig = try LayerRig()
        func output(_ path: MatMulPath) throws -> [Float] {
            rig.layer.path = path
            try rig.load("c5")
            return try rig.step("c5")
        }
        let inFloat = try output(.row), inHalf = try output(.accelerator)
        #expect(inFloat != inHalf)
        #expect(worstRow(inHalf, inFloat, columns: rig.layer.workspace.width) < Self.limit)
    }

    /// The layer on an encoder that may run dispatches side by side, writing its output over its input.
    @Test(arguments: runnablePaths)
    func inPlaceOnAConcurrentEncoder(path: MatMulPath) throws {
        let rig = try LayerRig()
        rig.layer.path = path
        try rig.load("c5")
        let apart = try rig.step("c5")
        try rig.load("c5")
        let inPlace = try rig.stepInPlaceAndConcurrently(rig.read("c5", "input"))
        #expect(relativeError(inPlace, apart) < 1e-6)
        rig.layer.keep(5)
        try rig.compare(rig.step("r5"), "r5")
    }

    /// After `keep(k)` the next token comes out as in a layer that saw only those k rows, one at a time.
    @Test(arguments: 1...5)
    func keepingSomeRowsForgetsTheRest(kept: Int) throws {
        let rig = try LayerRig()
        let guesses = try rig.read("c5", "input")
        let next = Array(try rig.read("r5", "input").prefix(rig.layer.workspace.width))

        try rig.load("c5")
        _ = try rig.step(guesses)
        rig.layer.keep(kept)
        let after = try rig.step(next)

        let other = try LayerRig(maxGuesses: 0)
        try other.load("c5")
        for row in 0..<kept {
            _ = try other.step(Array(guesses[row * rig.layer.workspace.width..<(row + 1) * rig.layer.workspace.width]))
        }
        let error = worstRow(after, try other.step(next), columns: rig.layer.workspace.width)
        #expect(error < Self.limit, "after keep(\(kept)): \(error)")
    }
}

/// The paths that this Mac's GPU can run.
private let runnablePaths: [MatMulPath] = {
    let accelerators = (try? GPU().hasAccelerators) ?? false
    return MatMulPath.allCases.filter { accelerators || !$0.needsAccelerators }
}()

private struct LayerRig {
    static var available: Bool { path("DENDRITE_MODEL") != nil && path("DENDRITE_CAPTURES") != nil }

    private static func path(_ variable: String) -> URL? {
        ProcessInfo.processInfo.environment[variable].map { URL(fileURLWithPath: $0) }
    }

    let layer: DeltaNetLayer
    private let stream: CommandStream
    private let input, output: any MTLBuffer
    private let captures: URL

    init(maxGuesses: Int = 4) throws {
        let gpu = try GPU()
        stream = try CommandStream(gpu: gpu)
        captures = try #require(Self.path("DENDRITE_CAPTURES"))
        let file = try GGUFFile(url: #require(Self.path("DENDRITE_MODEL")))
        layer = try DeltaNetLayer(gpu: gpu, file: file, index: 0, heads: QwenConfiguration(file: file).heads,
                                  maxGuesses: maxGuesses)
        let bytes = layer.workspace.maxRows * layer.workspace.width * 4
        input = try gpu.buffer(bytes: bytes)
        output = try gpu.buffer(bytes: bytes)
    }

    func read(_ name: String, _ tensor: String) throws -> [Float] {
        let folder = captures.appendingPathComponent(name)
        try requireFittingCaptures(folder)
        let data = try Data(contentsOf: folder.appendingPathComponent("0.\(tensor).f32"))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    func load(_ name: String) throws {
        layer.state.load(recurrent: try read(name, "state_recurrent"), history: try read(name, "state_conv"))
    }

    func step(_ name: String) throws -> [Float] {
        try step(read(name, "input"))
    }

    func step(_ values: [Float]) throws -> [Float] {
        let rows = values.count / layer.workspace.width
        values.withUnsafeBytes { input.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        _ = try stream.run(advancing: [layer.state]) { encoder in
            try layer.encode(encoder, input: input, output: output, rows: rows)
        }
        return floats(output, values.count)
    }

    func stepInPlaceAndConcurrently(_ values: [Float]) throws -> [Float] {
        let rows = values.count / layer.workspace.width
        values.withUnsafeBytes { input.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let queue = try #require(input.device.makeCommandQueue())
        let commands = try #require(queue.makeCommandBuffer())
        let encoder = try #require(commands.makeComputeCommandEncoder(dispatchType: .concurrent))
        try layer.encode(encoder, input: input, output: input, rows: rows)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        #expect(commands.status == .completed)
        return floats(input, values.count)
    }

    /// Clears what the multiplies write, runs them alone, and compares what they wrote.
    func redoMultiplies(_ name: String, rows: Int) throws {
        let written: [DeltaNetWorkspace.Value] = [.qkv, .z, .alpha, .betaRaw, .attnOut, .ffnGate, .ffnUp, .ffnOut]
        for value in written {
            let buffer = layer.workspace.buffer(value)
            buffer.contents().initializeMemory(as: UInt8.self, repeating: 0, count: buffer.length)
        }
        _ = try stream.run { try layer.encodeMultiplies($0, rows: rows) }
        for value in written {
            let ours = floats(layer.workspace.buffer(value), rows * layer.workspace.columns(value))
            let error = relativeError(ours, try read(name, value.rawValue))
            #expect(error < DeltaNetLayerTests.limit, "\(name) \(value.rawValue): \(error)")
        }
    }

    /// The output of the last step and every value on the way to it.
    func compare(_ result: [Float], _ name: String, widened: [DeltaNetWorkspace.Value: Float] = [:],
                 sourceLocation: SourceLocation = #_sourceLocation) throws {
        let limit = DeltaNetLayerTests.limit
        let rows = result.count / layer.workspace.width
        for step in DeltaNetWorkspace.Value.allCases {
            let ours = floats(layer.workspace.buffer(step), rows * layer.workspace.columns(step))
            let error = relativeError(ours, try read(name, step.rawValue))
            #expect(error < widened[step] ?? limit, "\(name) \(step.rawValue): \(error)",
                    sourceLocation: sourceLocation)
        }
        let error = relativeError(result, try read(name, "output"))
        print("\(name): output error \(error)")
        #expect(error < limit, "\(name) output: \(error)", sourceLocation: sourceLocation)
    }

    func floats(_ buffer: any MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }
}

/// ‖ours − reference‖ / ‖reference‖.
private func relativeError(_ ours: [Float], _ reference: [Float]) -> Float {
    precondition(ours.count == reference.count, "\(ours.count) values against \(reference.count)")
    var difference: Float = 0, size: Float = 0
    for (a, b) in zip(ours, reference) {
        difference += (a - b) * (a - b)
        size += b * b
    }
    return size > 0 ? (difference / size).squareRoot() : difference.squareRoot()
}
