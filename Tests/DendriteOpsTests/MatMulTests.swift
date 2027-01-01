import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

/// Row counts on and off the tile sizes.
private let allRows = [1, 2, 5, 8, 9, 16, 17, 33, 511, 512]
/// More row counts off the tile sizes, for the narrower matrices only, so that the run stays short.
private let moreRows = [65, 129, 200, 257]
/// The paths that this Mac's GPU can run.
let testedPaths: [MatMulPath] = {
    let accelerators = (try? GPU().hasAccelerators) ?? false
    return MatMulPath.allCases.filter { accelerators || !$0.needsAccelerators }
}()

/// Runs one product on the GPU. The offsets, `skip` values of 4 bytes, are not zero, so that a kernel that ignores
/// them fails.
private func run(_ matmul: MatMul, _ gpu: GPU, _ w: WeightMatrix, _ activations: [Float], rows: Int,
                 path: MatMulPath, skip: Int = 16) throws -> [Float] {
    let input = try gpu.buffer(bytes: (skip + rows * w.inputs) * 4)
    activations.withUnsafeBytes { raw in
        _ = memcpy(input.contents() + skip * 4, raw.baseAddress!, rows * w.inputs * 4)
    }
    // One value more than needed, to see that nothing is written past the end.
    let count = skip + rows * w.outputs + 1
    let output = try gpu.buffer(bytes: count * 4)
    let y = output.contents().bindMemory(to: Float.self, capacity: count)
    for i in 0..<count { y[i] = 12345 }
    _ = try CommandStream(gpu: gpu).run { e in
        try matmul.encode(e, w, input: input, inputOffset: skip * 4, output: output, outputOffset: skip * 4,
                          rows: rows, path: path)
    }
    #expect(y[skip - 1] == 12345 && y[count - 1] == 12345, "wrote outside its rows")
    return Array(UnsafeBufferPointer(start: y + skip, count: rows * w.outputs))
}

private func activations(rows: Int, inputs: Int, seed: UInt64) -> [Float] {
    var random = Random(seed)
    return (0..<rows * inputs).map { _ in Float.random(in: -1...1, using: &random) }
}

private func check(_ file: GGUFFile, _ name: String, rows: [Int], label: String, skip: Int = 16,
                   rowSimdgroups: Int? = nil) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu, rowSimdgroups: rowSimdgroups)
    let w = try WeightMatrix(gpu: gpu, file: file, name: name)
    let info = try file.tensor(name)
    let most = rows.max() ?? 1
    let x = activations(rows: most, inputs: w.inputs, seed: 3)
    let reference = multiply(unpack(info.type, file.withBytes(of: info) { Array($0) }), inputs: w.inputs, x, rows: most)
    for path in testedPaths {
        for count in rows {
            let y = try run(matmul, gpu, w, x, rows: count, path: path, skip: skip)
            let error = worstRowError(y, Array(reference.prefix(count * w.outputs)), outputs: w.outputs)
            #expect(error <= 1e-3, "\(label), \(path.rawValue), \(count) rows: \(error)")
        }
    }
}

/// The widths of the model's matrices, and widths where the threads' shares of a row come out uneven (one, three and
/// thirteen blocks) or even (twelve).
/// F32 rows come in any width.
private let shapes: [(TensorType, Int)] = [TensorType.iq4_XS, .q5_K, .q6_K, .q4_K, .q8_0, .bf16, .f32].flatMap { type in
    [256, 768, 2560, 3072, 3328, 4096, 5120, 6144, 17408].map { (type, $0) }
} + [4, 64, 100, 300].flatMap { [(TensorType.f32, $0), (.bf16, $0)] }
    // Q8_0's blocks are 32 weights, so a row need not be a multiple of 256.
    + [32, 96, 288, 1056].map { (TensorType.q8_0, $0) }

@Test(arguments: shapes)
func randomWeightsMatchTheReference(type: TensorType, inputs: Int) throws {
    // An odd number of outputs, so that any grouping of output rows has a remainder.
    let outputs = 49
    var random = Random(UInt64(type.rawValue) + UInt64(inputs))
    let file = try matrixFile(type, inputs: inputs, outputs: outputs,
                              bytes: randomBytes(type, elements: inputs * outputs, using: &random))
    try check(file, "w", rows: inputs <= 768 ? allRows + moreRows : allRows, label: "\(type) K=\(inputs)")
}

/// A file without `output.weight` scores with its word table. No other tensor has a stand-in: one that is missing
/// fails the test that asks for it.
private func standIn(_ name: String, among tensors: Set<String>) -> String {
    name == "output.weight" && !tensors.contains(name) ? "token_embd.weight" : name
}

@Test func onlyTheOutputTableHasAStandIn() {
    #expect(standIn("output.weight", among: []) == "token_embd.weight")
    #expect(standIn("output.weight", among: ["output.weight"]) == "output.weight")
    #expect(standIn("blk.0.ssm_alpha.weight", among: ["token_embd.weight"]) == "blk.0.ssm_alpha.weight")
}

/// The first `limit` output rows of real matrices, so that the reference stays quick.
@Test(.enabled(if: modelPath != nil), arguments: [
    ("blk.0.ssm_alpha.weight", 48), ("blk.0.attn_gate.weight", 96), ("blk.0.attn_qkv.weight", 96),
    ("blk.0.ffn_down.weight", 80), ("blk.0.ffn_up.weight", 80), ("output.weight", 80),
])
func realWeightsMatchTheReference(name: String, limit: Int) throws {
    let model = try GGUFFile(url: URL(fileURLWithPath: modelPath ?? ""))
    let info = try model.tensor(standIn(name, among: Set(model.tensors.keys)))
    let inputs = info.shape[0], outputs = min(limit, info.shape[1])
    let bytes = model.withBytes(of: info) { Array($0.prefix(inputs / info.type.blockElements * info.type.blockBytes * outputs)) }
    let file = try matrixFile(info.type, inputs: inputs, outputs: outputs, bytes: bytes)
    try check(file, "w", rows: [1, 5, 17], label: name)
}

/// One whole matrix straight from the model's mapping, which is how the layers will use it.
@Test(.enabled(if: modelPath != nil))
func aMappedMatrixOfTheModelMatches() throws {
    let model = try GGUFFile(url: URL(fileURLWithPath: modelPath ?? ""))
    try check(model, "blk.3.attn_k.weight", rows: [1, 5], label: "mapped attn_k")
}

/// The whole output table, mapped where it lies in the file, some gigabytes of it for BF16. Its first and last rows
/// are compared with the reference: all of them would take the reference far too long.
@Test(.enabled(if: modelPath != nil))
func theWholeOutputTableMultipliesMapped() throws {
    let model = try GGUFFile(url: URL(fileURLWithPath: modelPath ?? ""))
    let name = standIn("output.weight", among: Set(model.tensors.keys))
    let info = try model.tensor(name)
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    let w = try WeightMatrix(gpu: gpu, file: model, name: name)
    let kept = 40, rows = 5
    let x = activations(rows: rows, inputs: w.inputs, seed: 7)
    let ends = [0, w.outputs - kept].map { first in
        let bytes = model.withBytes(of: info) { Array($0[first * w.rowBytes..<(first + kept) * w.rowBytes]) }
        return multiply(unpack(info.type, bytes), inputs: w.inputs, x, rows: rows)
    }
    for path in testedPaths {
        for count in [1, rows] {
            let y = try run(matmul, gpu, w, x, rows: count, path: path)
            for (end, first) in [0, w.outputs - kept].enumerated() {
                let ours = (0..<count).flatMap { y[$0 * w.outputs + first..<$0 * w.outputs + first + kept] }
                let error = worstRowError(ours, Array(ends[end].prefix(count * kept)), outputs: kept)
                #expect(error <= 1e-3, "\(name) from row \(first), \(path.rawValue), \(count) rows: \(error)")
            }
        }
    }
}

/// The Q5_K and Q6_K splits that were measured faster: the answers have to be right with them.
@Test(arguments: [(TensorType.q5_K, 2560, 8), (.q5_K, 4096, 6), (.q6_K, 9216, 8), (.q6_K, 17408, 8)])
func theMeasuredRowSplitsOfQ5AndQ6MatchTheReference(type: TensorType, inputs: Int, simdgroups: Int) throws {
    #expect(MatMulRow.simdgroups(type, inputs: inputs) == simdgroups)
    var random = Random(37)
    let outputs = 33
    let file = try matrixFile(type, inputs: inputs, outputs: outputs,
                              bytes: randomBytes(type, elements: inputs * outputs, using: &random))
    try check(file, "w", rows: [1, 2], label: "\(type), \(inputs) wide")
}

/// The split the speed measurements try in place of the table's, for both row kernels: the answers stay right, and
/// nothing else changes.
@Test(arguments: [(TensorType.q6_K, 3584, 8), (.q4_K, 3584, 6), (.q6_K, 2560, 2)])
func aTriedRowSplitMatchesTheReference(type: TensorType, inputs: Int, simdgroups: Int) throws {
    let kernel = try MatMulRow(gpu: try GPU())
    let usual = kernel.split(type, inputs: inputs)
    kernel.tried = simdgroups
    #expect(usual == MatMulRow.simdgroups(type, inputs: inputs) && kernel.split(type, inputs: inputs) == simdgroups)
    var random = Random(41)
    let file = try matrixFile(type, inputs: inputs, outputs: 33,
                              bytes: randomBytes(type, elements: inputs * 33, using: &random))
    try check(file, "w", rows: [1], label: "\(type), \(inputs) wide, \(simdgroups) simdgroups", rowSimdgroups: simdgroups)
}

/// The split a matrix's pipeline really shares a row among, which a measurement prints beside its figure.
@Test func theSplitThatIsUsedIsSaid() throws {
    var random = Random(43)
    let file = try matrixFile(.q6_K, inputs: 256, outputs: 33, bytes: randomBytes(.q6_K, elements: 256 * 33, using: &random))
    let gpu = try GPU()
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w")
    #expect(try MatMul(gpu: gpu, rowSimdgroups: 8).rowSplit(w) == 8)
    #expect(try MatMul(gpu: gpu, rowSimdgroups: nil).rowSplit(w) == MatMulRow.simdgroups(.q6_K, inputs: 256))
}

/// Buffers need only start on 4 bytes, so offsets that are 4 modulo 16 have to work too.
@Test(arguments: [TensorType.iq4_XS, .q5_K, .q6_K, .q4_K, .q8_0, .bf16, .f32])
func offsetsOfFourBytesModuloSixteen(type: TensorType) throws {
    var random = Random(11)
    let file = try matrixFile(type, inputs: 768, outputs: 49,
                              bytes: randomBytes(type, elements: 768 * 49, using: &random))
    try check(file, "w", rows: [1, 2, 5, 9, 33, 129], label: "\(type), offsets 68", skip: 17)
}

/// A tensor of a GGUF file may start at any multiple of 32 bytes, so a mapped matrix starts anywhere in its page.
@Test(arguments: [(TensorType.q4_K, 2560), (.q8_0, 288), (.bf16, 100)])
func tensorsAnywhereInAPageMatch(type: TensorType, inputs: Int) throws {
    let outputs = 17
    var random = Random(23)
    for skip in [32, 96, 2144] {
        let bytes = randomBytes(type, elements: inputs * outputs, using: &random)
        let file = try matrixFile(type, inputs: inputs, outputs: outputs, bytes: bytes, before: skip)
        try check(file, "w", rows: [1, 5, 33], label: "\(type), \(skip) bytes further on")
    }
}

/// A row of zeros gives zeros; a NaN stays visible in its own row's results and reaches no other row.
@Test(arguments: [2, 5, 9, 16, 20])
func zeroRowsGiveZeroAndNaNStaysInItsRow(rows: Int) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    var random = Random(13)
    let inputs = 768, outputs = 49
    let bytes = randomBytes(.iq4_XS, elements: inputs * outputs, using: &random)
    let file = try matrixFile(.iq4_XS, inputs: inputs, outputs: outputs, bytes: bytes)
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w")
    var x = activations(rows: rows, inputs: inputs, seed: 4)
    let zero = 0, bad = 1
    for i in 0..<inputs { x[zero * inputs + i] = 0 }
    let reference = multiply(unpack(.iq4_XS, bytes), inputs: inputs, x, rows: rows)
    x[bad * inputs + 300] = .nan
    for path in testedPaths {
        let y = try run(matmul, gpu, w, x, rows: rows, path: path)
        let zeros = y[zero * outputs..<(zero + 1) * outputs].filter { $0 != 0 }
        #expect(zeros.isEmpty, "\(path.rawValue): the zero row")
        let numbers = y[bad * outputs..<(bad + 1) * outputs].filter { !$0.isNaN }
        #expect(numbers.isEmpty, "\(path.rawValue): the NaN row")
        for row in 0..<rows where row != bad && row != zero {
            let range = row * outputs..<(row + 1) * outputs
            let error = worstRowError(Array(y[range]), Array(reference[range]), outputs: outputs)
            #expect(error <= 1e-3, "\(path.rawValue), row \(row): \(error)")
        }
    }
}

/// A matrix of 256 inputs and 2 outputs: a row of activations is 1024 bytes and a row of results 8.
private struct Fixture {
    let gpu: GPU
    let matmul: MatMul
    let w: WeightMatrix

    init() throws {
        gpu = try GPU()
        matmul = try MatMul(gpu: gpu)
        var random = Random(5)
        let file = try matrixFile(.iq4_XS, inputs: 256, outputs: 2, bytes: randomBytes(.iq4_XS, elements: 512, using: &random))
        w = try WeightMatrix(gpu: gpu, file: file, name: "w", storage: .copied)
    }

    /// Encodes on the row path, with buffers of exactly the right length unless told otherwise.
    func encode(inputBytes: Int? = nil, outputBytes: Int? = nil, inputOffset: Int = 0, outputOffset: Int = 0,
                rows: Int = 1) throws {
        let input = try gpu.buffer(bytes: inputBytes ?? max(rows, 1) * 1024)
        let output = try gpu.buffer(bytes: outputBytes ?? max(rows, 1) * 8)
        try encode(input: input, inputOffset: inputOffset, output: output, outputOffset: outputOffset, rows: rows)
    }

    func encode(input: any MTLBuffer, inputOffset: Int, output: any MTLBuffer, outputOffset: Int, rows: Int) throws {
        _ = try CommandStream(gpu: gpu).run { e in
            try matmul.encode(e, w, input: input, inputOffset: inputOffset, output: output, outputOffset: outputOffset,
                              rows: rows, path: .row)
        }
    }
}

private let tooShort = MatMulError.badArguments("a buffer is too short for 5 rows of w")
private let notAligned = MatMulError.badArguments("offsets must be multiples of 4")

@Test func buffersOfExactlyTheRightLengthAreAccepted() throws {
    try Fixture().encode(rows: 5)
}

@Test func aShortInputThrows() throws {
    let fixture = try Fixture()
    #expect(throws: tooShort) { try fixture.encode(inputBytes: 5 * 1024 - 4, rows: 5) }
    #expect(throws: tooShort) { try fixture.encode(inputOffset: 4, rows: 5) }
}

@Test func aShortOutputThrows() throws {
    let fixture = try Fixture()
    #expect(throws: tooShort) { try fixture.encode(outputBytes: 5 * 8 - 4, rows: 5) }
    #expect(throws: tooShort) { try fixture.encode(outputOffset: 4, rows: 5) }
}

/// Offsets so large that adding a length to them would overflow.
@Test func hugeOffsetsThrow() throws {
    let fixture = try Fixture()
    let tooShortForOne = MatMulError.badArguments("a buffer is too short for 1 rows of w")
    #expect(throws: tooShortForOne) { try fixture.encode(inputOffset: Int.max - 3) }
    #expect(throws: tooShortForOne) { try fixture.encode(outputOffset: Int.max - 3) }
}

@Test func offsetsThatAreNotMultiplesOfFourThrow() throws {
    let fixture = try Fixture()
    #expect(throws: notAligned) { try fixture.encode(inputBytes: 4096, inputOffset: 2) }
    #expect(throws: notAligned) { try fixture.encode(outputBytes: 4096, outputOffset: 2) }
    #expect(throws: notAligned) { try fixture.encode(inputOffset: -4) }
    #expect(throws: notAligned) { try fixture.encode(outputOffset: -4) }
}

@Test func noRowsThrows() throws {
    let fixture = try Fixture()
    #expect(throws: MatMulError.badArguments("0 rows")) { try fixture.encode(rows: 0) }
}

@Test func overlappingInputAndOutputThrow() throws {
    let fixture = try Fixture()
    let buffer = try fixture.gpu.buffer(bytes: 8192)
    let overlap = MatMulError.badArguments("input and output overlap")
    // The output inside the input, at its start, across its start, and across its end.
    for (input, output) in [(0, 512), (0, 0), (8, 4), (0, 1020)] {
        #expect(throws: overlap, "input at \(input), output at \(output)") {
            try fixture.encode(input: buffer, inputOffset: input, output: buffer, outputOffset: output, rows: 1)
        }
    }
    // Side by side is fine, either way round.
    try fixture.encode(input: buffer, inputOffset: 0, output: buffer, outputOffset: 1024, rows: 1)
    try fixture.encode(input: buffer, inputOffset: 8, output: buffer, outputOffset: 0, rows: 1)
}

/// Which path `nil` stands for, on a GPU with accelerators and without.
@Test(arguments: [
    (1, true, MatMulPath.row), (2, true, .acceleratorFew), (16, true, .acceleratorFew), (17, true, .accelerator),
    (512, true, .accelerator), (1, false, .row), (16, false, .row), (512, false, .row),
])
func theFastestPathByRows(rows: Int, accelerators: Bool, expected: MatMulPath) {
    #expect(MatMul.choose(rows: rows, hasAccelerators: accelerators) == expected)
}

@Test(arguments: [1, 2, 16, 17])
func theFastestPathIsTheChoiceForThisMac(rows: Int) throws {
    let gpu = try GPU()
    #expect(try MatMul(gpu: gpu).fastestPath(rows: rows) == MatMul.choose(rows: rows, hasAccelerators: gpu.hasAccelerators))
}

@Test func unsupportedWeightsThrow() throws {
    let gpu = try GPU()
    #expect(throws: MatMulError.unsupportedType(.f16)) {
        try WeightMatrix(gpu: gpu, file: matrixFile(.f16, inputs: 4, outputs: 2, bytes: .init(repeating: 0, count: 16)), name: "w")
    }
}

/// Stands in front of an encoder and notes the order of dispatches and barriers. Everything else goes straight through.
private final class OrderRecorder: NSObject {
    private let real: any MTLComputeCommandEncoder
    /// "b" for a barrier, "d" for a dispatch.
    private(set) var events = ""

    init(_ real: any MTLComputeCommandEncoder) { self.real = real }

    /// The same object seen as an encoder: Metal's protocol is an Objective-C one, so messages find the methods here.
    var encoder: any MTLComputeCommandEncoder { unsafeBitCast(self, to: (any MTLComputeCommandEncoder).self) }

    override func forwardingTarget(for selector: Selector?) -> Any? { real }

    @objc(dispatchThreadgroups:threadsPerThreadgroup:) func dispatchThreadgroups(_ groups: MTLSize, size: MTLSize) {
        events += "d"
        real.dispatchThreadgroups(groups, threadsPerThreadgroup: size)
    }

    @objc(dispatchThreads:threadsPerThreadgroup:) func dispatchThreads(_ threads: MTLSize, size: MTLSize) {
        events += "d"
        real.dispatchThreads(threads, threadsPerThreadgroup: size)
    }

    @objc(memoryBarrierWithScope:) func barrier(_ scope: MTLBarrierScope) {
        events += "b"
        real.memoryBarrier(scope: scope)
    }
}

/// The accelerator paths convert the activations into a buffer of their own, which the next dispatch reads and the
/// next product writes again. A missing barrier seldom shows in the results, so this looks at what is encoded.
@Test(.enabled(if: (try? GPU().hasAccelerators) ?? false), arguments: [MatMulPath.acceleratorFew, .accelerator])
func theAcceleratorPathsOrderEveryDispatchOnAConcurrentEncoder(path: MatMulPath) throws {
    let fixture = try Fixture()
    let input = try fixture.gpu.buffer(bytes: 20 * 1024)
    let output = try fixture.gpu.buffer(bytes: 20 * 8)
    let queue = try #require(fixture.gpu.device.makeCommandQueue())
    let commands = try #require(queue.makeCommandBuffer())
    let real = try #require(commands.makeComputeCommandEncoder(dispatchType: .concurrent))
    let recorder = OrderRecorder(real)
    defer { real.endEncoding() }
    // Twice: the second product must also wait for the first, which may still be reading the converted activations.
    for _ in 0..<2 {
        try fixture.matmul.encode(recorder.encoder, fixture.w, input: input, inputOffset: 0, output: output,
                                  outputOffset: 0, rows: 20, path: path)
    }
    #expect(recorder.events.contains("d"), "the recording saw the dispatches")
    #expect(recorder.events.hasPrefix("b") && !recorder.events.contains("dd"), "\(recorder.events)")
}
