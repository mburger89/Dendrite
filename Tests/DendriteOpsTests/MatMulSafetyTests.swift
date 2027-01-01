// What the accelerator paths take for granted, and what `prepare` promises.
import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

private let haveAccelerators = (try? GPU().hasAccelerators) ?? false

/// The layout the few-row kernel assumes, written out here on its own.
private let assumed: [[MatMulAcceleratorFew.Element]] = (0..<32).map { lane in
    let column = 4 * (lane % 4), output = lane / 4
    var held: [MatMulAcceleratorFew.Element] = []
    for j in 0..<8 {
        for nq in 0..<2 {
            for e in 0..<4 {
                held.append(.init(valid: true, input: 16 * j + column + e, output: output + 8 * nq))
            }
        }
    }
    return held
}

/// One table wrong in each way that matters.
private let wrongTables: [[[MatMulAcceleratorFew.Element]]] = {
    var swapped = assumed
    swapped[3].swapAt(0, 1)
    var invalid = assumed
    invalid[31][63] = .init(valid: false, input: 0, output: 0)
    var twice = assumed  // Two lanes hold the same elements, so others are held by none.
    twice[1] = twice[0]
    var extra = assumed
    extra[0].append(.init(valid: true, input: 0, output: 0))
    return [swapped, invalid, twice, extra, Array(assumed.dropLast()), []]
}()

@Test func theAssumedLayoutIsAccepted() {
    #expect(MatMulAcceleratorFew.matches(assumed))
}

@Test(arguments: wrongTables.indices)
func aWrongLayoutIsRejected(table: Int) {
    #expect(!MatMulAcceleratorFew.matches(wrongTables[table]))
}

/// A matrix of 256 inputs and 3 outputs, and one product of `rows` rows with it.
private func product(_ matmul: MatMul, _ gpu: GPU, rows: Int, path: MatMulPath?) throws -> [Float] {
    var random = Random(17)
    let file = try matrixFile(.iq4_XS, inputs: 256, outputs: 3, bytes: randomBytes(.iq4_XS, elements: 768, using: &random))
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w", storage: .copied)
    let x = (0..<rows * 256).map { _ in Float.random(in: -1...1, using: &random) }
    let input = try x.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let output = try gpu.buffer(bytes: rows * 3 * 4)
    _ = try CommandStream(gpu: gpu).run { e in
        try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows, path: path)
    }
    return floats(output, count: rows * 3)
}

@Test(.enabled(if: haveAccelerators))
func thisGPULaysTheTensorOutAsAssumed() throws {
    let gpu = try GPU()
    #expect(MatMulAcceleratorFew.matches(try MatMulAcceleratorFew.readLayout(gpu)))
    #expect(MatMulAcceleratorFew.matches(try MatMulAcceleratorFew.readLayout(gpu, kernel: "matmul_few_layout_bf16")))
    #expect(try MatMul(gpu: gpu).fastestPath(rows: 5) == .acceleratorFew)
}

/// Asked while a model is being made, when the GPU collects the model's buffers for its residency set.
@Test(.enabled(if: haveAccelerators))
func theLayoutProbeIsNotTakenForAModelsBuffer() throws {
    let gpu = try GPU()
    gpu.startCollecting()
    _ = try MatMulAcceleratorFew.readLayout(gpu)
    #expect(gpu.stopCollecting().isEmpty)
}

/// On a GPU with another layout the few-row kernel would be wrong, so the many-row path takes its rows.
@Test(.enabled(if: haveAccelerators))
func anotherLayoutFallsBackToTheManyRowPath() throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu) { _ in wrongTables[0] }
    for rows in [2, 8, 9, 16] { #expect(matmul.fastestPath(rows: rows) == .accelerator) }
    #expect(matmul.fastestPath(rows: 1) == .row)
    #expect(try product(matmul, gpu, rows: 5, path: nil) == product(matmul, gpu, rows: 5, path: .accelerator))
    #expect(throws: MatMulError.unexpectedLayout) { try product(matmul, gpu, rows: 5, path: .acceleratorFew) }
}

@Test func pipelinesAKernelCannotUseAreRefused() throws {
    try MatMulRow.checkPipeline(simdWidth: 32, mostThreads: 256, threads: 256)
    #expect(throws: GPUError.self) { try MatMulRow.checkPipeline(simdWidth: 16, mostThreads: 256, threads: 256) }
    #expect(throws: GPUError.self) { try MatMulRow.checkPipeline(simdWidth: 32, mostThreads: 224, threads: 256) }
}

/// Eight simdgroups are 256 threads. Where a chip or compiler allows the kernel fewer, the split of the older
/// formats serves, which needs 96.
@Test func aRowSplitThePipelineCannotHoldFallsBackToThree() {
    #expect(MatMulRow.simdgroups(8, mostThreads: 256) == 8)
    #expect(MatMulRow.simdgroups(8, mostThreads: 224) == 3)
    #expect(MatMulRow.simdgroups(2, mostThreads: 96) == 2)
}

/// Several simdgroups add up one BF16 product in many steps over the inputs. Without order between the steps some
/// sums could be wrong, differently from run to run, which one run would not show.
@Test(.enabled(if: haveAccelerators), arguments: [17, 64, 512])
func aRepeatedBF16ProductIsTheSameEveryTime(rows: Int) throws {
    let gpu = try GPU()
    let inputs = 2048, outputs = 96
    var random = Random(31)
    let file = try matrixFile(.bf16, inputs: inputs, outputs: outputs,
                              bytes: randomBytes(.bf16, elements: inputs * outputs, using: &random))
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w")
    let input = try floatBuffer(gpu, (0..<rows * inputs).map { _ in Float.random(in: -1...1, using: &random) })
    let output = try gpu.buffer(bytes: rows * outputs * 4)
    let matmul = try MatMul(gpu: gpu), stream = try CommandStream(gpu: gpu)
    var first: [UInt32] = [], different = 0
    for _ in 0..<100 {
        memset(output.contents(), 0, output.length)
        _ = try stream.run { e in
            try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows,
                              path: .accelerator)
        }
        let bits = floats(output, count: rows * outputs).map(\.bitPattern)
        if first.isEmpty { first = bits } else if bits != first { different += 1 }
    }
    #expect(different == 0, "\(different) of 99 repeats differ from the first")
}

/// IQ4_XS, F32 and the width of the 27B model keep the split that was measured for them, and so does Q6_K at 2560,
/// where another one gained too little.
@Test func theRowSplitOfIQ4F32AndOf5120StaysThree() {
    for type in [TensorType.iq4_XS, .f32] {
        for inputs in [2560, 4096, 5120, 9216, 17408] { #expect(MatMulRow.simdgroups(type, inputs: inputs) == 3) }
    }
    for type in [TensorType.q4_K, .q5_K, .q6_K, .q8_0, .bf16] { #expect(MatMulRow.simdgroups(type, inputs: 5120) == 3) }
    #expect(MatMulRow.simdgroups(.q6_K, inputs: 2560) == 3)
}

/// After `prepare`, no step of up to that many rows makes a pipeline or a buffer.
@Test(arguments: [1, 16, 17, 300])
func nothingIsMadeAfterPreparing(maxRows: Int) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    var random = Random(19)
    // Every type, and widths on and off a whole share of the row kernel, the wider one last.
    let shapes: [(TensorType, Int)] = [(.iq4_XS, 256), (.q5_K, 768), (.q6_K, 1024), (.q4_K, 2560), (.q8_0, 288),
                                       (.bf16, 100), (.f32, 100), (.q8_0, 4096), (.iq4_XS, 5120)]
    let weights = try shapes.map { type, inputs in
        let file = try matrixFile(type, inputs: inputs, outputs: 3,
                                  bytes: randomBytes(type, elements: inputs * 3, using: &random))
        return try WeightMatrix(gpu: gpu, file: file, name: "w", storage: .copied)
    }
    #expect(matmul.made == 0)
    try matmul.prepare(weights, maxRows: maxRows)
    let prepared = matmul.made
    #expect(prepared > 0)
    let input = try gpu.buffer(bytes: maxRows * 5120 * 4), output = try gpu.buffer(bytes: maxRows * 3 * 4)
    for rows in [1, 2, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, maxRows] where rows <= maxRows {
        for w in weights {
            _ = try CommandStream(gpu: gpu).run { e in
                try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows, path: nil)
            }
        }
    }
    #expect(matmul.made == prepared, "made while encoding")
}

/// A BF16 value goes beyond a half's range, which ends at 65504, and the accelerator paths work in halves. BF16 weights
/// therefore go into the matrix unit as they are: nothing becomes infinity and the result stays exact.
@Test(arguments: [MatMulPath.row, .acceleratorFew, .accelerator])
func bf16WeightsBeyondAHalfsRangeStayExact(path: MatMulPath) throws {
    let gpu = try GPU()
    guard gpu.hasAccelerators || !path.needsAccelerators else { return }
    let inputs = 512, outputs = 33
    var random = Random(29)
    let weights: [Float] = (0..<inputs * outputs).map { _ in Float.random(in: -1...1, using: &random) * 1e30 }
    var bytes: [UInt8] = []
    for w in weights {
        bytes += [UInt8(truncatingIfNeeded: w.bitPattern >> 16), UInt8(truncatingIfNeeded: w.bitPattern >> 24)]
    }
    // And the largest and smallest there are, in the first output.
    bytes.replaceSubrange(0..<8, with: [0x7f, 0x7f, 0x7f, 0xff, 0x80, 0x47, 0x01, 0x00])
    let file = try matrixFile(.bf16, inputs: inputs, outputs: outputs, bytes: bytes)
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w")
    for rows in [1, 5, 12, 40] {
        var x: [Float] = (0..<rows * inputs).map { _ in Float.random(in: -1...1, using: &random) }
        // The largest values meet nothing, so that no sum leaves a float.
        for row in 0..<rows { x[row * inputs] = 0; x[row * inputs + 1] = 0 }
        let input = try floatBuffer(gpu, x), output = try gpu.buffer(bytes: rows * outputs * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            try MatMul(gpu: gpu).encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows, path: path)
        }
        let y = floats(output, count: rows * outputs)
        let infinite = y.filter { !$0.isFinite }.count
        #expect(infinite == 0, "\(rows) rows")
        let error = worstRowError(y, multiply(unpack(.bf16, bytes), inputs: inputs, x, rows: rows), outputs: outputs)
        #expect(error <= 1e-3, "\(rows) rows: \(error)")
    }
}

/// Every weight at Q8_0's smallest byte, -128, with a subnormal scale and with a large one.
@Test(arguments: [UInt16(0x0001), 0x00c6, 0x3c00])
func q8SmallestByteAndScales(scale: UInt16) throws {
    let gpu = try GPU()
    let inputs = 288, outputs = 33
    let block = [UInt8(scale & 255), UInt8(scale >> 8)] + [UInt8](repeating: 0x80, count: 32)
    let bytes = Array([[UInt8]](repeating: block, count: inputs / 32 * outputs).joined())
    let file = try matrixFile(.q8_0, inputs: inputs, outputs: outputs, bytes: bytes)
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w")
    var random = Random(31)
    for path in testedPaths {
        for rows in [1, 5, 40] {
            let x: [Float] = (0..<rows * inputs).map { _ in Float.random(in: 0...1, using: &random) }
            let input = try floatBuffer(gpu, x), output = try gpu.buffer(bytes: rows * outputs * 4)
            _ = try CommandStream(gpu: gpu).run { e in
                try MatMul(gpu: gpu).encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows, path: path)
            }
            let error = worstRowError(floats(output, count: rows * outputs),
                                      multiply(unpack(.q8_0, bytes), inputs: inputs, x, rows: rows), outputs: outputs)
            #expect(error <= 1e-3, "\(path.rawValue), \(rows) rows: \(error)")
        }
    }
}
