// Multiplies that are asked to take activations beyond a half's range, which ends at 65504.
import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

private let haveAccelerators = (try? GPU().hasAccelerators) ?? false
private let acceleratorPaths: [MatMulPath] = [.acceleratorFew, .accelerator]
/// Every format the two accelerator paths take.
private let formats: [TensorType] = [.q4_K, .q6_K, .q5_K, .q8_0, .iq4_XS, .bf16, .f32]
/// The limit MatMulTests uses for ordinary rows: ‖ours − reference‖ / ‖reference‖, row by row.
private let limit = 1e-3

/// One matrix, random in the given format, and its reference.
private struct Product {
    let gpu: GPU
    let matmul: MatMul
    let w: WeightMatrix
    let weights: [Float]

    init(_ type: TensorType, inputs: Int = 768, outputs: Int = 49, seed: UInt64 = 41, bytes: [UInt8]? = nil) throws {
        gpu = try GPU()
        matmul = try MatMul(gpu: gpu)
        var random = Random(seed)
        let bytes = bytes ?? randomBytes(type, elements: inputs * outputs, using: &random)
        let file = try matrixFile(type, inputs: inputs, outputs: outputs, bytes: bytes)
        w = try WeightMatrix(gpu: gpu, file: file, name: "w")
        weights = unpack(type, bytes)
    }

    func run(_ x: [Float], path: MatMulPath?, large: Bool) throws -> [Float] {
        let rows = x.count / w.inputs
        let input = try floatBuffer(gpu, x), output = try gpu.buffer(bytes: rows * w.outputs * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows,
                              path: path, largeInputs: large)
        }
        return floats(output, count: rows * w.outputs)
    }

    func reference(_ x: [Float]) -> [Float] {
        multiply(weights, inputs: w.inputs, x, rows: x.count / w.inputs)
    }
}

/// Activations up to 500 in either direction.
private func ordinary(rows: Int, inputs: Int, seed: UInt64 = 7) -> [Float] {
    var random = Random(seed)
    return (0..<rows * inputs).map { _ in Float.random(in: -500...500, using: &random) }
}

private func rowOf(_ values: [Float], _ row: Int, width: Int) -> [Float] {
    Array(values[row * width..<(row + 1) * width])
}

private func expectClose(_ ours: [Float], _ reference: [Float], outputs: Int, _ label: String) {
    let finite = ours.allSatisfy { $0.isFinite }
    #expect(finite, "\(label): not finite")
    let error = worstRowError(ours, reference, outputs: outputs)
    #expect(error <= limit, "\(label): \(error)")
}

@Test(arguments: formats)
func rowsWithLargeValuesMatchTheReference(type: TensorType) throws {
    let product = try Product(type)
    for rows in [2, 8, 16, 17, 64] {
        var x = ordinary(rows: rows, inputs: 768)
        for row in 0..<rows where row % 3 != 2 {
            x[row * 768 + (37 * row + 5) % 768] = row % 3 == 0 ? 1.5e7 : 2.3e5
        }
        let reference = product.reference(x)
        for path in testedPaths {
            expectClose(try product.run(x, path: path, large: true), reference, outputs: 49,
                        "\(type), \(path.rawValue), \(rows) rows")
            // Without the flag these rows are lost where the activations become halves.
            if path.needsAccelerators {
                let lost = try !rowOf(product.run(x, path: path, large: false), 0, width: 49).contains { $0.isFinite }
                #expect(lost, "\(type), \(path.rawValue), \(rows) rows, without the flag")
            }
        }
    }
}

/// A row need not fill a step of the few-row kernel or the row's share of the threads that look through it.
@Test(arguments: [(TensorType.f32, 4), (.f32, 300), (.bf16, 100), (.q8_0, 288), (.q6_K, 17408), (.q4_K, 12288)])
func rowsOfAnyWidthWithLargeValuesMatch(type: TensorType, inputs: Int) throws {
    let product = try Product(type, inputs: inputs, outputs: 17)
    for rows in [3, 33] {
        var x = ordinary(rows: rows, inputs: inputs)
        x[inputs - 1] = -1.5e7  // The last input of the first row.
        x[rows * inputs - 1] = 2.3e5
        let reference = product.reference(x)
        for path in testedPaths {
            expectClose(try product.run(x, path: path, large: true), reference, outputs: 17,
                        "\(type) K=\(inputs), \(path.rawValue), \(rows) rows")
        }
    }
}

@Test(.enabled(if: haveAccelerators), arguments: formats)
func ordinaryRowsAreTheSameBitsWithAndWithoutTheFlag(type: TensorType) throws {
    let product = try Product(type)
    for rows in [2, 8, 16, 17, 64] {
        var x = ordinary(rows: rows, inputs: 768)
        x[3] = 32768
        if rows > 4 {
            x[2 * 768 + 100] = -32768
            x[1 * 768 + 9] = 1.5e7
            x[(rows - 1) * 768] = -2.3e5
        }
        let large = rows > 4 ? [1, rows - 1] : []
        for path in acceleratorPaths {
            let plain = try product.run(x, path: path, large: false)
            let flagged = try product.run(x, path: path, large: true)
            for row in 0..<rows where !large.contains(row) {
                #expect(rowOf(plain, row, width: 49).map(\.bitPattern) == rowOf(flagged, row, width: 49).map(\.bitPattern),
                        "\(type), \(path.rawValue), \(rows) rows, row \(row)")
            }
        }
    }
}

/// Scaling by a power of two hardly shows in a result, so this makes it show: the large value meets weights of zero,
/// and the others are so small that half of one is rounded in another way.
@Test(.enabled(if: haveAccelerators), arguments: acceleratorPaths, [2, 9, 17])
func aRowOfExactly32768IsNotScaled(path: MatMulPath, rows: Int) throws {
    let inputs = 256, outputs = 17
    var random = Random(43)
    var weights = (0..<inputs * outputs).map { _ in Float.random(in: -1...1, using: &random) }
    for output in 0..<outputs { weights[output * inputs] = 0 }
    let product = try Product(.f32, inputs: inputs, outputs: outputs,
                              bytes: weights.withUnsafeBytes { Array($0) })
    var x = (0..<rows * inputs).map { _ in Float.random(in: -1e-6...1e-6, using: &random) }
    for (value, scaled) in [(Float(32768), false), (-32768, false), (Float(32768).nextUp, true)] {
        for row in 0..<rows { x[row * inputs] = value }
        let plain = try product.run(x, path: path, large: false).map(\.bitPattern)
        let flagged = try product.run(x, path: path, large: true).map(\.bitPattern)
        #expect((plain != flagged) == scaled, "\(value), \(path.rawValue), \(rows) rows")
    }
}

/// Rows at the start, at the end and in a last tile that is not full, with negative large values among them.
@Test(.enabled(if: haveAccelerators), arguments: [TensorType.q4_K, .q6_K], [17, 33, 65, 129, 300])
func largeRowsAtTheEndsOfTheTiles(type: TensorType, rows: Int) throws {
    let product = try Product(type)
    var x = ordinary(rows: rows, inputs: 768)
    x[0] = -1.5e7
    x[(rows - 1) * 768 + 767] = -2.3e5
    x[(rows - 2) * 768 + 400] = 1.5e7
    for i in 0..<768 { x[(rows / 2) * 768 + i] = -abs(x[(rows / 2) * 768 + i]) * 1000 }
    let reference = product.reference(x)
    for path in acceleratorPaths {
        expectClose(try product.run(x, path: path, large: true), reference, outputs: 49, "\(type), \(path.rawValue)")
    }
}

@Test(arguments: formats, [6, 9, 16, 33])
func aNaNOrAnInfinityStaysNotFinite(type: TensorType, rows: Int) throws {
    let product = try Product(type)
    var x = ordinary(rows: rows, inputs: 768)
    let bad: [Int: [(Int, Float)]] = [
        0: [(300, .nan)], 1: [(0, .infinity)], rows - 3: [(767, -.infinity)],
        rows - 2: [(5, .nan), (6, 1.5e7)], rows - 1: [(5, .infinity), (6, -1.5e7)],
    ]
    let reference = product.reference(x)
    for (row, values) in bad {
        for (column, value) in values { x[row * 768 + column] = value }
    }
    for path in testedPaths {
        let y = try product.run(x, path: path, large: true)
        for row in 0..<rows {
            if bad[row] != nil {
                let numbers = rowOf(y, row, width: 49).filter(\.isFinite)
                #expect(numbers.isEmpty, "\(type), \(path.rawValue), row \(row): \(numbers.prefix(3))")
            } else {
                expectClose(rowOf(y, row, width: 49), rowOf(reference, row, width: 49), outputs: 49,
                            "\(type), \(path.rawValue), row \(row)")
            }
        }
    }
}

/// The matrices of one of each format, and a wide one.
private func everyFormat(_ gpu: GPU) throws -> [WeightMatrix] {
    var random = Random(19)
    let shapes: [(TensorType, Int)] = formats.map { ($0, 768) } + [(.q8_0, 4096)]
    return try shapes.map { type, inputs in
        let file = try matrixFile(type, inputs: inputs, outputs: 3,
                                  bytes: randomBytes(type, elements: inputs * 3, using: &random))
        return try WeightMatrix(gpu: gpu, file: file, name: "w", storage: .copied)
    }
}

@Test(arguments: [1, 16, 17, 300])
func nothingIsMadeAfterPreparingForLargeInputs(maxRows: Int) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    let weights = try everyFormat(gpu)
    try matmul.prepare(weights, maxRows: maxRows, largeInputs: true)
    let prepared = matmul.made
    let input = try gpu.buffer(bytes: maxRows * 4096 * 4), output = try gpu.buffer(bytes: maxRows * 3 * 4)
    for rows in [1, 2, 8, 16, 17, 33, 65, 129, maxRows] where rows <= maxRows {
        for w in weights {
            for large in [true, false] {
                _ = try CommandStream(gpu: gpu).run { e in
                    try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows,
                                      path: nil, largeInputs: large)
                }
            }
        }
    }
    #expect(matmul.made == prepared, "made while encoding")
}

/// Without the flag nothing of the large inputs is made: the same number of kernels, pipelines and buffers as before
/// there was one, counted then on a chip with accelerators.
@Test(.enabled(if: haveAccelerators), arguments: [(1, 8), (16, 25), (17, 36), (300, 57)])
func preparingWithoutTheFlagMakesWhatItDid(maxRows: Int, expected: Int) throws {
    let gpu = try GPU()
    let weights = try everyFormat(gpu)
    // The first few-row kernel of a process also asks the GPU how it lays out a tensor, with two pipelines of its own.
    _ = try MatMul(gpu: gpu).fastestPath(rows: 2)
    let plain = try MatMul(gpu: gpu)
    try plain.prepare(weights, maxRows: maxRows)
    #expect(plain.made == expected)
    let large = try MatMul(gpu: gpu)
    try large.prepare(weights, maxRows: maxRows, largeInputs: true)
    #expect(large.made > plain.made || maxRows == 1)
    #expect(large.ownBuffers.count == plain.ownBuffers.count + (maxRows > 16 ? 1 : 0))
}

@Test(.enabled(if: haveAccelerators), arguments: acceleratorPaths, [MTLDispatchType.serial, .concurrent])
func twoProductsInOneEncoderKeepTheirOwnScales(path: MatMulPath, dispatch: MTLDispatchType) throws {
    let first = try Product(.q6_K, seed: 1), second = try Product(.q4_K, seed: 2)
    let gpu = first.gpu, matmul = first.matmul
    for (firstRows, secondRows) in [(12, 12), (40, 40), (40, 7)] {
        var a = ordinary(rows: firstRows, inputs: 768, seed: 1), b = ordinary(rows: secondRows, inputs: 768, seed: 2)
        a[0] = 1.5e7
        a[5 * 768 + 1] = 2.3e5
        b[2 * 768 + 2] = -1.5e7
        b[(secondRows - 1) * 768] = 3.1e8
        let inputs = [try floatBuffer(gpu, a), try floatBuffer(gpu, b)]
        let outputs = [try gpu.buffer(bytes: firstRows * 49 * 4), try gpu.buffer(bytes: secondRows * 49 * 4)]
        let queue = try #require(gpu.device.makeCommandQueue())
        let commands = try #require(queue.makeCommandBuffer())
        let e = try #require(commands.makeComputeCommandEncoder(dispatchType: dispatch))
        for (i, w, rows) in [(0, first.w, firstRows), (1, second.w, secondRows)] {
            try matmul.encode(e, w, input: inputs[i], inputOffset: 0, output: outputs[i], outputOffset: 0, rows: rows,
                              path: path, largeInputs: true)
        }
        e.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        #expect(commands.status == .completed)
        expectClose(floats(outputs[0], count: firstRows * 49), first.reference(a), outputs: 49, "first, \(firstRows) rows")
        expectClose(floats(outputs[1], count: secondRows * 49), second.reference(b), outputs: 49,
                    "second, \(secondRows) rows")
    }
}

/// Prepared for fewer rows than are encoded: the buffers for the halves and the exponents are made and then grow while
/// the encoder already holds the ones before them.
@Test(.enabled(if: haveAccelerators))
func theBuffersGrowInsideAnEncoder() throws {
    let product = try Product(.q6_K)
    let gpu = product.gpu
    try product.matmul.prepare([product.w], maxRows: 8, largeInputs: true)
    var rows: [[Float]] = [ordinary(rows: 20, inputs: 768, seed: 3), ordinary(rows: 300, inputs: 768, seed: 4)]
    rows[0][5] = 1.5e7
    rows[1][299 * 768] = -2.3e5
    let inputs = try rows.map { try floatBuffer(gpu, $0) }
    let outputs = try rows.map { try gpu.buffer(bytes: $0.count / 768 * 49 * 4) }
    let queue = try #require(gpu.device.makeCommandQueue())
    let commands = try #require(queue.makeCommandBuffer())
    let e = try #require(commands.makeComputeCommandEncoder(dispatchType: .concurrent))
    let before = product.matmul.ownBuffers.map(\.length)
    for i in 0..<2 {
        try product.matmul.encode(e, product.w, input: inputs[i], inputOffset: 0, output: outputs[i], outputOffset: 0,
                                  rows: rows[i].count / 768, path: .accelerator, largeInputs: true)
    }
    e.endEncoding()
    #expect(product.matmul.ownBuffers.map(\.length) != before, "nothing grew")
    commands.commit()
    commands.waitUntilCompleted()
    #expect(commands.status == .completed)
    for i in 0..<2 {
        expectClose(floats(outputs[i], count: outputs[i].length / 4), product.reference(rows[i]), outputs: 49,
                    "\(rows[i].count / 768) rows")
    }
}

/// Stands in front of an encoder and notes the order of dispatches and barriers. Everything else goes straight through.
private final class LargeOrderRecorder: NSObject {
    private let real: any MTLComputeCommandEncoder
    /// "b" for a barrier, "d" for a dispatch.
    private(set) var events = ""

    init(_ real: any MTLComputeCommandEncoder) { self.real = real }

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

@Test(.enabled(if: haveAccelerators), arguments: acceleratorPaths)
func everyDispatchOfALargeProductIsOrderedOnAConcurrentEncoder(path: MatMulPath) throws {
    let product = try Product(.q4_K)
    let input = try floatBuffer(product.gpu, ordinary(rows: 20, inputs: 768))
    let output = try product.gpu.buffer(bytes: 20 * 49 * 4)
    let queue = try #require(product.gpu.device.makeCommandQueue())
    let commands = try #require(queue.makeCommandBuffer())
    let real = try #require(commands.makeComputeCommandEncoder(dispatchType: .concurrent))
    let recorder = LargeOrderRecorder(real)
    defer { real.endEncoding() }
    for _ in 0..<2 {
        try product.matmul.encode(recorder.encoder, product.w, input: input, inputOffset: 0, output: output,
                                  outputOffset: 0, rows: 20, path: path, largeInputs: true)
    }
    #expect(recorder.events.hasPrefix("b") && !recorder.events.contains("dd"), "\(recorder.events)")
    // More than the two dispatches of a plain product, each time.
    #expect(recorder.events.filter { $0 == "d" }.count >= 2 * 3, "\(recorder.events)")
}

/// The largest values a float holds: the scale and its inverse stay ordinary numbers, and a result beyond a float is
/// infinity.
@Test(arguments: [2, 9, 17])
func valuesNearTheEndOfAFloat(rows: Int) throws {
    let inputs = 256, outputs = 8
    var random = Random(47)
    var weights = (0..<inputs * outputs).map { _ in Float.random(in: -1...1, using: &random) }
    for output in 0..<outputs {
        weights[output * inputs] = output < 4 ? 0.5 : 2
        weights[output * inputs + 1] = output % 2 == 0 ? 0.25 : -0.25
    }
    let product = try Product(.f32, inputs: inputs, outputs: outputs, bytes: weights.withUnsafeBytes { Array($0) })
    var x = ordinary(rows: rows, inputs: inputs)
    for row in 0..<rows {
        x[row * inputs] = row % 2 == 0 ? 3e38 : -3e38
        x[row * inputs + 1] = .greatestFiniteMagnitude / 8
    }
    let reference = product.reference(x)
    for path in testedPaths {
        let y = try product.run(x, path: path, large: true)
        for i in y.indices {
            if reference[i].isFinite {
                let close = abs(y[i] - reference[i]) <= abs(reference[i]) * Float(limit)
                #expect(close, "\(path.rawValue), \(rows) rows, at \(i): \(y[i]) for \(reference[i])")
            } else {
                #expect(y[i] == reference[i], "\(path.rawValue), \(rows) rows, at \(i): \(y[i]) for \(reference[i])")
            }
        }
    }
}
