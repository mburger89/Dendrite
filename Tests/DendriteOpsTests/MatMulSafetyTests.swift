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
    #expect(try MatMul(gpu: gpu).fastestPath(rows: 5) == .acceleratorFew)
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

/// After `prepare`, no step of up to that many rows makes a pipeline or a buffer.
@Test(arguments: [1, 16, 17, 300])
func nothingIsMadeAfterPreparing(maxRows: Int) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    var random = Random(19)
    // Every type, and widths on and off a whole share of the row kernel, the wider one last.
    let shapes: [(TensorType, Int)] = [(.iq4_XS, 256), (.q5_K, 768), (.q6_K, 1024), (.f32, 100), (.iq4_XS, 5120)]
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
