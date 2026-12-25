// The same product many times over must give the same bits. A kernel with a race between its threads can pass
// the comparison with the reference by luck: only some values are wrong, and others on every run.
//
// Seen on an M6: one `matmul2d` shared by several simdgroups (`execution_simdgroups<N>`), whose sums are stored
// without a `threadgroup_barrier` before the store.
import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

/// The row path does one row after another, so many rows of it are the one-row product again: fewer repeats do.
private func repeats(_ path: MatMulPath, rows: Int) -> Int { path == .row && rows > 17 ? 4 : 40 }

/// Multiplies `repeats` times in one command buffer, each product into its own part of one buffer, and counts the
/// values that differ in any bit from the first product's.
private func differences(_ matmul: MatMul, _ gpu: GPU, _ w: WeightMatrix, _ activations: [Float], rows: Int,
                         path: MatMulPath) throws -> Int {
    let repeats = repeats(path, rows: rows)
    let input = try activations.withUnsafeBytes { try gpu.buffer(copying: UnsafeRawBufferPointer(rebasing: $0[0..<rows * w.inputs * 4])) }
    let count = rows * w.outputs
    let output = try gpu.buffer(bytes: repeats * count * 4)
    _ = try CommandStream(gpu: gpu).run { e in
        for i in 0..<repeats {
            try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: i * count * 4,
                              rows: rows, path: path)
        }
    }
    let y = output.contents().bindMemory(to: UInt32.self, capacity: repeats * count)
    var different = 0
    for i in 1..<repeats where memcmp(y, y + i * count, count * 4) != 0 {
        for j in 0..<count where y[j] != y[i * count + j] { different += 1 }
    }
    return different
}

private func checkRepeats(_ type: TensorType, activations: [Float], inputs: Int, label: String) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    // Wide enough for many threadgroups to run side by side, small enough for the whole test to take seconds.
    let outputs = 512
    var random = Random(UInt64(type.rawValue) + 11)
    let file = try matrixFile(type, inputs: inputs, outputs: outputs,
                              bytes: randomBytes(type, elements: inputs * outputs, using: &random))
    let w = try WeightMatrix(gpu: gpu, file: file, name: "w", storage: .copied)
    for path in testedPaths {
        for rows in [1, 5, 17, 512] {
            let different = try differences(matmul, gpu, w, activations, rows: rows, path: path)
            #expect(different == 0, "\(label), \(type), \(path.rawValue), \(rows) rows: \(different) values changed between runs")
        }
    }
}

@Test(arguments: [TensorType.iq4_XS, .q5_K, .q6_K, .f32])
func repeatedProductsGiveTheSameBits(type: TensorType) throws {
    var random = Random(13)
    let x = (0..<512 * 5120).map { _ in Float.random(in: -1...1, using: &random) }
    try checkRepeats(type, activations: x, inputs: 5120, label: "random activations")
}

/// With activations captured from the model, if `DENDRITE_CAPTURES` names a folder of them
/// (`dendrite-check capture`): their large outliers make a lost part of a sum easier to see.
@Test(.enabled(if: captures != nil), arguments: [TensorType.iq4_XS, .q5_K, .q6_K, .f32])
func repeatedProductsOfCapturedActivationsGiveTheSameBits(type: TensorType) throws {
    let data = try #require(FileManager.default.contents(atPath: (captures ?? "") + "/c512/0.attn_norm.f32"))
    let x = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    try checkRepeats(type, activations: x, inputs: x.count / 512, label: "captured activations")
}

private let captures = ProcessInfo.processInfo.environment["DENDRITE_CAPTURES"]
