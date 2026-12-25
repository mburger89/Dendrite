import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

/// The folder `dendrite-check capture` filled, with what llama.cpp computed inside the model.
private let capturePath = ProcessInfo.processInfo.environment["DENDRITE_CAPTURES"]

/// (the activations that go in, the matrix, what llama.cpp got out)
private let products = [
    ("0.attn_norm", "blk.0.attn_qkv", "0.qkv"), ("0.attn_norm", "blk.0.attn_gate", "0.z"),
    ("0.attn_norm", "blk.0.ssm_alpha", "0.alpha"), ("0.norm_gated", "blk.0.ssm_out", "0.attn_out"),
    ("0.post_norm", "blk.0.ffn_up", "0.ffn_up"), ("0.ffn_swiglu", "blk.0.ffn_down", "0.ffn_out"),
    ("3.attn_norm", "blk.3.attn_q", "3.qg"), ("3.attn_norm", "blk.3.attn_v", "3.v"),
    ("3.gated", "blk.3.attn_output", "3.attn_out"), ("64.ffn_swiglu", "blk.64.ffn_down", "64.ffn_out"),
    ("output.norm", "output", "output.logits"),
]

private func values(_ folder: URL, _ name: String, count: Int) throws -> [Float] {
    let data = try Data(contentsOf: folder.appending(path: "\(name).f32"))
    return data.withUnsafeBytes { raw in (0..<min(count, raw.count / 4)).map { raw.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) } }
}

/// Real activations, which have outliers that random ones lack. Each path is held to float arithmetic (in doubles,
/// over the first 2048 outputs), row by row, and llama.cpp's distance from it is printed beside ours. Each number is
/// the worst row's.
@Test(.enabled(if: modelPath != nil && capturePath != nil), arguments: ["c1", "c5", "c512"])
func realActivationsMatchFloatArithmetic(step: String) throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu)
    let model = try GGUFFile(url: URL(fileURLWithPath: modelPath ?? ""))
    let folder = URL(fileURLWithPath: capturePath ?? "").appending(path: step)
    let rows = step == "c1" ? 1 : step == "c5" ? 5 : 512
    for (inputName, matrix, outputName) in products {
        try autoreleasepool {
            let info = try model.tensor(matrix + ".weight")
            let inputs = info.shape[0], outputs = info.shape[1], compared = min(outputs, 2048)
            let x = try values(folder, inputName, count: rows * inputs)
            try #require(x.count == rows * inputs, "\(inputName) has the wrong size")
            let theirs = try values(folder, outputName, count: rows * outputs)
            // At 512 rows llama.cpp kept the scores of every 16th row only; its rows are compared with those.
            let apart = rows / (theirs.count / outputs)
            let w = try WeightMatrix(gpu: gpu, file: model, name: info.name)
            let bytes = model.withBytes(of: info) { Array($0.prefix(inputs / info.type.blockElements * info.type.blockBytes * compared)) }
            let reference = multiply(unpack(info.type, bytes), inputs: inputs, x, rows: rows)
            let input = try x.withUnsafeBytes { try gpu.buffer(copying: $0) }
            let output = try gpu.buffer(bytes: rows * outputs * 4)
            for path in testedPaths {
                _ = try CommandStream(gpu: gpu).run { e in
                    try matmul.encode(e, w, input: input, inputOffset: 0, output: output, outputOffset: 0, rows: rows, path: path)
                }
                let y = output.contents().bindMemory(to: Float.self, capacity: rows * outputs)
                let ours = (0..<rows).flatMap { row in (0..<compared).map { y[row * outputs + $0] } }
                let llama = (0..<rows / apart).flatMap { row in (0..<compared).map { theirs[row * outputs + $0] } }
                let beside = (0..<rows / apart).flatMap { row in
                    let first = (row * apart + apart - 1) * compared
                    return Array(reference[first..<first + compared])
                }
                let error = worstRowError(ours, reference, outputs: compared)
                print("\(step) \(matrix) \(path.rawValue): \(error) from float arithmetic, "
                      + "llama.cpp \(worstRowError(llama, beside, outputs: compared)) from it")
                #expect(error <= 1e-3, "\(matrix), \(path.rawValue)")
            }
        }
    }
}
