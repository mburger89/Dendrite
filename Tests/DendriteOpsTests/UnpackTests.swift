import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

private let unpackKernel = """
kernel void unpack_iq4(device const dnr_iq4_block *blocks [[buffer(0)]], device float *out [[buffer(1)]],
                       uint id [[thread_position_in_grid]]) {
    thread float w[256];
    dnr_iq4_unpack(blocks[id], w);
    for (uint i = 0; i < 256; i++) out[256 * id + i] = w[i];
}
kernel void unpack_q5(device const dnr_q5_block *blocks [[buffer(0)]], device float *out [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    thread float w[256];
    dnr_q5_unpack(blocks[id], w);
    for (uint i = 0; i < 256; i++) out[256 * id + i] = w[i];
}
kernel void unpack_q6(device const dnr_q6_block *blocks [[buffer(0)]], device float *out [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    thread float w[256];
    dnr_q6_unpack(blocks[id], w);
    for (uint i = 0; i < 256; i++) out[256 * id + i] = w[i];
}
kernel void unpack_q4(device const dnr_q4_block *blocks [[buffer(0)]], device float *out [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    thread float w[256];
    dnr_q4_unpack(blocks[id], w);
    for (uint i = 0; i < 256; i++) out[256 * id + i] = w[i];
}
kernel void unpack_q8(device const dnr_q8_block *blocks [[buffer(0)]], device float *out [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    thread float w[32];
    dnr_q8_unpack(blocks[id], w);
    for (uint i = 0; i < 32; i++) out[32 * id + i] = w[i];
}
kernel void unpack_bf16(device const ushort *values [[buffer(0)]], device float *out [[buffer(1)]],
                        uint id [[thread_position_in_grid]]) {
    out[id] = dnr_bf16(values[id]);
}
"""

/// `count` blocks (values, for BF16) of `bytes`, unpacked on the GPU by the named kernel.
private func unpackOnGPU(_ kernel: String, _ bytes: [UInt8], count: Int, values: Int) throws -> [Float] {
    let gpu = try GPU()
    let url = try #require(MatMul.kernels.url(forResource: "unpack.h.metal", withExtension: nil, subdirectory: "Kernels"))
    let library = try KernelLibrary(gpu: gpu, text: String(contentsOf: url, encoding: .utf8) + unpackKernel)
    let input = try bytes.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let output = try gpu.buffer(bytes: values * 4)
    _ = try CommandStream(gpu: gpu).run { e in
        e.setComputePipelineState(try library.pipeline(kernel, constants: [:]))
        e.setBuffer(input, offset: 0, index: 0)
        e.setBuffer(output, offset: 0, index: 1)
        e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    return floats(output, count: values)
}

@Test(arguments: [(TensorType.iq4_XS, "unpack_iq4"), (.q5_K, "unpack_q5"), (.q6_K, "unpack_q6"), (.q4_K, "unpack_q4"),
                  (.q8_0, "unpack_q8")])
func kernelsUnpackExactlyWhatTheFormatSays(type: TensorType, kernel: String) throws {
    var random = Random(11)
    let count = 3000, values = count * type.blockElements
    let bytes = randomBytes(type, elements: values, using: &random)
    let got = try unpackOnGPU(kernel, bytes, count: count, values: values)
    let expected = unpack(type, bytes)
    // As numbers: a zero may carry either sign.
    let wrong = expected.indices.filter { got[$0] != expected[$0] }
    #expect(wrong.isEmpty, "\(wrong.count) weights differ, first at \(wrong.first ?? 0)")
    // A flushed subnormal `d` would show as a block of zeros.
    #expect(expected.contains { $0 != 0 && abs($0) < 1e-4 })
}

/// Every BF16 pattern that is a number, the subnormal ones and both infinities' neighbours among them. Compared bit for
/// bit, on the CPU: the GPU only moves the bits.
@Test func kernelsUnpackEveryBF16Number() throws {
    let patterns = (0...UInt16.max).filter { !bfloat(UInt8($0 & 255), UInt8($0 >> 8)).isNaN }
    let bytes = patterns.withUnsafeBytes { Array($0) }
    let got = try unpackOnGPU("unpack_bf16", bytes, count: patterns.count, values: patterns.count)
    let wrong = patterns.indices.filter { got[$0].bitPattern != UInt32(patterns[$0]) << 16 }
    #expect(wrong.isEmpty, "\(wrong.count) values differ, first at \(wrong.first ?? 0)")
}

/// Blocks and the numbers llama.cpp makes of them, written by `dendrite-check format-fixture`: what the Swift
/// reference, which every kernel is held to, has to agree with.
@Test(arguments: [("q4_K", TensorType.q4_K), ("q8_0", .q8_0), ("bf16", .bf16)])
func referenceUnpacksAsLlamaDoes(name: String, type: TensorType) throws {
    let url = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../Fixtures/formats.json")
    let all = try JSONDecoder().decode([String: [String: String]].self, from: Data(contentsOf: url))
    let one = try #require(all[name])
    let bytes = try [UInt8](#require(Data(base64Encoded: one["bytes"] ?? "")))
    let data = try #require(Data(base64Encoded: one["values"] ?? ""))
    let expected = data.withUnsafeBytes { raw in
        (0..<data.count / 4).map { raw.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
    }
    let got = unpack(type, bytes)
    #expect(!expected.isEmpty && got.count == expected.count)
    #expect(got.map(\.bitPattern) == expected.map(\.bitPattern))
}

/// The Swift reference against values llama.cpp gave for the first block of three real tensors.
@Test(.enabled(if: namesThe27BIQ4File, "the values are the 27B IQ4_XS file's"), arguments: [
    ("blk.0.ssm_alpha.weight", [0: 0.00649094582, 16: 0.000259637833, 1: -0.00259637833, 255: 0.00444924831]),
    ("blk.0.attn_qkv.weight", [0: -0.0209670663, 1: 0.0197971463, 32: 0.0242342949, 255: -0.0112706423]),
    ("output.weight", [0: 0.00224947929, 1: 0.0348669291, 64: 0.000965952873, 255: -0.0154817104]),
] as [(String, [Int: Double])])
func referenceUnpacksTheModelsFirstBlocks(name: String, values: [Int: Double]) throws {
    let file = try GGUFFile(url: URL(fileURLWithPath: modelPath ?? ""))
    let info = try file.tensor(name)
    let block = file.withBytes(of: info) { Array($0.prefix(info.type.blockBytes)) }
    let weights = unpack(info.type, block)
    for (i, value) in values {
        #expect(abs(Double(weights[i]) - value) <= abs(value) * 1e-6, "weight \(i) of \(name)")
    }
}
