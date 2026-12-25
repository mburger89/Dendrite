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
"""

@Test(arguments: [(TensorType.iq4_XS, "unpack_iq4"), (.q5_K, "unpack_q5"), (.q6_K, "unpack_q6")])
func kernelsUnpackExactlyWhatTheFormatSays(type: TensorType, kernel: String) throws {
    let gpu = try GPU()
    let url = try #require(MatMul.kernels.url(forResource: "unpack.h.metal", withExtension: nil, subdirectory: "Kernels"))
    let library = try KernelLibrary(gpu: gpu, text: String(contentsOf: url, encoding: .utf8) + unpackKernel)
    var random = Random(11)
    let count = 3000
    let bytes = randomBytes(type, elements: count * 256, using: &random)
    let input = try bytes.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let output = try gpu.buffer(bytes: count * 256 * 4)
    _ = try CommandStream(gpu: gpu).run { e in
        e.setComputePipelineState(try library.pipeline(kernel, constants: [:]))
        e.setBuffer(input, offset: 0, index: 0)
        e.setBuffer(output, offset: 0, index: 1)
        e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let got = UnsafeBufferPointer(start: output.contents().bindMemory(to: Float.self, capacity: count * 256), count: count * 256)
    let expected = unpack(type, bytes)
    // As numbers: a zero may carry either sign.
    let wrong = expected.indices.filter { got[$0] != expected[$0] }
    #expect(wrong.isEmpty, "\(wrong.count) weights differ, first at \(wrong.first ?? 0)")
    // A flushed subnormal `d` would show as a block of zeros.
    #expect(expected.contains { $0 != 0 && abs($0) < 1e-4 })
}

/// The Swift reference against values llama.cpp gave for the first block of three real tensors.
@Test(.enabled(if: modelPath != nil), arguments: [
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
