import Darwin
import Foundation
import Metal
import Testing
@testable import DendriteMetal

private let doubling = """
#include <metal_stdlib>
using namespace metal;
constant int factor [[function_constant(0)]];
constant bool has_factor = is_function_constant_defined(factor);
kernel void scale(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = in[i] * (has_factor ? float(factor) : 2.0f);
}
"""

/// Runs `scale` over the values and returns what came out.
private func run(_ pipeline: any MTLComputePipelineState, on values: [Float], gpu: GPU) throws -> ([Float], GPUTime) {
    let input = try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let output = try gpu.buffer(bytes: values.count * 4)
    let time = try CommandStream(gpu: gpu).run { encoder in
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.dispatchThreads(MTLSize(width: values.count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let result = output.contents().bindMemory(to: Float.self, capacity: values.count)
    return (Array(UnsafeBufferPointer(start: result, count: values.count)), time)
}

@Test func doublingKernelGivesRightValuesAndTimes() throws {
    let gpu = try GPU()
    let library = try KernelLibrary(gpu: gpu, text: doubling)
    let values = (0..<1000).map { Float($0) }
    let (result, time) = try run(library.pipeline("scale", constants: [:]), on: values, gpu: gpu)
    #expect(result == values.map { $0 * 2 })
    #expect(time.gpuSeconds > 0)
    #expect(time.wallSeconds >= time.gpuSeconds)
}

@Test func differentConstantsGiveDifferentPipelines() throws {
    let gpu = try GPU()
    let library = try KernelLibrary(gpu: gpu, text: doubling)
    let three = try library.pipeline("scale", constants: [0: 3])
    let five = try library.pipeline("scale", constants: [0: 5])
    #expect(three !== five)
    #expect(try library.pipeline("scale", constants: [0: 3]) === three)
    #expect(try run(three, on: [1, 2], gpu: gpu).0 == [3, 6])
    #expect(try run(five, on: [1, 2], gpu: gpu).0 == [5, 10])
}

@Test func brokenKernelThrowsTheCompilersMessage() throws {
    let gpu = try GPU()
    let error = #expect(throws: GPUError.self) {
        try KernelLibrary(gpu: gpu, text: "kernel void broken() { undeclared_thing = 1; }")
    }
    #expect(String(describing: error).contains("undeclared_thing"))
}

@Test func missingKernelAndMissingFileThrow() throws {
    let gpu = try GPU()
    let library = try KernelLibrary(gpu: gpu, text: doubling)
    #expect(throws: GPUError.self) { try library.pipeline("nothing", constants: [:]) }
    #expect(throws: GPUError.self) {
        try KernelLibrary(gpu: gpu, sources: ["nothing.metal"], bundle: KernelLibrary.metalKernels())
    }
}

@Test func sourcesAreJoinedInOrderFromABundle() throws {
    // The same file twice defines every name twice, so it only fails if both were joined.
    let gpu = try GPU()
    _ = try KernelLibrary(gpu: gpu, sources: ["probe.metal"], bundle: KernelLibrary.metalKernels())
    let error = #expect(throws: GPUError.self) {
        try KernelLibrary(gpu: gpu, sources: ["probe.metal", "probe.metal"], bundle: KernelLibrary.metalKernels())
    }
    #expect(String(describing: error).contains("redefinition"))
}

@Test func bytesAreCopiedIntoTheBuffer() throws {
    let gpu = try GPU()
    let values: [UInt32] = [7, 8, 9]
    let buffer = try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
    #expect(buffer.contents().load(fromByteOffset: 8, as: UInt32.self) == 9)
    #expect(throws: GPUError.self) { try gpu.buffer(bytes: 0) }
}

@Test func noCopyBufferSharesPageAlignedMemory() throws {
    let gpu = try GPU()
    let page = Int(getpagesize())
    let memory = UnsafeMutableRawBufferPointer.allocate(byteCount: page * 2, alignment: page)
    defer { memory.deallocate() }
    memory.initializeMemory(as: UInt8.self, repeating: 0)
    let buffer = try gpu.buffer(noCopy: UnsafeRawBufferPointer(memory))
    memory.storeBytes(of: 42, toByteOffset: page, as: UInt32.self)
    #expect(buffer.contents().load(fromByteOffset: page, as: UInt32.self) == 42)
    #expect(throws: GPUError.self) { try gpu.buffer(noCopy: UnsafeRawBufferPointer(rebasing: memory[16..<page])) }
    #expect(throws: GPUError.self) { try gpu.buffer(noCopy: UnsafeRawBufferPointer(rebasing: memory[0..<100])) }
}

private let hasMetal4: Bool = {
    guard #available(macOS 26, *) else { return false }
    return MTLCreateSystemDefaultDevice()?.supportsFamily(.metal4) == true
}()

/// The accelerator kernels need Metal 4 and these two headers to compile when the program runs.
@Test(.enabled(if: hasMetal4, "needs Metal 4"))
func tensorOpsCompileAtRunTimeAndMultiply() throws {
    guard #available(macOS 26, *) else { return }
    let gpu = try GPU()
    let source = """
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    kernel void multiply(device half *a [[buffer(0)]], device half *b [[buffer(1)]], device float *c [[buffer(2)]]) {
        auto left = tensor<device half, dextents<int, 2>, tensor_inline>(a, dextents<int, 2>(16, 16));
        auto right = tensor<device half, dextents<int, 2>, tensor_inline>(b, dextents<int, 2>(16, 16));
        auto product = tensor<device float, dextents<int, 2>, tensor_inline>(c, dextents<int, 2>(16, 16));
        constexpr auto shape = matmul2d_descriptor(16, 16, 16);
        matmul2d<shape, execution_simdgroup> operation;
        operation.run(left, right, product);
    }
    """
    let library = try KernelLibrary(gpu: gpu, text: source, languageVersion: .version4_0)
    let pipeline = try library.pipeline("multiply", constants: [:])
    let a = (0..<256).map { Float16($0 % 5) }
    let b = (0..<256).map { Float16($0 % 3) }
    let left = try a.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let right = try b.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let product = try gpu.buffer(bytes: 256 * 4)
    _ = try CommandStream(gpu: gpu).run { encoder in
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(left, offset: 0, index: 0)
        encoder.setBuffer(right, offset: 0, index: 1)
        encoder.setBuffer(product, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let c = product.contents().bindMemory(to: Float.self, capacity: 256)
    // Rows of 16, as the tensors' shape says: c[row][column] = sum of a[row][k] * b[k][column].
    for row in 0..<16 {
        for column in 0..<16 {
            let expected = (0..<16).reduce(Float(0)) { $0 + Float(a[row * 16 + $1]) * Float(b[$1 * 16 + column]) }
            #expect(c[row * 16 + column] == expected)
        }
    }
}

@Test func aCommandBufferThatDidNotCompleteThrows() throws {
    try CommandStream.check(.completed, error: nil)
    let failure = NSError(domain: "test", code: 1, userInfo: [NSLocalizedDescriptionKey: "the GPU hung"])
    let error = #expect(throws: GPUError.self) { try CommandStream.check(.error, error: failure) }
    #expect(String(describing: error).contains("the GPU hung"))
    #expect(throws: GPUError.self) { try CommandStream.check(.error, error: nil) }
}

@Test func theStreamWorksAfterABodyThrew() throws {
    struct Refused: Error {}
    let gpu = try GPU()
    let library = try KernelLibrary(gpu: gpu, text: doubling)
    let pipeline = try library.pipeline("scale", constants: [:])
    let stream = try CommandStream(gpu: gpu)
    #expect(throws: Refused.self) {
        try stream.run { encoder in
            encoder.setComputePipelineState(pipeline)
            throw Refused()
        }
    }
    let values: [Float] = [1, 2, 3]
    let input = try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
    let output = try gpu.buffer(bytes: 12)
    _ = try stream.run { encoder in
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.dispatchThreads(MTLSize(width: 3, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 3, height: 1, depth: 1))
    }
    #expect(output.contents().load(fromByteOffset: 8, as: Float.self) == 6)
}

@Test func runAsksTheStatusCheck() throws {
    struct Failed: Error {}
    let gpu = try GPU()
    var seen: [MTLCommandBufferStatus] = []
    let stream = try CommandStream(gpu: gpu) { status, _ in
        seen.append(status)
        throw Failed()
    }
    #expect(throws: Failed.self) { try stream.run { _ in } }
    #expect(seen == [.completed])
}
