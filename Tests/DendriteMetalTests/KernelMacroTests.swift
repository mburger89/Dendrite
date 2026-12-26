import DendriteMetal
import Foundation
import Metal
import Testing

@Suite struct KernelMacroTests {
    private let source = """
        #include <metal_stdlib>
        kernel void put(device int* out [[buffer(0)]], uint at [[thread_position_in_grid]]) { out[at] = NUMBER; }
        """

    /// Two libraries of one text with different macros, in one process, each with its own value.
    @Test func macrosReachTheSourceAndEachLibraryKeepsItsOwn() throws {
        let gpu = try GPU()
        let libraries = try [24, 16].map { try KernelLibrary(gpu: gpu, text: source, macros: ["NUMBER": $0]) }
        let out = try gpu.buffer(bytes: 8)
        let pipelines = try libraries.map { try $0.pipeline("put", constants: [:]) }
        _ = try CommandStream(gpu: gpu).run { e in
            for (index, pipeline) in pipelines.enumerated() {
                e.setComputePipelineState(pipeline)
                e.setBuffer(out, offset: 4 * index, index: 0)
                e.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            }
        }
        #expect(out.contents().load(as: Int32.self) == 24)
        #expect(out.contents().load(fromByteOffset: 4, as: Int32.self) == 16)
    }

    @Test func aMissingMacroDoesNotCompile() throws {
        let gpu = try GPU()
        #expect(throws: GPUError.self) { _ = try KernelLibrary(gpu: gpu, text: source) }
    }
}
