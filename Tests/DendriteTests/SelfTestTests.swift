@testable import Dendrite
import DendriteMetal
import DendriteOps
import Foundation
import Testing

/// The self-test refuses a Mac without accelerators, so what is beyond that needs them.
private let accelerated = (try? GPU())?.hasAccelerators == true

@Suite(.enabled(if: accelerated))
struct SelfTestTests {
    @Test func theSelfTestPasses() throws {
        try MetalEngine().selfTest()
    }

    @Test func everyKernelFileIsCompiled() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../Sources").standardizedFileURL
        let files = try ["DendriteMetal", "DendriteOps"].flatMap {
            try FileManager.default.contentsOfDirectory(atPath: sources.appendingPathComponent("\($0)/Kernels").path)
        }.filter { $0.hasSuffix(".metal") }
        let gpu = try GPU()
        try SelfTest.run(gpu: gpu)
        #expect(gpu.kernelFiles == Set(files))
    }

    @Test(arguments: [1, 8, 32])
    func aWrongResultIsReportedAsTheGPU(rows: Int) {
        let problem = #expect(throws: DendriteProblem.self) {
            try MetalEngine().selfTest { count in
                var expected = SelfTest.products(rows: count)
                if count == rows { expected[expected.count - 1] += 1 }
                return expected
            }
        }
        #expect(problem?.kind == .gpu)
    }
}

@Test func theVersionIsNamed() {
    #expect(MetalEngine().version == "0.1.0")
}

@Test func aMatrixWithoutAFileNeedsBytesForEveryWeight() throws {
    let gpu = try GPU()
    let values = [Float](repeating: 1, count: 8)
    try values.withUnsafeBytes { bytes in
        let matrix = try WeightMatrix(gpu: gpu, name: "made up", inputs: 4, outputs: 2, type: .f32, copying: bytes)
        #expect(matrix.byteCount == 32 && matrix.offset == 0 && matrix.buffer.length >= 32)
        #expect(throws: MatMulError.self) {
            _ = try WeightMatrix(gpu: gpu, name: "made up", inputs: 4, outputs: 3, type: .f32, copying: bytes)
        }
        #expect(throws: MatMulError.self) {
            _ = try WeightMatrix(gpu: gpu, name: "made up", inputs: 4, outputs: 2, type: .bf16, copying: bytes)
        }
    }
}
