import Foundation
import Metal
import Testing
import DendriteMetal
@testable import DendriteOps
@testable import DendriteQwen

private let width = SmallModel.width

/// Values in [-1, 1) that are the same in every run.
private struct SeededFloats {
    var state: UInt64
    mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(state >> 40) / Float(1 << 24) * 2 - 1
    }
}

/// The whole layer against plain Swift on a narrow synthetic model. The values captured from llama.cpp are compared in
/// `CaptureTests`.
@Suite struct AttentionLayerTests {
    @Test(arguments: bothSizes)
    func stepsMatchSwiftAndRewindRepeatsThem(heads: HeadCounts) throws {
        let gpu = try GPU()
        let model = SmallModel(seed: 9, heads: heads)
        let layer = try AttentionLayer(gpu: gpu, file: model.open(), index: SmallModel.index, heads: heads, maxTokens: 700,
                                       maxRows: 64)
        let stream = try CommandStream(gpu: gpu)
        var random = SeededFloats(state: 1)
        let inputs = (0..<160).map { _ in (0..<width).map { _ in random.next() * 2 } }
        var state = SmallModel.State()
        let expected = inputs.indices.map { model.step(inputs[$0], position: $0, state: &state) }

        func run(_ tokens: Range<Int>) throws -> [Float] {
            let rows = tokens.count
            let flat = tokens.flatMap { inputs[$0] }
            let input = try flat.withUnsafeBytes { try gpu.buffer(copying: $0) }
            let output = try gpu.buffer(bytes: rows * width * 4)
            _ = try stream.run { e in
                try layer.encode(e, input: input, output: output, rows: rows, position: tokens.lowerBound)
            }
            let start = output.contents().bindMemory(to: Float.self, capacity: rows * width)
            return Array(UnsafeBufferPointer(start: start, count: rows * width))
        }
        func check(_ tokens: Range<Int>, _ ours: [Float]) {
            let reference = tokens.flatMap { expected[$0] }
            let error = worstRow(ours, reference, columns: width)
            print("worst row of tokens \(tokens) against Swift: \(error)")
            // Known: through the whole layer the half products of the accelerator paths leave a row over 1e-3 from float
            // arithmetic for some inputs (random ones; these are seeded): 1.02e-3 at the worst with 24 query heads,
            // 1.40e-3 with 16. With float products no row is above 3e-5.
            withKnownIssue("a row of the layer on the half paths can be over 1e-3 off") {
                #expect(error < 1e-3, "tokens \(tokens): \(error)")
            } when: {
                layer.matmulPath != .row && error >= 1e-3 && error < 1.5e-3
            }
        }

        // Prefill, a round of five, one token, then the same again after forgetting them.
        check(0..<64, try run(0..<64))
        check(64..<128, try run(64..<128))
        check(128..<150, try run(128..<150))
        let five = try run(150..<155)
        check(150..<155, five)
        check(155..<156, try run(155..<156))
        layer.rewind(to: 150)
        #expect(layer.count == 150)
        #expect(try run(150..<155) == five)

        // The same layer with float products, which holds its own arithmetic to the limit with no exception.
        layer.matmulPath = .row
        layer.rewind(to: 0)
        check(0..<64, try run(0..<64))
    }

    @Test func wrongShapeIsAnError() throws {
        let gpu = try GPU()
        let model = SmallModel(seed: 1)
        #expect(throws: (any Error).self) {
            try AttentionLayer(gpu: gpu, file: model.open(), index: 7, heads: .qwen27B, maxTokens: 64)
        }
    }

    /// A concurrent encoder runs dispatches side by side wherever no barrier forbids it, so a missing barrier shows.
    /// 5 rows take the float attention, 8 and 512 the accelerators' where there are any.
    @Test(arguments: bothSizes, [5, 8, 512])
    func concurrentEncoderGivesTheSameResult(heads: HeadCounts, rows: Int) throws {
        let gpu = try GPU()
        let model = SmallModel(seed: 2, heads: heads)
        let file = try model.open()
        let queue = try #require(gpu.device.makeCommandQueue())
        let values = (0..<rows * width).map { Float($0 % 17) / 8 - 1 }
        let input = try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
        var outputs: [[Float]] = []
        for type in [MTLDispatchType.serial, .concurrent] {
            let layer = try AttentionLayer(gpu: gpu, file: file, index: SmallModel.index, heads: heads,
                                           maxTokens: 512, maxRows: rows)
            #expect(layer.workspace.attention.usesAccelerators(rows: rows) == (gpu.hasAccelerators && rows >= 6))
            let output = try gpu.buffer(bytes: rows * width * 4)
            let commands = try #require(queue.makeCommandBuffer())
            let e = try #require(commands.makeComputeCommandEncoder(dispatchType: type))
            try layer.encode(e, input: input, output: output, rows: rows, position: 0)
            e.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            #expect(commands.status == .completed)
            let start = output.contents().bindMemory(to: Float.self, capacity: rows * width)
            outputs.append(Array(UnsafeBufferPointer(start: start, count: rows * width)))
        }
        #expect(outputs[0] == outputs[1])
    }

    @Test func fullCacheAndOddOffsetsAreErrors() throws {
        let gpu = try GPU()
        let layer = try AttentionLayer(gpu: gpu, file: SmallModel(seed: 4).open(), index: SmallModel.index,
                                       heads: .qwen27B, maxTokens: 6, maxRows: 4)
        let stream = try CommandStream(gpu: gpu)
        let input = try gpu.buffer(bytes: 4 * width * 4 + 16), output = try gpu.buffer(bytes: 4 * width * 4 + 16)
        func encode(rows: Int, inputOffset: Int = 0, outputOffset: Int = 0) throws {
            _ = try stream.run { e in
                try layer.encode(e, input: input, inputOffset: inputOffset, output: output, outputOffset: outputOffset,
                                 rows: rows, position: layer.count)
            }
        }
        #expect(throws: AttentionLayerError.misalignedOffset(4)) { try encode(rows: 1, inputOffset: 4) }
        #expect(throws: AttentionLayerError.misalignedOffset(8)) { try encode(rows: 1, outputOffset: 8) }
        try encode(rows: 4, inputOffset: 16, outputOffset: 16)
        #expect(throws: AttentionLayerError.cacheFull(tokens: 7, capacity: 6)) { try encode(rows: 3) }
        #expect(layer.count == 4, "a refused step stores nothing")
        try encode(rows: 2)
        #expect(layer.count == 6)
    }

    /// Layers that share a workspace give what each gives alone, run one after the other in one command buffer.
    @Test func layersShareOneWorkspace() throws {
        let gpu = try GPU()
        let files = try [SmallModel(seed: 5).open(), SmallModel(seed: 6).open()]
        let stream = try CommandStream(gpu: gpu)
        let rows = 5
        let values = (0..<rows * width).map { Float($0 % 13) / 6 - 1 }
        let input = try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
        func floats(_ buffer: any MTLBuffer) -> [Float] {
            let start = buffer.contents().bindMemory(to: Float.self, capacity: rows * width)
            return Array(UnsafeBufferPointer(start: start, count: rows * width))
        }
        func run(_ layers: [AttentionLayer]) throws -> [Float] {
            let output = try gpu.buffer(bytes: rows * width * 4)
            _ = try stream.run { e in
                var from: any MTLBuffer = input
                for layer in layers {
                    try layer.encode(e, input: from, output: output, rows: rows, position: 0)
                    from = output
                }
            }
            return floats(output)
        }
        let alone = try run(files.map {
            try AttentionLayer(gpu: gpu, file: $0, index: SmallModel.index, heads: .qwen27B, maxTokens: 64, maxRows: 8)
        })
        let workspace = try AttentionWorkspace(gpu: gpu, heads: .qwen27B, width: width,
                                               feedForwardWidth: SmallModel.feedForward,
                                               maxTokens: 64, maxRows: 8)
        let shared = try files.map { try AttentionLayer(workspace: workspace, file: $0, index: SmallModel.index) }
        #expect(try run(shared) == alone)
    }

    /// Two sizes in one process: both layers made first, then run in turns.
    @Test(arguments: [5, 8])
    func bothSizesInOneProcess(rows: Int) throws {
        let gpu = try GPU()
        let models = bothSizes.map { SmallModel(seed: 8, heads: $0) }
        let layers = try models.map {
            try AttentionLayer(gpu: gpu, file: $0.open(), index: SmallModel.index, heads: $0.heads, maxTokens: 64,
                               maxRows: rows)
        }
        let stream = try CommandStream(gpu: gpu)
        var random = SeededFloats(state: 2)
        var states = models.map { _ in SmallModel.State() }
        let output = try gpu.buffer(bytes: rows * width * 4)
        for position in stride(from: 0, to: 3 * rows, by: rows) {
            let inputs = (0..<rows).map { _ in (0..<width).map { _ in random.next() * 2 } }
            let input = try inputs.flatMap { $0 }.withUnsafeBytes { try gpu.buffer(copying: $0) }
            for (index, model) in models.enumerated() {
                let expected = inputs.indices.flatMap {
                    model.step(inputs[$0], position: position + $0, state: &states[index])
                }
                _ = try stream.run { e in
                    try layers[index].encode(e, input: input, output: output, rows: rows, position: position)
                }
                let start = output.contents().bindMemory(to: Float.self, capacity: rows * width)
                let ours = Array(UnsafeBufferPointer(start: start, count: rows * width))
                let error = worstRow(ours, expected, columns: width)
                #expect(error < 1.5e-3, "\(model.heads), \(rows) rows at \(position): \(error)")
            }
        }
    }

    /// A layer made for other head counts than the file's is refused.
    @Test func aFileOfAnotherSizeIsRefused() throws {
        let gpu = try GPU()
        let file = try SmallModel(seed: 1, heads: .qwen9B).open()
        #expect(throws: AttentionLayerError.wrongShape(tensor: "blk.3.attn_q.weight", expected: [width, 12288],
                                                       found: [width, 8192])) {
            try AttentionLayer(gpu: gpu, file: file, index: SmallModel.index, heads: .qwen27B, maxTokens: 16,
                               maxRows: 4)
        }
    }

    @Test func aFileWithAnotherRotaryBaseIsRefused() throws {
        let gpu = try GPU()
        var model = SmallModel(seed: 5)
        model.rotaryBase = 1e6
        let file = try model.open()
        let workspace = try AttentionWorkspace(gpu: gpu, heads: .qwen27B, width: SmallModel.width,
                                               feedForwardWidth: SmallModel.feedForward, maxTokens: 16, maxRows: 4)
        #expect(throws: AttentionLayerError.wrongRotaryBase(file: 1e6, workspace: 1e7)) {
            try AttentionLayer(workspace: workspace, file: file, index: SmallModel.index)
        }
        // A workspace of its own takes the file's base.
        let own = try AttentionLayer(gpu: gpu, file: file, index: SmallModel.index, heads: .qwen27B, maxTokens: 16,
                                     maxRows: 4)
        #expect(own.workspace.rotaryBase == 1e6)
    }
}
