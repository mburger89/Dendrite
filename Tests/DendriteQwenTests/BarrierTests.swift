import DendriteTestSupport
import Foundation
import Metal
import Testing
import DendriteMetal
@testable import DendriteOps
@testable import DendriteQwen

/// Stands in front of an encoder and notes which buffers each dispatch binds and where the barriers are. Everything
/// else goes straight through. `setBuffers`, `setBufferOffset` and indirect dispatches aren't recorded: an operation
/// that starts to use one of them has to be added here, or its buffers go unseen.
private final class RecordingEncoder: NSObject {
    private let real: any MTLComputeCommandEncoder
    private var bound: [Int: ObjectIdentifier] = [:]
    /// The argument indices each buffer was bound at since the last barrier.
    private(set) var sinceBarrier: [ObjectIdentifier: Set<Int>] = [:]
    private(set) var dispatches = 0
    /// Dispatches that bind a buffer an earlier dispatch bound with no barrier in between, and which buffers.
    private(set) var conflicts: [Conflict] = []

    struct Conflict: Equatable {
        let dispatch: Int
        let buffers: Set<ObjectIdentifier>
    }

    init(_ real: any MTLComputeCommandEncoder) { self.real = real }

    /// The same object seen as an encoder: Metal's protocol is an Objective-C one, so messages find the methods here.
    var encoder: any MTLComputeCommandEncoder { unsafeBitCast(self, to: (any MTLComputeCommandEncoder).self) }

    override func forwardingTarget(for selector: Selector?) -> Any? { real }

    @objc(setComputePipelineState:) func setPipeline(_ state: any MTLComputePipelineState) {
        bound = [:]  // Every operation binds all it uses after setting its pipeline.
        real.setComputePipelineState(state)
    }

    @objc(setBuffer:offset:atIndex:) func setBuffer(_ buffer: any MTLBuffer, offset: Int, index: Int) {
        bound[index] = ObjectIdentifier(buffer)
        real.setBuffer(buffer, offset: offset, index: index)
    }

    @objc(dispatchThreadgroups:threadsPerThreadgroup:) func dispatchThreadgroups(_ groups: MTLSize, size: MTLSize) {
        note()
        real.dispatchThreadgroups(groups, threadsPerThreadgroup: size)
    }

    @objc(dispatchThreads:threadsPerThreadgroup:) func dispatchThreads(_ threads: MTLSize, size: MTLSize) {
        note()
        real.dispatchThreads(threads, threadsPerThreadgroup: size)
    }

    @objc(memoryBarrierWithScope:) func barrier(_ scope: MTLBarrierScope) {
        sinceBarrier = [:]
        real.memoryBarrier(scope: scope)
    }

    private func note() {
        // Index 1 is a matrix multiply's input, which several may read side by side.
        let shared = bound.filter { index, buffer in
            guard let before = sinceBarrier[buffer] else { return false }
            return !(index == 1 && before == [1])
        }
        if !shared.isEmpty { conflicts.append(Conflict(dispatch: dispatches, buffers: Set(shared.values))) }
        for (index, buffer) in bound { sinceBarrier[buffer, default: []].insert(index) }
        dispatches += 1
    }
}

/// A missing barrier seldom shows in the results: each dispatch of a layer is slower than the one before it needs to
/// stay ahead. So this looks at what is encoded. Between two barriers, dispatches may share only the input that
/// several matrix multiplies read.
@Suite struct BarrierTests {
    private let gpu: GPU

    init() throws {
        gpu = try GPU()
    }

    /// What `encode` puts on a concurrent encoder. The commands are never run.
    private func record(_ encode: (any MTLComputeCommandEncoder) throws -> Void) throws -> RecordingEncoder {
        let queue = try #require(gpu.device.makeCommandQueue())
        let commands = try #require(queue.makeCommandBuffer())
        let real = try #require(commands.makeComputeCommandEncoder(dispatchType: .concurrent))
        let recording = RecordingEncoder(real)
        defer { real.endEncoding() }
        try encode(recording.encoder)
        return recording
    }

    /// One row, so that a matrix multiply is one dispatch.
    private func row(_ width: Int) throws -> any MTLBuffer {
        try gpu.buffer(bytes: width * 4)
    }

    @Test func anAttentionLayer() throws {
        let layer = try AttentionLayer(gpu: gpu, file: SmallModel(seed: 3).open(), index: SmallModel.index,
                                       heads: .qwen27B, maxTokens: 64, maxRows: 4)
        let input = try row(SmallModel.width), output = try row(SmallModel.width)
        let recording = try record { e in
            try layer.encode(e, input: input, output: output, rows: 1, position: 0)
        }
        #expect(recording.dispatches > 10, "the recording saw the layer's dispatches")
        #expect(recording.conflicts.isEmpty, "dispatches without the barrier they need: \(recording.conflicts)")
        #expect(recording.sinceBarrier.isEmpty, "the step ends with a barrier, so that the next may read its output")
    }

    /// Enough rows for the accelerators' attention, whose second dispatch reads the halves that its first wrote.
    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true))
    func anAttentionLayerOnTheAccelerators() throws {
        let rows = 8
        let layer = try AttentionLayer(gpu: gpu, file: SmallModel(seed: 3).open(), index: SmallModel.index,
                                       heads: .qwen27B, maxTokens: 64, maxRows: rows)
        #expect(layer.workspace.attention.usesAccelerators(rows: rows))
        let input = try row(rows * SmallModel.width), output = try row(rows * SmallModel.width)
        let recording = try record { e in
            try layer.encode(e, input: input, output: output, rows: rows, position: 0)
        }
        #expect(recording.dispatches > 10, "the recording saw the layer's dispatches")
        #expect(recording.conflicts.isEmpty, "dispatches without the barrier they need: \(recording.conflicts)")
        #expect(recording.sinceBarrier.isEmpty, "the step ends with a barrier, so that the next may read its output")
    }

    @Test func aDeltaNetLayer() throws {
        let layer = try DeltaNetLayer(gpu: gpu, file: TinyModel(seed: 3).open(), index: 0, heads: .qwen27B,
                                      maxGuesses: 7)
        let input = try row(TinyModel.width), output = try row(TinyModel.width)
        let qkv = ObjectIdentifier(layer.workspace.buffer(.qkv))
        let recording = try record { e in
            try layer.encode(e, input: input, output: output, rows: 1)
        }
        #expect(recording.dispatches > 10, "the recording saw the layer's dispatches")
        // The delta-net's first two kernels, after the norm and the four multiplies, run side by side: both only
        // read `qkv`. Nothing else may share a buffer.
        #expect(recording.conflicts == [.init(dispatch: 6, buffers: [qkv])],
                "dispatches without the barrier they need: \(recording.conflicts)")
        #expect(recording.sinceBarrier.isEmpty, "the step ends with a barrier, so that the next may read its output")
    }

    @Test func theOutputTable() throws {
        let file = try TinyModel(seed: 3).open()
        let page = Int(getpagesize())
        let mapped = try gpu.buffer(noCopy: UnsafeRawBufferPointer(
            start: file.mappingBase, count: (file.mappingLength + page - 1) / page * page))
        let workspace = try LayerWorkspace(gpu: gpu, heads: .qwen27B, width: TinyModel.width,
                                           feedForwardWidth: TinyModel.feedForward, maxRows: 4)
        let table = try OutputTable(gpu: gpu, file: file, mapped: mapped, workspace: workspace.base,
                                    shape: QwenConfiguration(file: file).outputShape, rows: 1)
        let input = try row(TinyModel.width)
        let recording = try record { e in
            try table.encode(e, input: input, first: 0, count: 1)
        }
        #expect(recording.dispatches == 4, "norm, multiply and the two passes of the search")
        #expect(recording.conflicts.isEmpty, "dispatches without the barrier they need: \(recording.conflicts)")
        #expect(recording.sinceBarrier.isEmpty, "it ends with a barrier")
        withExtendedLifetime(file) {}
    }
}
