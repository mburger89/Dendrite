import DendriteGGUF
import DendriteMetal
import Foundation
import Metal

/// A guess's best token without scoring every token exactly: the output table at one bit a weight picks candidates, and
/// only their exact rows are scored. See `quickhead.metal` for the reduced table. A guess may be wrong without harm.
public final class QuickHead {
    /// Matches `quick_shape` in quickhead.metal.
    private struct Shape {
        var runs, tokens, bricks, kept, room: UInt32
    }

    /// Candidates asked for.
    public static let kept = 128
    private static let bins = 1024
    public let tokens: Int
    /// The bytes of the reduced table.
    public let tableBytes: Int
    /// What building it took: the mean row, then the rows.
    public private(set) var buildTimes: [GPUTime] = []

    private let weights: WeightMatrix
    /// The kernel that scores candidates from rows of this table's format.
    private let exactKernel: String
    private var shape: Shape
    private let library: KernelLibrary
    private let signs, table, planes, blocks, scores, best, top, histogram, last, count, list, arguments, exact, picked: any MTLBuffer

    /// The exact kernel for a table of this type, or nil for a type the head cannot read.
    private static func exactKernel(_ type: TensorType) -> String? {
        switch type {
        case .q6_K: "quick_exact"
        case .bf16: "quick_exact_bf16"
        default: nil
        }
    }

    /// Whether the head can be built over `weights`: Q6_K or BF16, in rows of a multiple of 1024 weights.
    public static func takes(_ weights: WeightMatrix) -> Bool {
        takes(type: weights.type, inputs: weights.inputs)
    }

    package static func takes(type: TensorType, inputs: Int) -> Bool {
        exactKernel(type) != nil && inputs % 1024 == 0
    }

    /// The buffers' lengths for a table of `tokens` rows of `inputs` weights.
    private struct Lengths {
        let runs, bricks, room: Int
        let signs, table, planes, blocks, scores, best, histogram, list, exact: Int
        /// `top`, `last` and `count` hold one number each.
        let number = 4, arguments = 12, picked = 8

        init(tokens: Int, inputs: Int) {
            runs = inputs / 256
            bricks = (tokens + 31) / 32
            // The last bin of the histogram may hold more than were asked for.
            room = QuickHead.kept * 4
            signs = runs * 8 * 4
            // A block of 256 weights of a brick: 32 scales, then 8 words of signs for each of 32 tokens.
            table = bricks * runs * (64 + 1024)
            planes = 4 * runs * 32  // four bits a state value
            blocks = runs * 8
            scores = tokens * 4
            best = bricks * 4
            histogram = QuickHead.bins * 4
            list = room * 4
            exact = room * 4
        }

        var total: Int {
            signs + table + planes + blocks + scores + best + histogram + list + exact + 3 * number + arguments + picked
        }
    }

    /// What the buffers of a head over such a table take.
    package static func bytes(tokens: Int, inputs: Int) -> Int { Lengths(tokens: tokens, inputs: inputs).total }

    /// Builds the reduced table from `weights`, a matrix that `takes` says yes to. All the pipelines are made here, so
    /// that encoding a guess makes nothing.
    public init(gpu: GPU, weights: WeightMatrix) throws {
        guard let exactKernel = Self.exactKernel(weights.type) else { throw MatMulError.unsupportedType(weights.type) }
        guard Self.takes(weights) else { throw MatMulError.badArguments("quick head over \(weights.name)") }
        self.exactKernel = exactKernel
        self.weights = weights
        tokens = weights.outputs
        let lengths = Lengths(tokens: tokens, inputs: weights.inputs)
        shape = Shape(runs: UInt32(lengths.runs), tokens: UInt32(tokens), bricks: UInt32(lengths.bricks),
                      kept: UInt32(Self.kept), room: UInt32(lengths.room))
        tableBytes = lengths.table
        library = try KernelLibrary(gpu: gpu, sources: ["unpack.h.metal", "quickhead.metal"], bundle: OpsKernels.bundle())
        signs = try Self.signs(runs: lengths.runs).withUnsafeBytes { try gpu.buffer(copying: $0) }
        table = try gpu.buffer(bytes: tableBytes)
        planes = try gpu.buffer(bytes: lengths.planes)
        blocks = try gpu.buffer(bytes: lengths.blocks)
        scores = try gpu.buffer(bytes: lengths.scores)
        best = try gpu.buffer(bytes: lengths.best)
        top = try gpu.buffer(bytes: lengths.number)
        histogram = try gpu.buffer(bytes: lengths.histogram)
        last = try gpu.buffer(bytes: lengths.number)
        count = try gpu.buffer(bytes: lengths.number)
        list = try gpu.buffer(bytes: lengths.list)
        arguments = try gpu.buffer(bytes: lengths.arguments)
        exact = try gpu.buffer(bytes: lengths.exact)
        picked = try gpu.buffer(bytes: lengths.picked)
        try build(gpu: gpu)
        for name in ["quick_state", "quick_top", "quick_histogram", "quick_threshold", "quick_gather",
                     "quick_arguments", exactKernel, "quick_pick"] {
            _ = try pipeline(name)
        }
        try MatMulRow.check(pipeline("quick_scan"), threads: 32)
    }

    /// Every buffer that a guess uses, besides the weights themselves.
    var buffers: [any MTLBuffer] {
        [signs, table, planes, blocks, scores, best, top, histogram, last, count, list, arguments, exact, picked]
    }

    var pipelineCount: Int { library.pipelineCount }

    /// The fixed signs of the turn: a bit a weight, set to negate.
    static func signs(runs: Int) -> [UInt32] {
        var state: UInt64 = 7
        var words = [UInt32](repeating: 0, count: runs * 8)
        for i in 0..<(runs * 256) {
            // SplitMix64.
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            if (z ^ (z >> 31)) & 1 == 1 { words[i / 32] |= 1 << (i % 32) }
        }
        return words
    }

    private func pipeline(_ name: String) throws -> any MTLComputePipelineState {
        try library.pipeline(name, constants: [:])
    }

    private func build(gpu: GPU) throws {
        let runs = Int(shape.runs)
        let chunks = min(1024, tokens)
        var perChunk = UInt32((tokens + chunks - 1) / chunks)
        var chunkCount = UInt32(chunks)
        // Only the build needs these two, so they are not noted for a residency set and are freed on return.
        let partial = try gpu.scratchBuffer(bytes: chunks * weights.inputs * 4)
        let mean = try gpu.scratchBuffer(bytes: weights.inputs * 4)
        let stream = try CommandStream(gpu: gpu)
        // The two kernels that read the table are made for its format.
        let format = [0: Int32(weights.type.rawValue)]
        let sum = try library.pipeline("quick_mean_chunks", constants: format), divide = try pipeline("quick_mean")
        let rows = try library.pipeline("quick_rows", constants: format)
        buildTimes = []
        buildTimes.append(try stream.run { e in
            e.setComputePipelineState(sum)
            e.setBuffer(weights.buffer, offset: weights.offset, index: 0)
            e.setBuffer(partial, offset: 0, index: 1)
            e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 2)
            e.setBytes(&perChunk, length: 4, index: 3)
            e.dispatchThreads(MTLSize(width: chunks, height: runs, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e.setComputePipelineState(divide)
            e.setBuffer(partial, offset: 0, index: 0)
            e.setBuffer(mean, offset: 0, index: 1)
            e.setBytes(&chunkCount, length: 4, index: 3)
            e.dispatchThreads(MTLSize(width: weights.inputs, height: 1, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        })
        buildTimes.append(try stream.run { e in
            e.setComputePipelineState(rows)
            e.setBuffer(weights.buffer, offset: weights.offset, index: 0)
            e.setBuffer(mean, offset: 0, index: 1)
            e.setBuffer(signs, offset: 0, index: 2)
            e.setBuffer(table, offset: 0, index: 3)
            e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 4)
            e.dispatchThreads(MTLSize(width: Int(shape.bricks) * 32, height: runs, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        })
    }

    private func one(_ width: Int) -> MTLSize { MTLSize(width: width, height: 1, depth: 1) }

    /// Scores every token from the reduced table for the state at `offset` of `state`, `width` floats as the output
    /// table would see them. Dispatches run one after another.
    public func encodeScan(_ e: any MTLComputeCommandEncoder, state: any MTLBuffer, offset: Int) throws {
        e.setComputePipelineState(try pipeline("quick_state"))
        e.setBuffer(state, offset: offset, index: 0)
        e.setBuffer(signs, offset: 0, index: 1)
        e.setBuffer(planes, offset: 0, index: 2)
        e.setBuffer(blocks, offset: 0, index: 3)
        e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 4)
        e.dispatchThreadgroups(one(Int(shape.runs)), threadsPerThreadgroup: one(256))
        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(try pipeline("quick_scan"))
        e.setBuffer(table, offset: 0, index: 0)
        e.setBuffer(planes, offset: 0, index: 1)
        e.setBuffer(blocks, offset: 0, index: 2)
        e.setBuffer(scores, offset: 0, index: 3)
        e.setBuffer(best, offset: 0, index: 4)
        e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 5)
        e.dispatchThreadgroups(one(Int(shape.bricks)), threadsPerThreadgroup: one(32))
        e.orderAfterEarlierDispatches()
    }

    /// Lists the candidates of the last scan.
    public func encodeChoose(_ e: any MTLComputeCommandEncoder) throws {
        func dispatch(_ name: String, _ buffers: [any MTLBuffer], shapeAt: Int?, threads: Int, group: Int) throws {
            e.setComputePipelineState(try pipeline(name))
            for (i, buffer) in buffers.enumerated() { e.setBuffer(buffer, offset: 0, index: i) }
            if let shapeAt { e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: shapeAt) }
            e.dispatchThreads(one(threads), threadsPerThreadgroup: one(group))
            e.orderAfterEarlierDispatches()
        }
        e.setThreadgroupMemoryLength(256 * 4, index: 0)
        try dispatch("quick_top", [best, top, histogram, count], shapeAt: 4, threads: 256, group: 256)
        try dispatch("quick_histogram", [scores, top, histogram], shapeAt: nil, threads: tokens, group: 256)
        try dispatch("quick_threshold", [histogram, last], shapeAt: 2, threads: 1, group: 1)
        try dispatch("quick_gather", [scores, top, last, count, list], shapeAt: 5, threads: tokens, group: 256)
        try dispatch("quick_arguments", [count, arguments], shapeAt: 2, threads: 1, group: 1)
    }

    /// Scores the listed candidates exactly against the state and picks the best.
    public func encodeExact(_ e: any MTLComputeCommandEncoder, state: any MTLBuffer, offset: Int) throws {
        e.setComputePipelineState(try pipeline(exactKernel))
        e.setBuffer(weights.buffer, offset: weights.offset, index: 0)
        e.setBuffer(state, offset: offset, index: 1)
        e.setBuffer(list, offset: 0, index: 2)
        e.setBuffer(exact, offset: 0, index: 3)
        e.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 4)
        e.dispatchThreadgroups(indirectBuffer: arguments, indirectBufferOffset: 0, threadsPerThreadgroup: one(32))
        e.orderAfterEarlierDispatches()
        e.setComputePipelineState(try pipeline("quick_pick"))
        e.setBuffer(exact, offset: 0, index: 0)
        e.setBuffer(list, offset: 0, index: 1)
        e.setBuffer(arguments, offset: 0, index: 2)
        e.setBuffer(picked, offset: 0, index: 3)
        e.dispatchThreadgroups(one(1), threadsPerThreadgroup: one(32))
        e.orderAfterEarlierDispatches()
    }

    /// One guess, whole.
    public func encode(_ e: any MTLComputeCommandEncoder, state: any MTLBuffer, offset: Int) throws {
        try encodeScan(e, state: state, offset: offset)
        try encodeChoose(e)
        try encodeExact(e, state: state, offset: offset)
    }

    private func words(_ buffer: any MTLBuffer, _ count: Int) -> [UInt32] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: UInt32.self, capacity: count), count: count))
    }

    /// The last pick; -1 when there was no candidate. The GPU must be done.
    public var pick: Int { Int(Int32(bitPattern: words(picked, 1)[0])) }
    /// The exact score of the last pick, as the whole table would give it; -infinity when there was no candidate. The GPU
    /// must be done.
    public var pickScore: Float { picked.contents().load(fromByteOffset: 4, as: Float.self) }
    /// The last candidates, in no order. The GPU must be done.
    public var candidates: [Int] { words(list, Int(words(arguments, 1)[0])).map(Int.init) }
    /// The last scan's scores. The GPU must be done.
    public var approximateScores: [Float] {
        Array(UnsafeBufferPointer(start: scores.contents().bindMemory(to: Float.self, capacity: tokens), count: tokens))
    }
    /// The reduced table's bytes, for the test of the build.
    var tableContents: UnsafeRawBufferPointer { UnsafeRawBufferPointer(start: table.contents(), count: tableBytes) }
}
