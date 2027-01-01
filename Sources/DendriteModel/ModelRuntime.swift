// What every model type does around its layers: the memory the file's tensors and the buffers lie in, kept wired for
// the GPU, and the sequence of steps, which refuses to go on after a failed one.
import DendriteGGUF
import DendriteMetal
import DendriteOps
import Foundation
import Metal

/// The file's layers as the GPU sees them, and all that a model works with, kept resident.
package final class ModelMemory {
    /// The part of the mapped file that holds the layers' tensors. All their matrices are read through it.
    package let mapped: any MTLBuffer
    /// The buffers point into the file, so it has to outlive the residency set.
    private let file: GGUFFile
    /// The lengths of all the buffers that were put on the residency set.
    package private(set) var heldBytes = 0
    /// A `Residency`, whose name a property cannot carry below macOS 15.
    private var residency: AnyObject?

    package init(gpu: GPU, file: GGUFFile, layers: Range<Int>) throws {
        self.file = file
        mapped = try Self.layerBuffer(gpu: gpu, file: file, layers: layers)
    }

    deinit {
        // The residency set holds buffers over the mapped file: renewal has to stop, and the set to leave the queue,
        // before the file can be unmapped.
        residency = nil
    }

    /// The part of the file from the first to the last tensor of these layers, in whole pages; what a last page has
    /// beyond the file reads as zero.
    package static func layerRange(file: GGUFFile, layers: Range<Int>) throws -> Range<Int> {
        var first = Int.max, end = 0
        for info in file.tensors.values where info.name.hasPrefix("blk.") {
            guard let layer = Int(info.name.dropFirst(4).prefix { $0 != "." }), layers.contains(layer) else { continue }
            let start = file.absoluteOffset(of: info)
            first = min(first, start)
            end = max(end, start + info.byteCount)
        }
        guard first < end else { throw ModelError.missingValue("tensor of any layer") }
        return WeightMatrix.wholePages(first..<end)
    }

    /// Refuses a part of the file that one buffer of this GPU cannot be over.
    package static func checkLength(_ range: Range<Int>, gpu: GPU) throws {
        guard range.count <= gpu.device.maxBufferLength else {
            throw ModelError.fileTooLarge(bytes: range.count, limit: gpu.device.maxBufferLength)
        }
    }

    /// One buffer over `layerRange`. What is left out, Metal does not wire: the header, the embedding, and other layers.
    package static func layerBuffer(gpu: GPU, file: GGUFFile, layers: Range<Int>) throws -> any MTLBuffer {
        let range = try layerRange(file: file, layers: layers)
        try checkLength(range, gpu: gpu)
        return try gpu.buffer(noCopy: UnsafeRawBufferPointer(start: file.mappingBase + range.lowerBound, count: range.count))
    }

    /// Once everything is made: refuses what is more than the GPU is meant to hold, and puts `allocations` on the
    /// stream's residency set.
    package func keepResident(gpu: GPU, stream: CommandStream, allocations: [any MTLBuffer], workingSetLimit: Int?,
                              keepResidentSeconds: TimeInterval,
                              underPressure: @escaping @Sendable () -> Bool = { KeepAlive.systemIsUnderPressure() },
                              requests: ((AnyObject) -> any ResidencyRequests)? = nil) throws {
        guard #available(macOS 15, *) else { throw ModelError.needsNewerSystem }
        // More than this and the system moves memory in and out while the model runs, or refuses it. Counted is all
        // that Metal holds for this process: the buffers over the file's tensors, the other buffers made before this,
        // and whatever was there before.
        let limit = workingSetLimit ?? Int(gpu.device.recommendedMaxWorkingSetSize)
        let held = gpu.device.currentAllocatedSize
        guard held <= limit else { throw ModelError.tooLargeForMemory(bytes: held, limit: limit) }
        // Without this the system wires the memory anew for a command buffer that follows a pause.
        residency = try Residency(gpu: gpu, stream: stream, allocations: allocations,
                                  keepResidentSeconds: keepResidentSeconds, underPressure: underPressure,
                                  requests: requests)
        heldBytes = allocations.reduce(0) { $0 + $1.length }
    }

    package var keepAlive: KeepAlive? {
        guard #available(macOS 15, *) else { return nil }
        return (residency as? Residency)?.keepAlive
    }
}

/// Where a model's one sequence stands: checks a step's tokens, runs it, and after a step that failed or gave scores
/// that are no numbers refuses every further one until `reset()`.
package final class StepSequence {
    /// How many tokens have been read.
    package private(set) var position = 0
    /// A step failed after it may have changed what the model remembers.
    package private(set) var failed = false
    /// The last successful step: where it began, how many tokens it had, and how many of them stand.
    private var last: (start: Int, rows: Int, kept: Int)?
    private let steps = StepCount()

    package init() {}

    /// The ranges a model can be made with. The upper ends are far beyond any use; they keep the sizes of the buffers
    /// from overflowing.
    package static func checkSizes(contextTokens: Int, maxRows: Int, maxGuesses: Int) throws {
        guard (1...1 << 22).contains(contextTokens), (1...1 << 16).contains(maxRows),
              (0...4096).contains(maxGuesses) else {
            throw ModelError.badSettings(
                "a context holds 1 to 4194304 tokens, a step 1 to 65536, and 0 to 4096 are guesses")
        }
    }

    /// How many rows of a step over `tokens` are scored; throws for a step that cannot be taken.
    package func scoredRows(_ tokens: [Int32], _ scores: ScoredRows, maxRows: Int, contextTokens: Int,
                            vocabulary: Int) throws -> Int {
        guard !failed else { throw ModelError.needsReset }
        let rows = tokens.count
        guard rows > 0 else { throw ModelError.emptyStep }
        guard rows <= maxRows else { throw ModelError.tooManyTokens(tokens: rows, maxRows: maxRows) }
        guard position + rows <= contextTokens else {
            throw ModelError.contextFull(tokens: position + rows, capacity: contextTokens)
        }
        if let bad = tokens.first(where: { $0 < 0 || Int($0) >= vocabulary }) {
            throw ModelError.unknownToken(bad)
        }
        return switch scores {
        case .none: 0
        case .last: 1
        case .all: rows
        }
    }

    /// Runs a step that `scoredRows` let through: `body` encodes and runs it, and its last `scored` rows are in
    /// `output` afterwards. A body that throws may have left the model's memory half written.
    package func run(rows: Int, scored: Int, output: OutputTable, vocabulary: Int, keepAlive: KeepAlive?,
                     _ body: () throws -> GPUTime) throws -> StepResult {
        try output.reserve(rows: scored)
        // No renewal of residency while the step's commands keep the memory themselves.
        keepAlive?.stepBegan()
        defer { keepAlive?.stepEnded() }
        steps.value += 1
        // Set until the step has gone through.
        failed = true
        let time = try body()
        let top = output.topTokens(count: scored)
        // The GPU names no token (-1) for a row with a NaN. An infinite score beats all others, so it is the pick's.
        // The same went into what the model remembers, so that is no better than the scores.
        let values = output.scores.contents().bindMemory(to: Float.self, capacity: scored * vocabulary)
        if top.enumerated().contains(where: { row, pick in
            pick < 0 || !values[row * vocabulary + Int(pick)].isFinite
        }) {
            throw ModelError.unusableScores
        }
        failed = false
        let start = position
        position = start + rows
        last = (start, rows, rows)
        return StepResult(topTokens: top, time: time, table: scored > 0 ? output.scores : nil,
                          vocabulary: vocabulary, steps: steps)
    }

    /// Keeps the first `accepted` tokens of the last step, of which at most `maxGuesses` can go, and gives the new
    /// position. The caller has its layers forget the rest.
    package func keep(_ accepted: Int, maxGuesses: Int) throws -> Int {
        guard let last, !failed else { throw ModelError.nothingToKeep }
        let allowed = min(max(0, last.rows - maxGuesses), last.kept)...last.kept
        guard allowed.contains(accepted) else { throw ModelError.cannotKeep(accepted: accepted, allowed: allowed) }
        position = last.start + accepted
        self.last?.kept = accepted
        return position
    }

    /// The model was put at `position` without a step: there is no last step to keep from, and none failed.
    package func move(to position: Int) {
        precondition(position >= 0, "no position before the first token")
        self.position = position
        last = nil
        failed = false
    }

    package func reset() {
        position = 0
        last = nil
        failed = false
    }
}
