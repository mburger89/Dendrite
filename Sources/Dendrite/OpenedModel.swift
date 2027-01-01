import DendriteGGUF
import DendriteInterface
import DendriteLlama
import DendriteMetal
import DendriteModel
import DendriteQwen
import Foundation

/// An open file as a session works with it. Letting go of it closes it: the model stops renewing its hold on the
/// memory and waits for a renewal that is running, then its buffers go and the file is unmapped. The vocabulary lives
/// on by itself. Metal frees some of it only when the autorelease pool around the last reference is drained.
package final class OpenedModel {
    let vocabulary: FileVocabulary, tokenizer: Tokenizer, model: any StatefulModel, support: Support, contextTokens: Int
    /// The mapped file, which the model holds. Weak, so that a test can see it go with the model.
    private(set) weak var file: GGUFFile?

    /// The model and the checkpoints, which the session allocates.
    var memoryBytes: Int { Support.clamped(model.heldBytes.addingReportingOverflow(support.checkpointBytes)) }

    /// `onProgress` gets 0 to 1; false gives up, and then nothing is held. `gpu`, `stream` and `workingSetLimit` are
    /// for tests that put their own in; nil is what Metal recommends for this GPU.
    package init(_ url: URL, _ options: DendriteOptions, gpu: GPU? = nil, workingSetLimit: Int? = nil,
                 stream: ((GPU) throws -> CommandStream)? = nil,
                 onProgress: (Double) -> Bool) throws(DendriteProblem) {
        do {
            // What Metal autoreleases on the way is gone when this returns, also after a failure.
            let opened = try autoreleasepool {
                try Self.open(url, options, gpu: gpu, workingSetLimit: workingSetLimit, stream: stream,
                              onProgress: onProgress)
            }
            (vocabulary, tokenizer, model, support) = (opened.vocabulary, opened.tokenizer, opened.model, opened.support)
            file = opened.file
        } catch {
            throw problem(error)
        }
        contextTokens = options.contextTokens
    }

    private struct Parts {
        let vocabulary: FileVocabulary, tokenizer: Tokenizer, model: any StatefulModel, support: Support
        let file: GGUFFile
    }

    private static func open(_ url: URL, _ options: DendriteOptions, gpu: GPU?, workingSetLimit: Int?,
                             stream: ((GPU) throws -> CommandStream)?,
                             onProgress: (Double) -> Bool) throws -> Parts {
        func report(_ value: Double) throws {
            guard onProgress(value) else { throw DendriteProblem(.stopped, "Loading was stopped.") }
        }
        try report(0)
        // As `check` does: on a Mac that cannot run Dendrite, the answer does not depend on the file.
        let gpu = try gpu ?? GPU()
        guard gpu.hasAccelerators else { throw ModelError.needsNewerSystem }
        let file = try GGUFFile(url: url)
        let support = try Support(file: file, options: options, gpu: gpu, workingSetLimit: workingSetLimit)
        try requireRoom(for: support.gpuBytes, gpu: gpu,
                        limit: workingSetLimit ?? Int(gpu.device.recommendedMaxWorkingSetSize))
        let tokenizer = try Tokenizer(file: file)
        try report(0.05)

        // Before the model is made: it asks the GPU to hold the file, which could load it in one go that can neither
        // be shown nor given up.
        var stopped: (any Error)?
        _ = try file.pageIn(pageRanges(file: file, support: support)) { done, total in
            do {
                try report(min(0.9, 0.05 + 0.85 * Double(done) / Double(total)))
                return true
            } catch {
                stopped = error
                return false
            }
        }
        if let stopped { throw stopped }

        let commands = try stream?(gpu) ?? CommandStream(gpu: gpu)
        let model: any StatefulModel = switch support.kind {
        case .qwen(_, let guessing):
            try QwenModel(gpu: gpu, file: file, contextTokens: options.contextTokens, maxRows: support.maxRows,
                          maxGuesses: support.maxGuesses, stream: commands, guessing: guessing)
        case .plain:
            try LlamaModel(gpu: gpu, file: file, contextTokens: options.contextTokens, maxRows: support.maxRows,
                           maxGuesses: support.maxGuesses, stream: commands)
        }
        try report(1)
        return Parts(vocabulary: FileVocabulary(tokenizer, file: file), tokenizer: tokenizer, model: model,
                     support: support, file: file)
    }

    /// Refuses a model that does not fit beside what Metal holds for this process already, before its file is read in.
    /// Metal can count what was let go for a moment longer, so where it does not fit it looks again for a second.
    private static func requireRoom(for bytes: Int, gpu: GPU, limit: Int) throws {
        let end = SuspendingClock.now + .seconds(1)
        while true {
            let held = gpu.device.currentAllocatedSize
            guard Support.clamped(held.addingReportingOverflow(bytes)) > limit else { return }
            guard SuspendingClock.now < end else { throw noRoom(for: bytes, beside: held, limit: limit) }
            Thread.sleep(forTimeInterval: 0.02)
        }
    }

    /// The parts of the file to bring into memory: what the GPU will hold, and the word table, which steps read from
    /// the file.
    static func pageRanges(file: GGUFFile, support: Support) throws -> [Range<Int>] {
        let outputTensor = switch support.kind {
        case .qwen(let configuration, _): configuration.outputTensor
        case .plain(let configuration): configuration.outputTensor
        }
        let tensors = try [outputTensor, "token_embd.weight"].map { name in
            let info = try file.tensor(name), start = file.absoluteOffset(of: info)
            return start..<start + info.byteCount
        }
        return support.buffers + tensors
    }
}
