import Accelerate
import Foundation
import Metal
import Testing
import os
import DendriteGGUF
@testable import DendriteMetal
@testable import DendriteOps
@testable import DendriteQwen

private let vocabulary = TinyModel.vocabulary

private func tokens(_ range: Range<Int>) -> [Int32] {
    range.map { Int32(($0 &* 7919 &+ 3) % vocabulary) }
}

private func relativeError(_ ours: [Float], _ reference: [Float]) -> Float {
    guard ours.count == reference.count else { return .infinity }
    let difference = vDSP.sumOfSquares(vDSP.subtract(ours, reference))
    return (difference / max(vDSP.sumOfSquares(reference), .leastNormalMagnitude)).squareRoot()
}

private final class Fail {
    var next = false
}

/// Stands between a model and its residency set: counts what is asked and passes it on.
final class Spy: ResidencyRequests {
    private struct State: @unchecked Sendable {
        var set: AnyObject?
        var requests = 0, ends = 0
    }
    /// The set is called under this lock only.
    private let state = OSAllocatedUnfairLock(initialState: State())
    var requests: Int { state.withLock { $0.requests } }
    var ends: Int { state.withLock { $0.ends } }

    func watch(_ set: AnyObject) -> Spy {
        state.withLockUnchecked { $0.set = set }
        return self
    }
    func holds(_ buffer: any MTLBuffer) -> Bool {
        state.withLockUnchecked {
            guard #available(macOS 15, *), let set = $0.set as? any MTLResidencySet else { return false }
            return set.containsAllocation(buffer)
        }
    }
    func request() {
        state.withLock {
            $0.requests += 1
            if #available(macOS 15, *) { ($0.set as? any MTLResidencySet)?.requestResidency() }
        }
    }
    func end() {
        state.withLock {
            $0.ends += 1
            if #available(macOS 15, *) { ($0.set as? any MTLResidencySet)?.endResidency() }
        }
    }
}

/// Waits until it is so, for at most 10 s: a busy machine fires timers late.
private func eventually(_ condition: () -> Bool) -> Bool {
    for _ in 0..<1000 where !condition() { Thread.sleep(forTimeInterval: 0.01) }
    return condition()
}

/// The whole model on a narrow made-up one.
@Suite(.serialized) struct QwenModelTests {
    private let gpu: GPU
    private let file: GGUFFile
    private let tiny = TinyModel(seed: 11)

    init() throws {
        gpu = try GPU()
        file = try tiny.open()
    }

    private func model(context: Int = 600, maxRows: Int = 512, maxGuesses: Int = 7) throws -> QwenModel {
        try QwenModel(gpu: gpu, file: file, contextTokens: context, maxRows: maxRows, maxGuesses: maxGuesses)
    }

    /// Reads the tokens in steps of `size` and gives the scores after the last one.
    private func read(_ model: QwenModel, _ tokens: [Int32], size: Int = 512) throws -> [Float] {
        try readWithTop(model, tokens, size: size).scores
    }

    private func readWithTop(_ model: QwenModel, _ tokens: [Int32],
                             size: Int) throws -> (scores: [Float], top: [Int32]) {
        var scores: [Float] = [], top: [Int32] = []
        for first in stride(from: 0, to: tokens.count, by: size) {
            let end = min(first + size, tokens.count)
            let result = try model.step(Array(tokens[first..<end]), scores: end == tokens.count ? .last : .none)
            #expect(result.topTokens.count == (end == tokens.count ? 1 : 0))
            if end == tokens.count { (scores, top) = (Array(result.scores(row: 0)), result.topTokens) }
        }
        return (scores, top)
    }

    @Test func configurationIsReadFromTheFile() throws {
        let configuration = try model().configuration
        #expect(configuration.heads == .qwen27B)
        #expect(configuration.layers == 3)
        #expect(configuration.width == TinyModel.width)
        #expect(configuration.vocabulary == vocabulary)
        #expect(!configuration.isAttention(layer: 0) && configuration.isAttention(layer: 2))
    }

    /// A file without `output.weight` scores with its word table: the same numbers as a file that holds a copy of the
    /// table under that name.
    @Test(arguments: [false, true])
    func theWordTableScoresAsACopyOfItDoes(guessing: Bool) throws {
        var tied = TinyModel(seed: 11, guessing: guessing)
        tied.tensors["output.weight"] = nil
        var copied = tied
        copied.tensors["output.weight"] = copied.tensors["token_embd.weight"]
        let files = try [tied.open(), copied.open()]
        let runs = try files.map { file in
            let model = try QwenModel(gpu: gpu, file: file, contextTokens: 600, guessing: guessing ? .full : nil)
            let many = try model.step(tokens(0..<40), scores: .all)
            var scores = (0..<40).map { Array(many.scores(row: $0)) }
            var picks = many.topTokens
            let one = try model.step(tokens(40..<41), scores: .last)
            scores.append(Array(one.scores(row: 0)))
            picks += one.topTokens
            if guessing { picks += try model.draft(after: one.topTokens[0], count: 4) }
            return (scores: scores, picks: picks)
        }
        #expect(runs[0].scores == runs[1].scores)
        #expect(runs[0].picks == runs[1].picks)
        #expect(runs[0].picks.count == (guessing ? 45 : 41))
    }

    @Test(arguments: bothSizes)
    func bothPairsOfHeadCountsAreAccepted(heads: HeadCounts) throws {
        let file = try TinyModel(seed: 11, heads: heads).open()
        #expect(try QwenConfiguration(file: file).heads == heads)
    }

    /// A pair nobody tried is refused by name, before anything runs.
    @Test func refusesUntriedHeadCounts() throws {
        func refuses(_ key: String, expected: Int, found: Int, _ integers: [String: Int]) throws {
            try self.refuses(QwenError.unsupportedValue(key: "qwen35.\(key)", expected: expected, found: found)) {
                $0.integers.merge(integers) { $1 }
            }
        }
        try refuses("ssm.time_step_rank", expected: 48, found: 32,
                    ["attention.head_count": 24, "ssm.time_step_rank": 32])
        try refuses("ssm.time_step_rank", expected: 32, found: 48,
                    ["attention.head_count": 16, "ssm.time_step_rank": 48])
        try refuses("attention.head_count", expected: 24, found: 32,
                    ["attention.head_count": 32, "ssm.time_step_rank": 64])
        try refuses("ssm.inner_size", expected: 6144, found: 4096, ["ssm.inner_size": 4096])
        try refuses("ssm.inner_size", expected: 4096, found: 6144,
                    ["attention.head_count": 16, "ssm.time_step_rank": 32, "ssm.inner_size": 6144])
        let message = "\(QwenError.unsupportedValue(key: "qwen35.attention.head_count", expected: 24, found: 32))"
        #expect(message.contains("qwen35.attention.head_count is 32") && message.contains("16 or 24"), "\(message)")
    }

    /// Two models of different sizes in one process, stepped in turns, each as it is alone.
    @Test func modelsOfBothSizesInTurns() throws {
        let files = try bothSizes.map { try TinyModel(seed: 11, heads: $0).open() }
        func load(_ file: GGUFFile) throws -> QwenModel {
            try QwenModel(gpu: gpu, file: file, contextTokens: 600)
        }
        let steps = [tokens(0..<40), tokens(40..<41), tokens(41..<49), tokens(49..<50)]
        let alone = try files.map { file in
            let model = try load(file)
            return try steps.map { Array(try model.step($0, scores: .last).scores(row: 0)) }
        }
        let models = try files.map(load)
        for (step, tokens) in steps.enumerated() {
            for (index, model) in models.enumerated() {
                let scores = Array(try model.step(tokens, scores: .last).scores(row: 0))
                #expect(scores == alone[index][step], "\(bothSizes[index]), step \(step)")
            }
        }
        // And the smaller one agrees with itself over other step sizes, as the larger does below.
        for (index, file) in files.enumerated() {
            let whole = try read(load(file), tokens(0..<50))
            #expect(relativeError(try read(load(file), tokens(0..<50), size: 7), whole) < 1e-3, "\(bothSizes[index])")
        }
    }

    /// Prompts that fill one step of 512 exactly, go one token over it, and go a few over it.
    @Test(arguments: [512, 513, 520])
    func batchSizesAgree(length: Int) throws {
        let prompt = tokens(0..<length)
        let whole = try readWithTop(model(), prompt, size: 512)
        for size in [511, 7, 1] {
            let other = try readWithTop(model(), prompt, size: size)
            let error = relativeError(other.scores, whole.scores)
            print("\(length) tokens in steps of \(size): error \(error)")
            #expect(error < 1e-3, "steps of \(size): \(error)")
            #expect(other.top == whole.top, "steps of \(size)")
        }
    }

    /// The multiplies' pipelines and buffers are made at load, so that no step waits for them.
    @Test(arguments: [(1, ScoredRows.last), (5, .last), (5, .all), (512, .last)])
    func theFirstStepMakesNoPipelineOrBuffer(rows: Int, scores: ScoredRows) throws {
        let model = try model()
        let made = model.matmul.made
        _ = try model.step(tokens(0..<rows), scores: scores)
        #expect(model.matmul.made == made, "\(rows) rows made \(model.matmul.made - made)")
    }

    /// The embedding and the output table against plain Swift, and the GPU's pick against the scores it picked from.
    @Test func endsMatchSwiftAndTheTopTokenIsTheLargestScore() throws {
        let model = try model()
        let prompt = tokens(0..<40)
        let width = TinyModel.width, rows = prompt.count
        let embedded = try gpu.buffer(bytes: rows * width * 4), trunk = try gpu.buffer(bytes: rows * width * 4)
        model.taps = [-1: embedded, 2: trunk]
        let result = try model.step(prompt, scores: .all)
        func floats(_ buffer: any MTLBuffer, row: Int) -> [Float] {
            let start = (buffer.contents() + row * width * 4).bindMemory(to: Float.self, capacity: width)
            return Array(UnsafeBufferPointer(start: start, count: width))
        }
        let table = tiny.values("token_embd.weight"), output = tiny.values("output.weight")
        let weight = tiny.values("output_norm.weight")
        #expect(result.topTokens.count == rows)
        for row in 0..<rows {
            let token = Int(prompt[row])
            #expect(floats(embedded, row: row) == Array(table[token * width..<(token + 1) * width]))
            let x = floats(trunk, row: row)
            let scale = 1 / (vDSP.meanSquare(x) + 1e-6).squareRoot()
            let normed = vDSP.multiply(scale, vDSP.multiply(x, weight))
            var expected = [Float](repeating: 0, count: vocabulary)
            vDSP_mmul(output, 1, normed, 1, &expected, 1, vDSP_Length(vocabulary), 1, vDSP_Length(width))
            let scores = Array(result.scores(row: row))
            #expect(relativeError(scores, expected) < 2e-3, "row \(row): \(relativeError(scores, expected))")
            let best = scores.indices.max { scores[$0] < scores[$1] } ?? 0
            #expect(result.topTokens[row] == Int32(best), "row \(row)")
        }
        // The same tokens scored only at the end give the last row's answer.
        model.reset()
        let last = try model.step(prompt, scores: .last)
        #expect(last.topTokens == [result.topTokens[rows - 1]])
        model.reset()
        #expect(try model.step(prompt, scores: .none).topTokens.isEmpty)
    }

    @Test(arguments: 1...8)
    func keepEqualsNeverRead(kept: Int) throws {
        let prompt = tokens(0..<40), round = tokens(100..<108), next = tokens(200..<201)
        let model = try model()
        _ = try model.step(prompt, scores: .none)
        _ = try model.step(round, scores: .all)
        try model.keep(kept)
        #expect(model.position == 40 + kept)
        let after = try read(model, next)

        let other = try self.model()
        _ = try other.step(prompt, scores: .none)
        _ = try other.step(Array(round[0..<kept]), scores: .none)
        let error = relativeError(after, try read(other, next))
        #expect(error < 1e-3, "after keep(\(kept)): \(error)")
    }

    /// The keep tests compare scores, so they are worth something only if a token more or less in the history shows
    /// in the scores of the next one.
    @Test(arguments: [5, 8])
    func keepOfFewerTokensCanBeTold(others: Int) throws {
        let prompt = tokens(0..<40), round = tokens(100..<108), next = tokens(200..<201)
        let model = try model()
        _ = try model.step(prompt, scores: .none)
        _ = try model.step(round, scores: .all)
        try model.keep(4)
        let after = try read(model, next)

        let other = try self.model()
        _ = try other.step(prompt, scores: .none)
        _ = try other.step(Array(round[0..<others]), scores: .none)
        let error = relativeError(after, try read(other, next))
        print("4 kept against \(others): difference \(error)")
        #expect(error > 1e-2, "4 tokens of a step against \(others): \(error)")
    }

    /// Nothing is kept of a step that has steps before it, whose own last rows are still waiting to be applied.
    @Test func keepNothingOfALaterStep() throws {
        let prompt = tokens(0..<30), round = tokens(100..<107), next = tokens(200..<201)
        let model = try model()
        _ = try model.step(prompt, scores: .last)
        _ = try model.step(round, scores: .all)
        try model.keep(0)
        #expect(model.position == 30)
        let after = try read(model, next)

        let other = try self.model()
        _ = try other.step(prompt, scores: .none)
        #expect(relativeError(after, try read(other, next)) < 1e-3)
        let all = try self.model()
        _ = try all.step(prompt + round, scores: .none)
        #expect(relativeError(after, try read(all, next)) > 1e-2)
    }

    @Test func twoRoundsOfStepAndKeep() throws {
        let prompt = tokens(0..<40), first = tokens(100..<108), second = tokens(300..<308), next = tokens(200..<201)
        let model = try model()
        _ = try model.step(prompt, scores: .none)
        _ = try model.step(first, scores: .all)
        try model.keep(3)
        _ = try model.step(second, scores: .all)
        try model.keep(2)
        #expect(model.position == 45)
        let after = try read(model, next)

        let other = try self.model()
        _ = try other.step(prompt + Array(first[0..<3]) + Array(second[0..<2]), scores: .none)
        #expect(relativeError(after, try read(other, next)) < 1e-3)
    }

    /// With no guesses, only the whole of a step can be kept.
    @Test func noGuesses() throws {
        let prompt = tokens(0..<30), round = tokens(100..<108), next = tokens(200..<201)
        let model = try model(maxGuesses: 0)
        _ = try model.step(prompt, scores: .last)
        #expect(try model.step(round, scores: .all).topTokens.count == round.count)
        #expect(throws: QwenError.cannotKeep(accepted: 7, allowed: 8...8)) { try model.keep(7) }
        try model.keep(8)
        let middle = try read(model, next)
        #expect(throws: QwenError.cannotKeep(accepted: 0, allowed: 1...1)) { try model.keep(0) }
        let after = try read(model, tokens(201..<202))

        let other = try self.model()
        #expect(relativeError(middle, try read(other, prompt + round + next)) < 1e-3)
        #expect(relativeError(after, try read(other, tokens(201..<202))) < 1e-3)
    }

    /// Only `maxGuesses` rows of a step can go, and what is gone does not come back.
    @Test func keepOfALongStepAndItsLimits() throws {
        let model = try model()
        #expect(throws: QwenError.nothingToKeep) { try model.keep(0) }
        _ = try model.step(tokens(0..<30), scores: .last)
        #expect(throws: QwenError.cannotKeep(accepted: 22, allowed: 23...30)) { try model.keep(22) }
        #expect(throws: QwenError.cannotKeep(accepted: 31, allowed: 23...30)) { try model.keep(31) }
        try model.keep(27)
        try model.keep(23)
        #expect(throws: QwenError.cannotKeep(accepted: 24, allowed: 23...23)) { try model.keep(24) }
        #expect(model.position == 23)
        let after = try read(model, tokens(200..<201))
        let other = try self.model()
        _ = try other.step(tokens(0..<23), scores: .none)
        #expect(relativeError(after, try read(other, tokens(200..<201))) < 1e-3)
    }

    @Test func resetEqualsNew() throws {
        let model = try model()
        let first = try read(model, tokens(0..<20), size: 7)
        _ = try model.step(tokens(300..<340), scores: .all)
        model.reset()
        #expect(model.position == 0)
        #expect(try read(model, tokens(0..<20), size: 7) == first)
    }

    @Test func rejectsTooLongAndEmpty() throws {
        let model = try model(context: 30, maxRows: 16)
        #expect(throws: QwenError.emptyStep) { _ = try model.step([], scores: .last) }
        #expect(throws: QwenError.tooManyTokens(tokens: 17, maxRows: 16)) {
            _ = try model.step(tokens(0..<17), scores: .last)
        }
        #expect(throws: QwenError.unknownToken(Int32(vocabulary))) {
            _ = try model.step([Int32(vocabulary)], scores: .last)
        }
        #expect(throws: QwenError.unknownToken(-1)) { _ = try model.step([-1], scores: .last) }
        _ = try model.step(tokens(0..<16), scores: .none)
        #expect(throws: QwenError.contextFull(tokens: 31, capacity: 30)) {
            _ = try model.step(tokens(16..<31), scores: .last)
        }
        #expect(model.position == 16)
        // Nothing refused has touched the model.
        let after = try read(model, tokens(16..<30), size: 16)
        let other = try self.model(context: 30, maxRows: 16)
        #expect(try read(other, tokens(0..<30), size: 16) == after)
    }

    /// The file made wrong in one way is refused, with exactly this error.
    private func refuses<Failure: Error>(_ expected: Failure, _ change: (inout TinyModel) -> Void) throws {
        var wrong = tiny
        change(&wrong)
        let file = try wrong.open()
        let error = #expect(throws: Failure.self, "\(expected)") {
            _ = try QwenModel(gpu: gpu, file: file, contextTokens: 16)
        }
        if let error { #expect("\(error)" == "\(expected)") }
    }

    @Test func rejectsWrongShapes() throws {
        let width = TinyModel.width
        func wrong(_ tensor: String, _ expected: [Int], _ found: [Int]) -> QwenError {
            .wrongShape(tensor: tensor, expected: expected, found: found)
        }
        try refuses(wrong("output.weight", [width, vocabulary], [32, vocabulary])) {
            $0.add("output.weight", [32, vocabulary], -1...1)
        }
        try refuses(wrong("output_norm.weight", [width], [32])) { $0.add("output_norm.weight", [32], -1...1) }
        try refuses(wrong("token_embd.weight", [width, 0], [32, vocabulary])) {
            $0.add("token_embd.weight", [32, vocabulary], -1...1)
        }
        try refuses(DeltaNetLayerError.wrongShape(tensor: "blk.0.ssm_out.weight", expected: [6144, width],
                                                  found: [6144, 32])) {
            $0.add("blk.0.ssm_out.weight", [6144, 32], -1...1)
        }
        try refuses(DeltaNetError.badTensor("blk.1.ssm_a")) { $0.add("blk.1.ssm_a", [47], -1...1) }
        try refuses(AttentionLayerError.wrongShape(tensor: "blk.2.attn_q.weight", expected: [width, 12288],
                                                   found: [width, 6144])) {
            $0.add("blk.2.attn_q.weight", [width, 6144], -1...1)
        }
        try refuses(GGUFError.missingTensor("blk.2.attn_v.weight")) { $0.tensors["blk.2.attn_v.weight"] = nil }
        try refuses(QwenError.unsupportedValue(key: "qwen35.attention.head_count", expected: 24, found: 12)) {
            $0.integers["attention.head_count"] = 12
        }
        try refuses(QwenError.missingValue("qwen35.embedding_length")) { $0.integers["embedding_length"] = nil }
    }

    /// A file with more layers than its metadata counts would be read as a smaller model than it is.
    @Test func rejectsABlockCountSmallerThanTheFilesLayers() throws {
        try refuses(QwenError.tensorsBeyondBlockCount(index: 2, blockCount: 2)) { $0.integers["block_count"] = 2 }
    }

    /// One score that is not a number, in the first or the last of the chunks the search is cut into.
    @Test(arguments: [0, TinyModel.vocabulary - 1], [ScoredRows.last, .all])
    func aScoreThatIsNotANumberFailsTheStep(token: Int, scores: ScoredRows) throws {
        var bad = tiny
        let at = token * TinyModel.width * 4
        var tensor = try #require(bad.tensors["output.weight"])
        withUnsafeBytes(of: Float.nan) { tensor.data.replaceSubrange(at..<at + 4, with: $0) }
        bad.tensors["output.weight"] = tensor
        let model = try QwenModel(gpu: gpu, file: bad.open(), contextTokens: 64)
        #expect(throws: QwenError.unusableScores) { _ = try model.step(tokens(0..<20), scores: scores) }
        #expect(model.position == 0)
        #expect(throws: QwenError.nothingToKeep) { try model.keep(0) }
        #expect(throws: QwenError.needsReset) { _ = try model.step(tokens(0..<1), scores: .none) }
        model.reset()
        _ = try model.step(tokens(0..<20), scores: .none)
    }

    @Test func scoresOfAnOlderStepCannotBeRead() async throws {
        let result = await #expect(processExitsWith: .failure, observing: [\.standardErrorContent]) {
            let model = try QwenModel(gpu: GPU(), file: TinyModel(seed: 11).open(), contextTokens: 64)
            let older = try model.step([1, 2, 3], scores: .last)
            _ = try model.step([4], scores: .last)
            _ = older.scores(row: 0)
        }
        let message = String(decoding: result?.standardErrorContent ?? [], as: UTF8.self)
        #expect(message.contains("older step"), "\(message)")
    }

    /// What does not run leaves the last step's scores as they were.
    @Test func scoresStayReadableUntilTheNextStepRuns() throws {
        let model = try model()
        let result = try model.step(tokens(0..<10), scores: .last)
        let first = Array(result.scores(row: 0))
        #expect(throws: QwenError.emptyStep) { _ = try model.step([], scores: .last) }
        try model.keep(9)
        model.reset()
        #expect(Array(result.scores(row: 0)) == first)
    }

    /// Metal is given the layers' tensors and the output table, not the rest of the file: not the embedding, whose rows
    /// are copied out as they are needed, and not the layer that guesses, which nothing here runs.
    @Test func metalHoldsOnlyTheTensorsTheGPUReads() throws {
        var guessing = tiny
        guessing.integers["block_count"] = 4
        guessing.integers["nextn_predict_layers"] = 1
        guessing.add("blk.3.nextn.eh_proj.weight", [1024, 1024], -1...1)
        let file = try guessing.open()
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 64)
        let read = file.tensors.values.filter { $0.name.hasPrefix("blk.") && !$0.name.hasPrefix("blk.3.") }
            .reduce(0) { $0 + $1.byteCount }
        let table = try file.tensor("output.weight").byteCount
        // Whole pages at both ends of both, and the tensors' alignment.
        let slack = 4 * Int(getpagesize()) + 32 * file.tensors.count
        #expect(model.fileBytesForGPU >= read + table)
        #expect(model.fileBytesForGPU <= read + table + slack, "\(model.fileBytesForGPU) for \(read + table)")
        _ = try model.step(tokens(0..<20), scores: .last)
        // The same answer as without the extra layer.
        let plain = try self.model(context: 64)
        #expect(try pick(model, tokens(20..<21)) == pick(plain, tokens(0..<21)))
    }

    private func pick(_ model: QwenModel, _ tokens: [Int32]) throws -> [Int32] {
        try model.step(tokens, scores: .last).topTokens
    }

    /// A residency set left on the queue would keep the buffer over a file that is no longer mapped.
    @Test func aModelThatGoesTakesItsResidencySetOffTheQueue() throws {
        let stream = try CommandStream(gpu: gpu)
        do {
            let model = try QwenModel(gpu: gpu, file: file, contextTokens: 16, maxRows: 16, maxGuesses: 7,
                                      stream: stream)
            _ = try model.step(tokens(0..<4), scores: .last)
            #expect(stream.residencySets == 1)
        }
        #expect(stream.residencySets == 0)
    }

    /// The set holds buffers over the file: it has to be off the queue before the file can be unmapped.
    @Test func theResidencySetLeavesTheQueueBeforeTheFileGoes() throws {
        let stream = try CommandStream(gpu: gpu)
        weak var mapped: GGUFFile?
        var mappedAtRemoval: Bool?
        stream.willStopKeepingResident = { mappedAtRemoval = mapped != nil }
        var model: QwenModel?
        do {
            let own = try tiny.open()
            mapped = own
            model = try QwenModel(gpu: gpu, file: own, contextTokens: 16, maxRows: 16, maxGuesses: 7, stream: stream)
        }
        #expect(model != nil && mapped != nil, "only the model holds the file now")
        model = nil
        #expect(mappedAtRemoval == true)
        #expect(mapped == nil)
    }

    private func watched(keepResidentSeconds: TimeInterval = 180, pressed: Bool = false,
                         spy: Spy = Spy()) throws -> QwenModel {
        try QwenModel(gpu: gpu, file: file, contextTokens: 64, maxRows: 32, maxGuesses: 7,
                      stream: CommandStream(gpu: gpu), keepResidentSeconds: keepResidentSeconds,
                      underPressure: { pressed }, residencyRequests: { spy.watch($0) })
    }

    /// What the GPU does not use for a second or two is taken off it, so after its load and its steps a model asks to
    /// keep it, for a limited time.
    @Test func residencyIsRenewedAfterTheLoadAndEachStepForTheSetTime() throws {
        let spy = Spy()
        let model = try watched(spy: spy)
        #expect(model.keepResidentSeconds == 180)
        let keepAlive = try #require(model.keepAlive)
        #expect(spy.requests == 1, "at the load")
        #expect(eventually { spy.requests >= 2 })
        _ = try model.step(tokens(0..<4), scores: .last)
        let first = spy.requests
        #expect(eventually { spy.requests > first })
        model.reset()
        let second = spy.requests
        #expect(eventually { spy.requests > second }, "a reset model is still in use")

        model.keepResidentSeconds = 0.7
        _ = try model.step(tokens(0..<4), scores: .last)
        #expect(eventually { !keepAlive.isRenewing })
        #expect(spy.ends == 1)
        let ended = spy.requests
        Thread.sleep(forTimeInterval: 1.2)
        #expect(spy.requests == ended, "over after the set time")

        model.keepResidentSeconds = 0
        _ = try model.step(tokens(0..<4), scores: .last)
        #expect(!keepAlive.isRenewing && spy.requests == ended, "off")
    }

    @Test(arguments: [(0.0, false), (180.0, true)])
    func nothingIsAskedAtTheLoadWhenOffOrUnderPressure(seconds: Double, pressed: Bool) throws {
        let spy = Spy()
        let model = try watched(keepResidentSeconds: seconds, pressed: pressed, spy: spy)
        #expect(model.keepAlive?.isRenewing == false)
        #expect(spy.requests == 0 && spy.ends == 0)
    }

    /// The multiplies make their halves themselves, so they are added to the set by name.
    @Test func theSetHoldsTheMultipliesOwnBuffers() throws {
        let spy = Spy()
        let model = try watched(spy: spy)
        let own = model.matmul.ownBuffers
        #expect(!own.isEmpty)
        for buffer in own { #expect(spy.holds(buffer)) }
    }

    @Test func renewalEndsWithTheModelAndDoesNotHoldIt() throws {
        weak var model: QwenModel?
        weak var keepAlive: KeepAlive?
        do {
            let made = try self.model(context: 64)
            _ = try made.step(tokens(0..<4), scores: .last)
            (model, keepAlive) = (made, made.keepAlive)
            #expect(keepAlive != nil)
        }
        #expect(model == nil)
        for _ in 0..<100 where keepAlive != nil { Thread.sleep(forTimeInterval: 0.01) }
        #expect(keepAlive == nil)
    }

    @Test func rejectsAModelThatDoesNotFitTheWorkingSet() throws {
        do {
            _ = try QwenModel(gpu: gpu, file: file, contextTokens: 16, maxRows: 16, maxGuesses: 7,
                              stream: CommandStream(gpu: gpu), workingSetLimit: 1_000_000)
            Issue.record("a model over the limit was made")
        } catch QwenError.tooLargeForMemory(let bytes, let limit) {
            #expect(limit == 1_000_000 && bytes > file.mappingLength)
        }
    }

    /// A command buffer that fails ends the step with an error, and the model works again after `reset()`.
    @Test func aFailedStepNeedsResetAndThenWorks() throws {
        let fail = Fail()
        let stream = try CommandStream(gpu: gpu) { status, error in
            if fail.next { throw GPUError.execution("made to fail") }
            try CommandStream.check(status, error: error)
        }
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 64, maxRows: 16, maxGuesses: 7, stream: stream)
        let first = try read(model, tokens(0..<20), size: 16)
        fail.next = true
        #expect(throws: GPUError.self) { _ = try model.step(tokens(20..<28), scores: .last) }
        #expect(model.position == 20)
        #expect(throws: QwenError.nothingToKeep) { try model.keep(20) }
        fail.next = false
        #expect(throws: QwenError.needsReset) { _ = try model.step(tokens(20..<21), scores: .last) }
        model.reset()
        #expect(try read(model, tokens(0..<20), size: 16) == first)
    }

    /// IQ4_XS, the type of the model's own embedding, against the block layout written out again here.
    @Test func packedEmbeddingRowsAreUnpacked() throws {
        let width = 512, words = 20
        var random = SystemRandomNumberGenerator()
        var bytes = [UInt8]()
        for _ in 0..<words * width / 256 {
            let d = Float16.random(in: 1e-4...1e-2, using: &random).bitPattern
            bytes += [UInt8(d & 255), UInt8(d >> 8)]
            bytes += (0..<134).map { _ in UInt8.random(in: 0...255, using: &random) }
        }
        var model = tiny
        model.tensors = ["token_embd.weight": TinyModel.Tensor(shape: [width, words], type: .iq4_XS, data: Data(bytes))]
        let file = try model.open()
        let embedding = try Embedding(gpu: gpu, file: file, width: width, maxRows: 4)
        let picks: [Int32] = [19, 0, 7]
        let output = try gpu.buffer(bytes: picks.count * width * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            embedding.encode(e, tokens: picks, output: output)
        }
        let table: [Float] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        var expected: [Float] = []
        for pick in picks {
            for block in 0..<width / 256 {
                let start = (Int(pick) * width / 256 + block) * 136
                let b = Array(bytes[start..<start + 136])
                let d = Float(Float16(bitPattern: UInt16(b[0]) | UInt16(b[1]) << 8))
                let high = Int(b[2]) | Int(b[3]) << 8
                for i in 0..<256 {
                    let sub = i / 32, j = i % 32
                    let scale = (Int(b[4 + sub / 2]) >> (4 * (sub % 2)) & 15) | (high >> (2 * sub) & 3) << 4
                    let byte = Int(b[8 + 16 * sub + j % 16])
                    expected.append(d * Float(scale - 32) * table[j < 16 ? byte & 15 : byte >> 4])
                }
            }
        }
        let start = output.contents().bindMemory(to: Float.self, capacity: expected.count)
        #expect(Array(UnsafeBufferPointer(start: start, count: expected.count)) == expected)
    }

    /// Q4_K and Q8_0 word tables made of blocks llama.cpp wrote and read back (Fixtures/formats.json), so that what is
    /// expected of each row is llama.cpp's own numbers. Width 512 is 2 blocks of Q4_K, 288 is 9 of Q8_0.
    @Test(arguments: [("q4_K", TensorType.q4_K, 512), ("q8_0", .q8_0, 288)])
    func embeddingRowsOfTheNewerFormatsAreUnpacked(name: String, type: TensorType, width: Int) throws {
        let url = URL(filePath: #filePath).deletingLastPathComponent().appending(path: "../Fixtures/formats.json")
        let all = try JSONDecoder().decode([String: [String: String]].self, from: Data(contentsOf: url))
        let one = try #require(all[name])
        let blocks = try [UInt8](#require(Data(base64Encoded: one["bytes"] ?? "")))
        let data = try #require(Data(base64Encoded: one["values"] ?? ""))
        let numbers = data.withUnsafeBytes { raw in
            (0..<data.count / 4).map { raw.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) }
        }
        // The blocks over and over, for as many rows as the table has.
        let words = 20, perRow = width / type.blockElements, there = blocks.count / type.blockBytes
        var bytes = [UInt8](), values = [Float]()
        for i in 0..<words * perRow {
            let block = i % there
            bytes += blocks[block * type.blockBytes..<(block + 1) * type.blockBytes]
            values += numbers[block * type.blockElements..<(block + 1) * type.blockElements]
        }
        try expectEmbedding(type, width: width, words: words, bytes: bytes, values: values)
    }

    @Test func q6EmbeddingRowsAreUnpacked() throws {
        let width = 512, words = 20
        var random = SystemRandomNumberGenerator()
        var bytes = [UInt8](), values = [Float]()
        for _ in 0..<words * width / 256 {
            var b = (0..<208).map { _ in UInt8.random(in: 0...255, using: &random) }
            let d = Float16.random(in: 1e-4...1e-2, using: &random).bitPattern
            b += [UInt8(d & 255), UInt8(d >> 8)]
            bytes += b
            for i in 0..<256 {
                let h = i / 128, quarter = i / 32 % 4, l = i % 32
                let low = Int(b[64 * h + 32 * (quarter % 2) + l]) >> (4 * (quarter / 2)) & 15
                let q = low | (Int(b[128 + 32 * h + l]) >> (2 * quarter) & 3) << 4
                values.append(Float(Float16(bitPattern: d)) * Float(Int8(bitPattern: b[192 + i / 16])) * Float(q - 32))
            }
        }
        try expectEmbedding(.q6_K, width: width, words: words, bytes: bytes, values: values)
    }

    @Test(arguments: [TensorType.q5_K, .f16, .bf16])
    func embeddingRefusesOtherTypes(type: TensorType) throws {
        let width = 512, words = 4
        var model = tiny
        let bytes = words * width / type.blockElements * type.blockBytes
        model.tensors = ["token_embd.weight": TinyModel.Tensor(shape: [width, words], type: type, data: Data(count: bytes))]
        let file = try model.open()
        #expect(throws: QwenError.unsupportedType(tensor: "token_embd.weight", type: type)) {
            _ = try Embedding(gpu: gpu, file: file, width: width, maxRows: 4)
        }
    }

    private func expectEmbedding(_ type: TensorType, width: Int, words: Int, bytes: [UInt8], values: [Float]) throws {
        var model = tiny
        model.tensors = ["token_embd.weight": TinyModel.Tensor(shape: [width, words], type: type, data: Data(bytes))]
        let file = try model.open()
        let embedding = try Embedding(gpu: gpu, file: file, width: width, maxRows: 4)
        let picks: [Int32] = [19, 0, 7]
        let output = try gpu.buffer(bytes: picks.count * width * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            embedding.encode(e, tokens: picks, output: output)
        }
        let expected = picks.flatMap { values[Int($0) * width..<(Int($0) + 1) * width] }
        let start = output.contents().bindMemory(to: Float.self, capacity: expected.count)
        #expect(Array(UnsafeBufferPointer(start: start, count: expected.count)) == expected)
    }

    /// A token whose embedding row holds a NaN.
    private static let poisoned: Int32 = 5

    private func poisonedModel() throws -> QwenModel {
        var bad = tiny
        var tensor = try #require(bad.tensors["token_embd.weight"])
        let at = Int(Self.poisoned) * TinyModel.width * 4
        withUnsafeBytes(of: Float.nan) { tensor.data.replaceSubrange(at..<at + 4, with: $0) }
        bad.tensors["token_embd.weight"] = tensor
        return try QwenModel(gpu: gpu, file: bad.open(), contextTokens: 128)
    }

    /// The attention kernel loads stored keys and values in tiles of 8, so places behind the last token are read too.
    /// What a reset forgot must not come back from them, one token at a time or in larger steps.
    @Test(arguments: [1, 6])
    func aForgottenNaNStaysForgottenAfterReset(size: Int) throws {
        let model = try poisonedModel()
        _ = try model.step(tokens(0..<10), scores: .none)
        #expect(throws: QwenError.unusableScores) {
            _ = try model.step([Self.poisoned] + tokens(10..<12), scores: .last)
        }
        model.reset()
        try expectAsNew(model, step: size)
    }

    /// Every step is scored: a stale place is soon overwritten, and then the later scores are right again.
    private func expectAsNew(_ model: QwenModel, step: Int) throws {
        let other = try self.model(context: 128)
        for first in stride(from: 0, to: 24, by: step) {
            let chunk = tokens(first..<first + step)
            #expect(try read(model, chunk) == read(other, chunk), "from token \(first)")
        }
    }

    /// The same for guesses that are rolled back, and for a reset after that.
    @Test func aRolledBackNaNStaysForgotten() throws {
        let model = try poisonedModel()
        let prompt = tokens(0..<10), first = tokens(100..<101)
        _ = try model.step(prompt, scores: .none)
        _ = try model.step(first + [Self.poisoned] + tokens(102..<103), scores: .none)
        try model.keep(1)
        let other = try self.model(context: 128)
        _ = try other.step(prompt + first, scores: .none)
        for token in tokens(200..<212) {
            let ours = try read(model, [token]), theirs = try read(other, [token])
            #expect(relativeError(ours, theirs) < 1e-3)
        }
        model.reset()
        try expectAsNew(model, step: 1)
    }

    /// 64-bit metadata that would overflow or ask for absurd memory is refused, not trapped on.
    @Test(arguments: [Int64.min, -1, 3, Int64.max])
    func refusesABadCountOfGuessingLayers(count: Int64) throws {
        try refuses(QwenError.badSettings("the file's layer counts are not usable")) {
            $0.wideIntegers["nextn_predict_layers"] = count
        }
    }

    @Test func refusesAHugeFeedForwardWidth() throws {
        let width = TinyModel.width
        try refuses(QwenError.wrongShape(tensor: "blk.0.ffn_gate.weight", expected: [width, 1 << 62],
                                         found: [width, TinyModel.feedForward])) {
            $0.wideIntegers["feed_forward_length"] = 1 << 62
        }
    }

    @Test(arguments: [(Int.max, 512, 7), (600, Int.max, 7), (600, 512, Int.max)])
    func refusesAbsurdSettings(context: Int, maxRows: Int, maxGuesses: Int) throws {
        #expect(throws: QwenError.self) {
            _ = try model(context: context, maxRows: maxRows, maxGuesses: maxGuesses)
        }
    }

    /// An infinitely large score wins every comparison, so the GPU's pick is it, and it is as useless as a NaN.
    @Test(arguments: [ScoredRows.last, .all])
    func anInfiniteScoreFailsTheStep(scores: ScoredRows) throws {
        var bad = tiny
        var tensor = try #require(bad.tensors["output.weight"])
        // The same input times +inf and -inf: one of the two scores is +inf, whatever its sign.
        for (token, weight) in [(1, Float.infinity), (2, -Float.infinity)] {
            let at = token * TinyModel.width * 4
            withUnsafeBytes(of: weight) { tensor.data.replaceSubrange(at..<at + 4, with: $0) }
        }
        bad.tensors["output.weight"] = tensor
        let model = try QwenModel(gpu: gpu, file: bad.open(), contextTokens: 64)
        #expect(throws: QwenError.unusableScores) { _ = try model.step(tokens(0..<20), scores: scores) }
        #expect(throws: QwenError.needsReset) { _ = try model.step(tokens(0..<1), scores: .none) }
    }

    @Test func aNormOfTheWrongTypeSaysSo() throws {
        let width = TinyModel.width
        let half = TinyModel.Tensor(shape: [width], type: .f16, data: Data(count: width * 2))
        try refuses(DeltaNetLayerError.wrongType(tensor: "blk.0.attn_norm.weight", type: .f16)) {
            $0.tensors["blk.0.attn_norm.weight"] = half
        }
        try refuses(AttentionLayerError.wrongType(tensor: "blk.2.attn_norm.weight", type: .f16)) {
            $0.tensors["blk.2.attn_norm.weight"] = half
        }
    }
}
