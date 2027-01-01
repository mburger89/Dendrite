import DendriteTestSupport
import Foundation
import Metal
import Testing
import DendriteGGUF
@testable import DendriteMetal
@testable import DendriteModel
@testable import DendriteOps
@testable import DendriteQwen

/// The quick head takes rows of a multiple of 1,024 weights and a packed output table.
private let wide = TinyModel(seed: 11, guessing: true, width: 1024, vocabulary: 1000, packed: true)

private func tokens(_ range: Range<Int>) -> [Int32] {
    range.map { Int32(($0 &* 7919 &+ 3) % wide.tokenCount) }
}

/// `model` with its output table as BF16 or Q8_0, made of random numbers.
private func with(table type: TensorType, _ model: TinyModel) -> TinyModel {
    var model = model
    var random = SeededFloats(state: 17)
    let width = model.rowWidth, rows = model.tokenCount
    var data = Data()
    if type == .bf16 {
        for value in random.floats(width * rows) {
            withUnsafeBytes(of: UInt16(truncatingIfNeeded: value.bitPattern >> 16)) { data.append(contentsOf: $0) }
        }
    } else {
        for _ in 0..<(width / 32 * rows) {
            withUnsafeBytes(of: Float16(1.0 / 128).bitPattern) { data.append(contentsOf: $0) }
            for value in random.floats(32) { data.append(UInt8(bitPattern: Int8(value * 127))) }
        }
    }
    model.tensors["output.weight"] = TinyModel.Tensor(shape: [width, rows], type: type, data: data)
    return model
}

private struct SeededFloats {
    var state: UInt64
    mutating func floats(_ count: Int) -> [Float] {
        (0..<count).map { _ in
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Float(state >> 40) / Float(1 << 24) * 2 - 1
        }
    }
}

private final class Fail {
    var next = false
}

/// The guessing layer with the quick head.
@Suite(.serialized) struct QuickGuessingTests {
    private let gpu: GPU
    private let file: GGUFFile

    init() throws {
        gpu = try GPU()
        file = try wide.open()
    }

    private func model(guessing: GuessingHead? = .quick, file: GGUFFile? = nil) throws -> QwenModel {
        try QwenModel(gpu: gpu, file: file ?? self.file, contextTokens: 128, maxRows: 16, maxGuesses: 7,
                      guessing: guessing)
    }

    private func read(_ model: QwenModel, _ tokens: [Int32]) throws {
        for first in stride(from: 0, to: tokens.count, by: model.maxRows) {
            _ = try model.step(Array(tokens[first..<min(first + model.maxRows, tokens.count)]), scores: .none)
        }
    }

    private func floats(_ buffer: any MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }

    /// The layer's row of the last guess, which says more than the guess does.
    private func row(_ model: QwenModel) throws -> [Float] {
        floats(try #require(model.guessing).headRow, model.configuration.width)
    }

    /// The head cannot be made to take every token (scores far below the best one never are), so what is asked is
    /// this: wherever the full table's pick is among the candidates, both pick it and give it the same score. Guess by
    /// guess: the candidates seen are those of a draft's last guess.
    @Test(arguments: [TensorType.q6_K, .bf16])
    func quickAndFullGiveTheSameGuesses(type: TensorType) throws {
        let file = type == .q6_K ? self.file : try with(table: type, wide).open()
        let quick = try model(file: file), full = try model(guessing: .full, file: file)
        #expect(quick.guessingHead == .quick && full.guessingHead == .full)
        let head = try #require(quick.guessing?.quick)
        let table = try #require(full.guessing?.scores)
        #expect(quick.guessing != nil && quick.guessing?.scores == nil)
        var drafts = 0, held = 0
        for first in stride(from: 0, to: 60, by: 3) {
            let prompt = tokens(first..<first + 3)
            try read(quick, prompt)
            try read(full, prompt)
            for count in 1...4 {
                let ours = try quick.draft(after: prompt[0], count: count)
                let theirs = try full.draft(after: prompt[0], count: count)
                #expect(ours.count == count && theirs.count == count)
                // Both chains have to be the same up to here for their last guesses to be comparable.
                guard ours.dropLast() == theirs.dropLast() else { continue }
                #expect(try row(quick) == row(full))
                let pick = try #require(theirs.last)
                drafts += 1
                guard head.candidates.contains(Int(pick)) else { continue }
                held += 1
                let score = floats(table, wide.tokenCount)[Int(pick)]
                #expect(ours.last == pick, "after \(first), guess \(count)")
                #expect(abs(head.pickScore - score) <= 1e-3 * abs(score), "\(head.pickScore), \(score)")
            }
        }
        #expect(drafts > 60 && held * 10 > drafts * 9, "\(held) of \(drafts)")
    }

    @Test func draftingChangesNothing() throws {
        let model = try model(), other = try self.model()
        try read(model, tokens(0..<40))
        try read(other, tokens(0..<40))
        let first = try model.draft(after: 77, count: 5), firstRow = try row(model)
        #expect(first.count == 5)
        #expect(try model.draft(after: 77, count: 5) == first && row(model) == firstRow)
        #expect(model.position == 40)
        let ours = try model.step(tokens(200..<205), scores: .all)
        let theirs = try other.step(tokens(200..<205), scores: .all)
        for i in 0..<5 { #expect(Array(ours.scores(row: i)) == Array(theirs.scores(row: i))) }
        #expect(try model.draft(after: 77, count: 3) == other.draft(after: 77, count: 3))
        #expect(try row(model) == row(other))
    }

    @Test func aFailedDraftLeavesTheModelAsItWas() throws {
        let fail = Fail()
        let stream = try CommandStream(gpu: gpu) { status, error in
            if fail.next { throw GPUError.execution("made to fail") }
            try CommandStream.check(status, error: error)
        }
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 128, maxRows: 16, maxGuesses: 7,
                                  stream: stream, guessing: .quick)
        let other = try self.model()
        try read(model, tokens(0..<20))
        try read(other, tokens(0..<20))
        fail.next = true
        #expect(throws: GPUError.self) { _ = try model.draft(after: 77, count: 4) }
        fail.next = false
        #expect(try #require(model.guessing).layer.count == 20)
        #expect(try model.draft(after: 77, count: 4) == other.draft(after: 77, count: 4))
        #expect(try row(model) == row(other))
    }

    /// The norm behind the layer makes every guess's state unusable; the model's own steps never use it.
    @Test(arguments: [Float.nan, Float.infinity], [GuessingHead.quick, .full])
    func anUnusableStateEndsTheDraft(value: Float, head: GuessingHead) throws {
        var bad = wide
        var tensor = try #require(bad.tensors["blk.3.nextn.shared_head_norm.weight"])
        withUnsafeBytes(of: value) { tensor.data.replaceSubrange(0..<4, with: $0) }
        bad.tensors["blk.3.nextn.shared_head_norm.weight"] = tensor
        let model = try model(guessing: head, file: bad.open())
        try read(model, tokens(0..<10))
        #expect(try model.draft(after: 77, count: 4).isEmpty)
        _ = try model.step(tokens(10..<11), scores: .last)
    }

    @Test func stepsAndDraftsMakeNoPipelineOrBuffer() throws {
        let model = try model()
        let head = try #require(model.guessing?.quick)
        let pipelines = head.pipelineCount, matmuls = model.matmul.made
        func stepAndDraft() throws {
            _ = try model.step(tokens(0..<5), scores: .all)
            #expect(try model.draft(after: 77, count: 2).count == 2)
        }
        try stepAndDraft()
        #expect(head.pipelineCount == pipelines && model.matmul.made == matmuls)
        model.reset()
        gpu.startCollecting()
        // Buffers that are not noted for the residency set are counted instead.
        let scratch = gpu.scratchBuffersMade
        try stepAndDraft()
        #expect(gpu.scratchBuffersMade == scratch)
        let buffers = gpu.stopCollecting()
        #expect(buffers.isEmpty, "\(buffers.map(\.length))")
    }

    /// What the build of the table needs besides must not be noted for the set: `QuickHeadTests` sees to that.
    @Test func theSetHoldsTheHeadsBuffers() throws {
        let spy = Spy()
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 64, maxRows: 16, maxGuesses: 7,
                                  stream: CommandStream(gpu: gpu), residencyRequests: { spy.watch($0) },
                                  guessing: .quick)
        let head = try #require(model.guessing?.quick)
        #expect(!head.buffers.isEmpty)
        for buffer in head.buffers { #expect(spy.holds(buffer), "\(buffer.length)") }
    }

    /// The writing loop with guesses of the quick head, against plain writing by a model without guessing.
    @Test(arguments: [Float(0), 0.8])
    func textIsTheSameWithGuessing(temperature: Float) throws {
        func write(_ model: QwenModel, planner: GuessPlanner?) throws -> (text: String, guesses: Int) {
            var text = ""
            let statistics = try writeText(
                model, bytes: { Array("\($0) ".utf8) }, endOfText: [], prompt: tokens(0..<20),
                settings: SamplerSettings(temperature: temperature, seed: 3), limit: 30, planner: planner
            ) { text += $0; return true }
            return (text, statistics.guessesMade)
        }
        let on = try write(model(), planner: GuessPlanner(fixed: 4)), off = try write(model(guessing: nil), planner: nil)
        #expect(on.guesses > 0)
        #expect(on.text == off.text)
    }

    /// Asked for the quick head over a table it cannot reduce, the model guesses with the full one.
    @Test(arguments: [(TensorType.q8_0, 1024), (.q6_K, 2560), (.f32, 64)])
    func guessesWithTheFullTableWhereTheQuickHeadCannot(type: TensorType, width: Int) throws {
        var tiny = TinyModel(seed: 11, guessing: true, width: width, vocabulary: 1000, packed: type != .f32)
        if type == .q8_0 { tiny = with(table: type, tiny) }
        #expect(tiny.tensors["output.weight"]?.type == type)
        let file = try tiny.open()
        let asked = try model(file: file), full = try model(guessing: .full, file: file)
        #expect(asked.guessingHead == .full)
        #expect(try #require(asked.guessing).quick == nil && asked.guessing?.scores != nil)
        try read(asked, tokens(0..<20))
        try read(full, tokens(0..<20))
        let guesses = try asked.draft(after: 77, count: 4)
        #expect(guesses.count == 4)
        #expect(try full.draft(after: 77, count: 4) == guesses && row(asked) == row(full))

        func write(_ model: QwenModel, planner: GuessPlanner?) throws -> (text: String, guesses: Int) {
            var text = ""
            let statistics = try writeText(
                model, bytes: { Array("\($0) ".utf8) }, endOfText: [], prompt: tokens(0..<20),
                settings: SamplerSettings(temperature: 0, seed: 3), limit: 20, planner: planner
            ) { text += $0; return true }
            return (text, statistics.guessesMade)
        }
        asked.reset()
        let on = try write(asked, planner: GuessPlanner(fixed: 4)), off = try write(model(guessing: nil, file: file), planner: nil)
        #expect(on.guesses > 0)
        #expect(on.text == off.text)
    }

    @Test func aModelWithoutGuessingHasNoHead() throws {
        #expect(try model(guessing: nil).guessingHead == nil)
    }
}
