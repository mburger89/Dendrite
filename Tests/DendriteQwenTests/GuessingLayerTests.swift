import Accelerate
import DendriteTestSupport
import Foundation
import Metal
import Testing
import DendriteGGUF
@testable import DendriteMetal
@testable import DendriteOps
@testable import DendriteQwen

private let vocabulary = TinyModel.vocabulary
private let width = TinyModel.width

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

/// A draft and the scores of its last guess, which say more than the guess: a wrong history rarely changes the pick.
private struct Draft {
    let guesses: [Int32]
    let scores: [Float]

    init(_ model: QwenModel, after token: Int32, count: Int = 1) throws {
        guesses = try model.draft(after: token, count: count)
        let buffer = try #require(model.guessing?.scores)
        let start = buffer.contents().bindMemory(to: Float.self, capacity: vocabulary)
        scores = Array(UnsafeBufferPointer(start: start, count: vocabulary))
    }

    func expectSame(as other: Draft, _ what: String, sourceLocation: SourceLocation = #_sourceLocation) {
        let error = relativeError(scores, other.scores)
        #expect(guesses == other.guesses, "\(what)", sourceLocation: sourceLocation)
        #expect(error < 1e-3, "\(what): \(error)", sourceLocation: sourceLocation)
    }
}

/// The guessing layer on a narrow made-up model.
@Suite(.serialized) struct GuessingLayerTests {
    private let gpu: GPU
    private let file: GGUFFile
    private var tiny = TinyModel(seed: 11, guessing: true)

    init() throws {
        gpu = try GPU()
        file = try tiny.open()
    }

    private func model(context: Int = 600, maxRows: Int = 512, guessing: GuessingHead? = .full,
                       file: GGUFFile? = nil) throws -> QwenModel {
        try QwenModel(gpu: gpu, file: file ?? self.file, contextTokens: context, maxRows: maxRows, maxGuesses: 7,
                      guessing: guessing)
    }

    private func read(_ model: QwenModel, _ tokens: [Int32], size: Int = 512) throws {
        for first in stride(from: 0, to: tokens.count, by: min(size, model.maxRows)) {
            let end = min(first + min(size, model.maxRows), tokens.count)
            _ = try model.step(Array(tokens[first..<end]), scores: .none)
        }
    }

    /// The model's rows after its last layer and `output_norm` for these tokens, from a model without guessing and the
    /// norm written out here.
    private func states(_ tokens: [Int32]) throws -> [[Float]] {
        guard !tokens.isEmpty else { return [] }
        let plain = try model(guessing: nil, file: tiny.open())
        let trunk = try gpu.buffer(bytes: tokens.count * width * 4)
        plain.taps = [2: trunk]
        _ = try plain.step(tokens, scores: .none)
        let start = trunk.contents().bindMemory(to: Float.self, capacity: tokens.count * width)
        return (0..<tokens.count).map { row in
            norm(Array(UnsafeBufferPointer(start: start + row * width, count: width)), "output_norm.weight")
        }
    }

    private func norm(_ x: [Float], _ weight: String) -> [Float] {
        Reference.norm(x, tiny.values(weight))
    }

    private func multiply(_ name: String, _ row: [Float]) -> [Float] {
        let weights = tiny.values(name)
        var out = [Float](repeating: 0, count: weights.count / row.count)
        vDSP_mmul(weights, 1, row, 1, &out, 1, vDSP_Length(out.count), 1, vDSP_Length(row.count))
        return out
    }

    /// The same draft with the full layer, one row at a time, in plain Swift.
    private func plainDraft(prompt: [Int32], after: Int32, count: Int) throws -> (guesses: [Int32], scores: [Float]) {
        let layer = SmallModel(guessingLayerOf: tiny)
        let embeddings = tiny.values("token_embd.weight")
        func row(_ token: Int32, _ state: [Float], position: Int, _ cache: inout SmallModel.State) -> [Float] {
            let embedding = Array(embeddings[Int(token) * width..<(Int(token) + 1) * width])
            let joined = norm(embedding, "blk.3.nextn.enorm.weight") + norm(state, "blk.3.nextn.hnorm.weight")
            return layer.step(multiply("blk.3.nextn.eh_proj.weight", joined), position: position, state: &cache)
        }
        var cache = SmallModel.State()
        var state = [Float](repeating: 0, count: width)
        for (position, (token, after)) in zip(prompt, try states(prompt)).enumerated() {
            _ = row(token, state, position: position, &cache)
            state = after
        }
        var guesses: [Int32] = [], scores: [Float] = [], token = after
        for position in prompt.count..<prompt.count + count {
            state = norm(row(token, state, position: position, &cache), "blk.3.nextn.shared_head_norm.weight")
            scores = multiply("output.weight", state)
            token = Int32(scores.indices.max { scores[$0] < scores[$1] } ?? 0)
            guesses.append(token)
        }
        return (guesses, scores)
    }

    private func expectPlain(_ model: QwenModel, prompt: [Int32], count: Int,
                             sourceLocation: SourceLocation = #_sourceLocation) throws {
        let ours = try Draft(model, after: 77, count: count)
        let plain = try plainDraft(prompt: prompt, after: 77, count: count)
        let error = relativeError(ours.scores, plain.scores)
        print("\(prompt.count) tokens, \(count) guesses: scores off by \(error)")
        #expect(ours.guesses == plain.guesses, sourceLocation: sourceLocation)
        #expect(error < 2e-3, "\(error)", sourceLocation: sourceLocation)
    }

    @Test(arguments: [1, 4])
    func draftMatchesPlainSwift(count: Int) throws {
        let prompt = tokens(0..<30)
        let model = try model()
        #expect(model.canGuess)
        try read(model, prompt)
        try expectPlain(model, prompt: prompt, count: count)
    }

    /// The smaller models' head counts, after the larger's in the same process.
    @Test func draftMatchesPlainSwiftWithSixteenHeads() throws {
        var small = self
        small.tiny = TinyModel(seed: 11, guessing: true, heads: .qwen9B)
        let large = try model()
        let model = try small.model(file: small.tiny.open())
        let prompt = tokens(0..<30)
        try read(large, prompt)
        try small.read(model, prompt)
        try small.expectPlain(model, prompt: prompt, count: 3)
        try expectPlain(large, prompt: prompt, count: 3)
    }

    /// At the start, and after prompts that fill a step, or go one over it.
    @Test(arguments: [0, 1, 16, 17])
    func draftAfterPromptsOfEveryLength(length: Int) throws {
        let prompt = tokens(0..<length)
        let model = try model(maxRows: 16)
        try read(model, prompt)
        try expectPlain(model, prompt: prompt, count: 3)
    }

    @Test func draftingChangesNothing() throws {
        let prompt = tokens(0..<40), next = tokens(200..<205)
        let model = try model(), other = try self.model()
        try read(model, prompt)
        try read(other, prompt)
        let first = try Draft(model, after: 77, count: 5)
        let second = try Draft(model, after: 77, count: 5)
        #expect(first.guesses.count == 5)
        #expect(first.guesses == second.guesses && first.scores == second.scores)
        #expect(model.position == 40)
        let ours = try model.step(next, scores: .all), theirs = try other.step(next, scores: .all)
        #expect(ours.topTokens == theirs.topTokens)
        for row in 0..<next.count { #expect(Array(ours.scores(row: row)) == Array(theirs.scores(row: row))) }
        // A draft has its own scores: those of the step before it can still be read.
        let kept = Array(ours.scores(row: 0))
        _ = try model.draft(after: 77, count: 3)
        #expect(Array(ours.scores(row: 0)) == kept)
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "after the step")
    }

    @Test(arguments: [(1, 512), (7, 512), (32, 32)])
    func followInBatches(size: Int, maxRows: Int) throws {
        let prompt = tokens(0..<70)
        let model = try model(maxRows: maxRows), whole = try self.model()
        try read(model, prompt, size: size)
        try read(whole, prompt)
        let layer = try #require(model.guessing).layer, other = try #require(whole.guessing).layer
        #expect(layer.count == 70 && other.count == 70)
        var worst: Float = 0
        for position in 0..<70 {
            for head in 0..<layer.cache.shape.kvHeads {
                worst = max(worst, relativeError(layer.cache.keys(head: head, position: position),
                                                 other.cache.keys(head: head, position: position)),
                            relativeError(layer.cache.values(head: head, position: position),
                                          other.cache.values(head: head, position: position)))
            }
        }
        print("steps of \(size), \(maxRows) rows at most: worst stored key or value off by \(worst)")
        #expect(worst < 3e-3, "\(worst)")
        try Draft(model, after: 77).expectSame(as: Draft(whole, after: 77), "steps of \(size)")
        #expect(try model.draft(after: 77, count: 4) == whole.draft(after: 77, count: 4))
    }

    /// A draft after `keep` is that of a model that never read the rejected tokens. Of a step of 7, none may be kept.
    @Test(arguments: [(8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 6), (8, 7), (8, 8), (7, 0)])
    func keepThenDraft(rows: Int, kept: Int) throws {
        let prompt = tokens(0..<40), round = tokens(100..<100 + rows)
        let model = try model()
        try read(model, prompt)
        _ = try model.step(round, scores: .all)
        try model.keep(kept)
        let other = try self.model()
        try read(other, prompt)
        try read(other, Array(round[0..<kept]))
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "keep(\(kept))")
        #expect(try model.draft(after: 77, count: 4) == other.draft(after: 77, count: 4))
        // The next step carries on from the kept state.
        try read(model, tokens(200..<203))
        try read(other, tokens(200..<203))
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "a step after keep(\(kept))")
    }

    /// The test above is worth something only if a token more or less in the history shows in the guess's scores.
    @Test func aDifferentHistoryShowsInTheScores() throws {
        let prompt = tokens(0..<40), round = tokens(100..<108)
        let model = try model(), other = try self.model()
        try read(model, prompt + round[0..<4])
        try read(other, prompt + round[0..<5])
        let error = relativeError(try Draft(model, after: 77).scores, try Draft(other, after: 77).scores)
        print("4 tokens of a round against 5: scores differ by \(error)")
        #expect(error > 1e-2, "\(error)")
    }

    @Test func twoRoundsAndASmallerSecondKeep() throws {
        let prompt = tokens(0..<40), first = tokens(100..<108), second = tokens(300..<308)
        let model = try model()
        try read(model, prompt)
        _ = try model.step(first, scores: .all)
        let layer = try #require(model.guessing).layer
        try model.keep(5)
        #expect(layer.count == 45)
        try model.keep(3)
        #expect(layer.count == 43)
        _ = try model.draft(after: 77, count: 4)
        _ = try model.step(second, scores: .all)
        try model.keep(6)
        #expect(layer.count == 49)
        try model.keep(2)
        #expect(layer.count == 45)
        #expect(model.position == 45)
        let other = try self.model()
        try read(other, prompt + first[0..<3] + second[0..<2])
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "two rounds")
    }

    /// A reset after steps that went through: the state and the stored tokens are those of a new model again.
    @Test func resetAfterAStepGuessesAsNew() throws {
        let model = try model(), other = try self.model()
        try read(model, tokens(0..<20))
        model.reset()
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "reset, nothing read")
        try read(model, tokens(100..<105))
        try read(other, tokens(100..<105))
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "reset, read again")
    }

    @Test func draftEndsWithTheContext() throws {
        let model = try model(context: 20)
        try read(model, tokens(0..<16))
        #expect(try model.draft(after: 77, count: 8).count == 3)
        try read(model, tokens(16..<19))
        #expect(try model.draft(after: 77, count: 8).isEmpty)
        try read(model, tokens(19..<20))
        #expect(try model.draft(after: 77, count: 8).isEmpty)
        #expect(model.position == 20)
    }

    @Test func draftRefusesAndGivesNothing() throws {
        let model = try model()
        #expect(try model.draft(after: 77, count: 0).isEmpty)
        #expect(throws: QwenError.unknownToken(Int32(vocabulary))) {
            _ = try model.draft(after: Int32(vocabulary), count: 2)
        }
        #expect(throws: QwenError.unknownToken(-1)) { _ = try model.draft(after: -1, count: 0) }
        let plain = try self.model(guessing: nil)
        #expect(!plain.canGuess)
        #expect(try plain.draft(after: 77, count: 4).isEmpty)
    }

    /// A guess whose scores are not numbers ends the draft. The model's own steps never use this norm, and go on.
    @Test func unusableScoresGiveNoGuess() throws {
        var bad = tiny
        var tensor = try #require(bad.tensors["blk.3.nextn.shared_head_norm.weight"])
        withUnsafeBytes(of: Float.nan) { tensor.data.replaceSubrange(0..<4, with: $0) }
        bad.tensors["blk.3.nextn.shared_head_norm.weight"] = tensor
        let model = try model(file: bad.open())
        try read(model, tokens(0..<10))
        #expect(try model.draft(after: 77, count: 4).isEmpty)
        _ = try model.step(tokens(10..<11), scores: .last)
    }

    private func failing(_ fail: Fail, file: GGUFFile? = nil) throws -> QwenModel {
        let stream = try CommandStream(gpu: gpu) { status, error in
            if fail.next { throw GPUError.execution("made to fail") }
            try CommandStream.check(status, error: error)
        }
        return try QwenModel(gpu: gpu, file: file ?? self.file, contextTokens: 128, maxRows: 16, maxGuesses: 7,
                             stream: stream, guessing: .full)
    }

    @Test func aFailedDraftLeavesTheModelAsItWas() throws {
        let fail = Fail()
        let model = try failing(fail), other = try self.model(context: 128, maxRows: 16)
        try read(model, tokens(0..<20))
        try read(other, tokens(0..<20))
        fail.next = true
        #expect(throws: GPUError.self) { _ = try model.draft(after: 77, count: 4) }
        fail.next = false
        #expect(try #require(model.guessing).layer.count == 20)
        try Draft(model, after: 77, count: 4).expectSame(as: Draft(other, after: 77, count: 4), "after a failed draft")
        let ours = try model.step(tokens(20..<28), scores: .last), theirs = try other.step(tokens(20..<28), scores: .last)
        #expect(Array(ours.scores(row: 0)) == Array(theirs.scores(row: 0)))
    }

    @Test func aFailedStepThenResetGuessesAsNew() throws {
        let fail = Fail()
        let model = try failing(fail), other = try self.model(context: 128, maxRows: 16)
        try read(model, tokens(0..<20))
        fail.next = true
        #expect(throws: GPUError.self) { _ = try model.step(tokens(20..<28), scores: .last) }
        fail.next = false
        #expect(throws: QwenError.needsReset) { _ = try model.draft(after: 77, count: 2) }
        model.reset()
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "reset, nothing read")
        try read(model, tokens(0..<10))
        try read(other, tokens(0..<10))
        try Draft(model, after: 77).expectSame(as: Draft(other, after: 77), "reset, read again")
    }

    @Test func aForgottenNaNStaysForgotten() throws {
        var bad = tiny
        let poisoned: Int32 = 5
        var tensor = try #require(bad.tensors["token_embd.weight"])
        let at = Int(poisoned) * width * 4
        withUnsafeBytes(of: Float.nan) { tensor.data.replaceSubrange(at..<at + 4, with: $0) }
        bad.tensors["token_embd.weight"] = tensor
        let file = try bad.open()
        let model = try model(file: file), other = try self.model(file: file)
        try read(model, tokens(0..<10))
        #expect(throws: QwenError.unusableScores) {
            _ = try model.step([poisoned] + tokens(10..<12), scores: .last)
        }
        model.reset()
        for first in stride(from: 0, to: 24, by: 3) {
            try read(model, tokens(first..<first + 3))
            try read(other, tokens(first..<first + 3))
            let ours = try Draft(model, after: 77), theirs = try Draft(other, after: 77)
            #expect(ours.scores == theirs.scores, "from token \(first)")
        }
    }

    @Test(arguments: [Float(0), 0.8])
    func plainWritingIsTheSameWithGuessing(temperature: Float) throws {
        func write(_ model: QwenModel) throws -> (tokens: [Int32], scores: [[Float]]) {
            var sampler = try Sampler(SamplerSettings(temperature: temperature, seed: 3))
            var step = tokens(0..<20), written: [Int32] = [], all: [[Float]] = []
            for _ in 0..<12 {
                let result = try model.step(step, scores: .last)
                all.append(Array(result.scores(row: 0)))
                step = [temperature == 0 ? result.topTokens[0] : try sampler.pick(result.scores(row: 0))]
                written += step
            }
            return (written, all)
        }
        let on = try write(model()), off = try write(model(guessing: nil))
        #expect(on.tokens == off.tokens)
        #expect(on.scores == off.scores)
    }

    @Test(arguments: [1, 5, 512])
    func stepsAndDraftsMakeNoPipelineOrBuffer(rows: Int) throws {
        let model = try model()
        let made = model.matmul.made
        func stepAndDraft() throws {
            _ = try model.step(tokens(0..<rows), scores: .all)
            _ = try model.draft(after: 77, count: 2)
        }
        try stepAndDraft()
        #expect(model.matmul.made == made)
        // After that warm-up: the output table has grown to the rows it scores.
        model.reset()
        gpu.startCollecting()
        // Buffers that are not noted for the residency set are counted instead.
        let scratch = gpu.scratchBuffersMade
        try stepAndDraft()
        #expect(gpu.scratchBuffersMade == scratch)
        let buffers = gpu.stopCollecting()
        #expect(buffers.isEmpty, "\(buffers.map(\.length))")
    }

    @Test func theSetHoldsTheGuessingBuffers() throws {
        let spy = Spy()
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 64, maxRows: 32, maxGuesses: 7,
                                  stream: CommandStream(gpu: gpu), residencyRequests: { spy.watch($0) },
                                  guessing: .full)
        let guessing = try #require(model.guessing)
        for buffer in [guessing.states, guessing.joined, guessing.headRow, try #require(guessing.scores),
                       guessing.layer.cache.keyBuffer, guessing.layer.cache.valueBuffer] {
            #expect(spy.holds(buffer))
        }
    }

    @Test func refusesAFileWithoutTheLayer() throws {
        let plain = try TinyModel(seed: 11).open()
        #expect(throws: QwenError.noGuessingLayer) { _ = try model(context: 16, file: plain) }
        _ = try model(context: 16, guessing: nil, file: plain)
    }

    @Test func refusesWrongShapes() throws {
        func refuses(_ name: String, _ shape: [Int], expected: [Int]) throws {
            var wrong = tiny
            wrong.add(name, shape, -1...1)
            let file = try wrong.open()
            #expect(throws: QwenError.wrongShape(tensor: name, expected: expected, found: shape)) {
                _ = try model(context: 16, file: file)
            }
        }
        try refuses("blk.3.nextn.eh_proj.weight", [width, width], expected: [2 * width, width])
        for name in ["enorm", "hnorm", "shared_head_norm"] {
            try refuses("blk.3.nextn.\(name).weight", [32], expected: [width])
        }
    }
}
