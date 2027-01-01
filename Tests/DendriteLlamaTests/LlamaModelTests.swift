import Accelerate
import DendriteGGUF
import DendriteTestSupport
import Testing
@testable import Dendrite
@testable import DendriteLlama
@testable import DendriteMetal
@testable import DendriteOps

/// The two ways through the layers: what the chip is fastest at, or their multiplies and attention in float, without
/// the accelerators. The output table picks its own path in both: float for one row, the accelerators for more.
enum Path: CaseIterable, Sendable { case fast, float }

private let vocabulary = 9000
/// A token whose word the tests may spoil; `tokens` never gives it.
private let spoiled: Int32 = 5

private func tokens(_ range: Range<Int>) -> [Int32] {
    range.map { index in
        let token = Int32((index &* 7919 &+ 3) % vocabulary)
        return token == spoiled ? token + 1 : token
    }
}

private func relativeError(_ ours: [Float], _ reference: [Float]) -> Float {
    guard ours.count == reference.count else { return .infinity }
    let difference = vDSP.sumOfSquares(vDSP.subtract(ours, reference))
    return (difference / max(vDSP.sumOfSquares(reference), .leastNormalMagnitude)).squareRoot()
}

/// Our scores are the reference's, and our pick is its best or so near that rounding decides.
private func expectScores(_ result: StepResult, row: Int, of reference: [Float], _ comment: String,
                          sourceLocation: SourceLocation = #_sourceLocation) {
    let scores = Array(result.scores(row: row))
    let error = relativeError(scores, reference)
    #expect(error < 2e-3, "\(comment): error \(error)", sourceLocation: sourceLocation)
    let pick = Int(result.topTokens[row]), best = vDSP.maximum(reference)
    #expect(scores.indices.contains(pick) && scores[pick] == vDSP.maximum(scores), "\(comment)",
            sourceLocation: sourceLocation)
    #expect(scores.indices.contains(pick) && best - reference[pick] <= 1e-3 * abs(best), "\(comment): pick \(pick)",
            sourceLocation: sourceLocation)
}

/// The whole model on narrow made-up ones of all four kinds, against the plain Swift one.
@Suite(.serialized) struct LlamaModelTests {
    private let gpu: GPU

    init() throws { gpu = try GPU() }

    private func model(_ file: GGUFFile, path: Path = .fast, context: Int = 600, maxRows: Int = 512,
                       maxGuesses: Int = LlamaModel.defaultMaxGuesses) throws -> LlamaModel {
        // Four rows a block is what the shape of 7 queries for each key head can hold.
        let float = AttentionTuning(rowsPerBlock: 4, threads: 256, acceleratorFromRows: .max)
        let model = try LlamaModel(gpu: gpu, file: file, contextTokens: context, maxRows: maxRows,
                                   maxGuesses: maxGuesses, stream: CommandStream(gpu: gpu),
                                   tuning: path == .float ? float : nil)
        if path == .float { model.matmulPath = .row }
        return model
    }

    /// Reads in steps of `size` and gives the last step's result, which scored the last token.
    private func read(_ model: LlamaModel, _ tokens: [Int32], size: Int = 512) throws -> StepResult {
        var first = 0
        while tokens.count - first > size {
            #expect(try model.step(Array(tokens[first..<first + size]), scores: .none).topTokens.isEmpty)
            first += size
        }
        return try model.step(Array(tokens[first...]), scores: .last)
    }

    private func lastScores(_ model: LlamaModel, _ tokens: [Int32], size: Int = 512) throws -> [Float] {
        let result = try read(model, tokens, size: size)
        return Array(result.scores(row: 0))
    }

    /// One sequence in steps of 1, 5, 8, 16, 40 and 64 rows, every row scored: each path of the multiplies and of
    /// attention, past the steps of Devstral's query scale.
    @Test(arguments: TinyLlama.Kind.allCases, Path.allCases)
    func scoresAreThePlainModels(kind: TinyLlama.Kind, path: Path) throws {
        let tiny = TinyLlama(kind)
        let model = try model(tiny.open(), path: path)
        let sizes = [1, 5, 8, 16, 40, 64]
        let all = tokens(0..<sizes.reduce(0, +))
        let reference = PlainReference(tiny: tiny).scores(all)
        var first = 0
        for size in sizes {
            let result = try model.step(Array(all[first..<first + size]), scores: .all)
            #expect(result.topTokens.count == size)
            for row in 0..<size {
                expectScores(result, row: row, of: reference[first + row], "\(size) rows, row \(row)")
            }
            first += size
        }
        #expect(model.position == all.count)
    }

    /// The comparisons are worth something only if another history shows in the scores.
    @Test(arguments: TinyLlama.Kind.allCases)
    func oneTokenOfTheHistoryCanBeTold(kind: TinyLlama.Kind) throws {
        let reference = PlainReference(tiny: TinyLlama(kind))
        var other = tokens(0..<40)
        other[20] = 77
        let difference = relativeError(reference.scores(other)[39], reference.scores(tokens(0..<40))[39])
        #expect(difference > 1e-2, "\(difference)")
    }

    @Test(arguments: TinyLlama.Kind.allCases, Path.allCases)
    func theSameTextInOneStepOrMany(kind: TinyLlama.Kind, path: Path) throws {
        let file = try TinyLlama(kind).open()
        let whole = try lastScores(model(file, path: path), tokens(0..<64))
        for size in [40, 7, 1] {
            let other = try lastScores(model(file, path: path), tokens(0..<64), size: size)
            let error = relativeError(other, whole)
            #expect(error < 1e-3, "steps of \(size): \(error)")
        }
    }

    /// A round of 64 rows of which all 63 guesses, some or none are dropped.
    @Test(arguments: TinyLlama.Kind.allCases, Path.allCases)
    func keepEqualsNeverRead(kind: TinyLlama.Kind, path: Path) throws {
        let tiny = TinyLlama(kind)
        let file = try tiny.open()
        let prompt = tokens(0..<40), round = tokens(100..<164), next = tokens(200..<201)
        for kept in [1, 2, 33, 64] {
            let model = try model(file, path: path)
            _ = try model.step(prompt, scores: .none)
            _ = try model.step(round, scores: .all)
            try model.keep(kept)
            #expect(model.position == 40 + kept)
            let result = try model.step(next, scores: .last)
            let reference = PlainReference(tiny: tiny).scores(prompt + round.prefix(kept) + next)
            expectScores(result, row: 0, of: reference[reference.count - 1], "keep(\(kept))")
        }
    }

    @Test func keepTakesAtMostTheGuesses() throws {
        let model = try model(TinyLlama(.llama).open())
        #expect(model.maxGuesses == 63)
        #expect(throws: ModelError.nothingToKeep) { try model.keep(0) }
        _ = try model.step(tokens(0..<40), scores: .none)
        _ = try model.step(tokens(40..<104), scores: .all)
        #expect(throws: ModelError.cannotKeep(accepted: 0, allowed: 1...64)) { try model.keep(0) }
        #expect(throws: ModelError.cannotKeep(accepted: 65, allowed: 1...64)) { try model.keep(65) }
        try model.keep(10)
        #expect(throws: ModelError.cannotKeep(accepted: 11, allowed: 1...10)) { try model.keep(11) }
        try model.keep(9)
        #expect(model.position == 49)
        _ = try model.step(tokens(49..<112), scores: .all)
        try model.keep(0)
        #expect(model.position == 49)
    }

    /// A model whose steps are at most 16 rows keeps scores for as many, not for a whole round.
    @Test(arguments: TinyLlama.Kind.allCases, Path.allCases)
    func stepsOfAtMost16Rows(kind: TinyLlama.Kind, path: Path) throws {
        let tiny = TinyLlama(kind)
        let model = try model(tiny.open(), path: path, maxRows: 16)
        let prompt = tokens(0..<16), round = tokens(100..<116), next = tokens(200..<216)
        _ = try model.step(prompt, scores: .none)
        _ = try model.step(round, scores: .all)
        try model.keep(1)
        #expect(model.position == 17)
        let result = try model.step(next, scores: .all)
        let reference = PlainReference(tiny: tiny).scores(prompt + round.prefix(1) + next)
        for row in 0..<16 { expectScores(result, row: row, of: reference[17 + row], "row \(row)") }
    }

    /// Llama's rotation of neighbours with biases, which none of the four files has together.
    @Test(arguments: Path.allCases)
    func biasesWithNeighbouringPairs(path: Path) throws {
        var tiny = TinyLlama(.llama)
        for index in 0..<tiny.layers {
            tiny.add("blk.\(index).attn_q.bias", [tiny.queryHeads * 128], -0.5...0.5)
            tiny.add("blk.\(index).attn_k.bias", [tiny.kvHeads * 128], -0.5...0.5)
            tiny.add("blk.\(index).attn_v.bias", [tiny.kvHeads * 128], -0.5...0.5)
        }
        let model = try model(tiny.open(), path: path)
        #expect(model.configuration.hasBiases && !model.configuration.shape.hasNorms)
        let result = try model.step(tokens(0..<40), scores: .all)
        let reference = PlainReference(tiny: tiny).scores(tokens(0..<40))
        for row in 0..<40 { expectScores(result, row: row, of: reference[row], "row \(row)") }
    }

    /// The hook for a comparison that has to fail: Devstral's model without its scale on the queries. Llama has none.
    @Test(arguments: [TinyLlama.Kind.mistral3, .llama])
    func leavingTheQueryScaleOut(kind: TinyLlama.Kind) throws {
        var tiny = TinyLlama(kind)
        let file = try tiny.open()
        // Past position 32, where the tiny model's scale first leaves 1.
        let text = tokens(0..<64)
        let scaled = try lastScores(model(file), text)
        let unscaled = try lastScores(
            LlamaModel(gpu: gpu, file: file, contextTokens: 600, withoutQueryScale: true), text)
        if kind == .llama {
            #expect(unscaled == scaled)
        } else {
            #expect(relativeError(unscaled, scaled) > 1e-2, "\(relativeError(unscaled, scaled))")
            tiny.set("attention.temperature_scale", .float(0))
            #expect(relativeError(unscaled, PlainReference(tiny: tiny).scores(text)[63]) < 2e-3)
        }
    }

    @Test(arguments: TinyLlama.Kind.allCases, Path.allCases)
    func resetForgetsAndTheContextEnds(kind: TinyLlama.Kind, path: Path) throws {
        let tiny = TinyLlama(kind)
        let model = try model(tiny.open(), path: path, context: 50)
        let first = try lastScores(model, tokens(0..<40))
        #expect(throws: ModelError.contextFull(tokens: 51, capacity: 50)) {
            _ = try model.step(tokens(40..<51), scores: .last)
        }
        #expect(model.position == 40)
        let full = try model.step(tokens(40..<50), scores: .last)
        let reference = PlainReference(tiny: tiny).scores(tokens(0..<50))
        expectScores(full, row: 0, of: reference[49], "the last token that fits")
        #expect(throws: ModelError.contextFull(tokens: 51, capacity: 50)) {
            _ = try model.step(tokens(50..<51), scores: .last)
        }
        model.reset()
        #expect(model.position == 0)
        #expect(try lastScores(model, tokens(0..<40)) == first)
    }

    @Test func refusesAStepItCannotTake() throws {
        let model = try model(TinyLlama(.llama).open(), maxRows: 64)
        #expect(throws: ModelError.emptyStep) { _ = try model.step([], scores: .last) }
        #expect(throws: ModelError.tooManyTokens(tokens: 65, maxRows: 64)) {
            _ = try model.step(tokens(0..<65), scores: .last)
        }
        #expect(throws: ModelError.unknownToken(9000)) { _ = try model.step([9000], scores: .last) }
        #expect(throws: ModelError.unknownToken(-1)) { _ = try model.step([-1], scores: .last) }
        #expect(model.position == 0)
    }

    /// A score that is not a number: what the model stored is no better, so it takes no step until `reset()`.
    @Test(arguments: Path.allCases)
    func aStepWithoutUsableScoresNeedsReset(path: Path) throws {
        var tiny = TinyLlama(.llama)
        var table = tiny.values("token_embd.weight")
        for column in 0..<tiny.width { table[Int(spoiled) * tiny.width + column] = .nan }
        tiny.store("token_embd.weight", [tiny.width, vocabulary], table)
        let model = try model(tiny.open(), path: path)
        let before = try lastScores(model, tokens(0..<8))
        #expect(throws: ModelError.unusableScores) { _ = try model.step([spoiled], scores: .last) }
        #expect(throws: ModelError.needsReset) { _ = try model.step(tokens(8..<9), scores: .last) }
        #expect(throws: ModelError.nothingToKeep) { try model.keep(0) }
        model.reset()
        #expect(try lastScores(model, tokens(0..<8)) == before)
    }

    @Test(arguments: TinyLlama.Kind.allCases, Path.allCases)
    func theWordTableScoresWhereThereIsNoOtherTable(kind: TinyLlama.Kind, path: Path) throws {
        var tiny = TinyLlama(kind)
        tiny.tensors["output.weight"] = nil
        let model = try model(tiny.open(), path: path)
        let reference = PlainReference(tiny: tiny).scores(tokens(0..<41))
        let many = try model.step(tokens(0..<40), scores: .all)
        for row in 0..<40 { expectScores(many, row: row, of: reference[row], "row \(row)") }
        expectScores(try model.step(tokens(40..<41), scores: .last), row: 0, of: reference[40], "one row")
    }

    @Test(arguments: [(1, ScoredRows.last), (8, .all), (64, .all), (512, .last)])
    func theFirstStepMakesNoPipelineOrBuffer(rows: Int, scores: ScoredRows) throws {
        let model = try model(TinyLlama(.llama).open())
        let made = model.matmul.made
        _ = try model.step(tokens(0..<rows), scores: scores)
        #expect(model.matmul.made == made, "\(rows) rows made \(model.matmul.made - made)")
    }

    /// The input of `ffn_down` is a product of two activations: here 640,000 for one word, ten times what a half holds,
    /// and nothing for the others. It may stand in any row of a step.
    @Test(arguments: [TinyLlama.Kind.llama, .qwen2], Path.allCases)
    func anActivationBeyondAHalfsRange(kind: TinyLlama.Kind, path: Path) throws {
        var tiny = TinyLlama(kind, layers: 1)
        let width = tiny.width, feedForward = tiny.feedForward
        // Only the spoiled word has anything in column 3, and attention adds nothing, so that column reaches the
        // feed-forward part as it is.
        var table = tiny.values("token_embd.weight")
        for token in 0..<vocabulary { table[token * width + 3] = 0 }
        for column in 0..<width { table[Int(spoiled) * width + column] = column == 3 ? 1 : 0 }
        tiny.store("token_embd.weight", [width, vocabulary], table)
        tiny.store("blk.0.attn_output.weight", [tiny.queryHeads * 128, width],
                   [Float](repeating: 0, count: tiny.queryHeads * 128 * width))
        tiny.store("blk.0.ffn_norm.weight", [width], [Float](repeating: 1, count: width))
        // The first neuron reads that column alone, a hundredfold in gate and up: (100 · 8)² for the spoiled word.
        for name in ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"] {
            var weights = tiny.values(name)
            for column in 0..<width { weights[column] = column == 3 ? 100 : 0 }
            tiny.store(name, [width, feedForward], weights)
        }
        var down = tiny.values("blk.0.ffn_down.weight")
        down[5 * feedForward] = 1e-3
        tiny.store("blk.0.ffn_down.weight", [feedForward, width], down)

        let model = try model(tiny.open(), path: path)
        let reference = PlainReference(tiny: tiny)
        for rows in [1, 8, 64] {
            for place in 0..<rows {
                var text = tokens(0..<rows)
                text[place] = spoiled
                let expected = reference.scores(text)
                model.reset()
                let result = try model.step(text, scores: .all)
                // The word itself, its neighbours and the step's ends: all 64 rows of 64 texts would add nothing.
                for row in Set([0, place, max(0, place - 1), min(rows - 1, place + 1), rows - 1]).sorted() {
                    expectScores(result, row: row, of: expected[row], "\(rows) rows, large in \(place), row \(row)")
                }
            }
        }
    }

    @Test func memoryIsKeptAndLimited() throws {
        let file = try TinyLlama(.llama).open()
        let model = try model(file)
        #expect(model.keepResidentSeconds == 180)
        model.keepResidentSeconds = 0
        #expect(model.keepResidentSeconds == 0)
        #expect(throws: ModelError.self) {
            _ = try LlamaModel(gpu: gpu, file: file, contextTokens: 600, maxRows: 8, maxGuesses: 63,
                               stream: CommandStream(gpu: gpu), workingSetLimit: 1)
        }
    }

    @Test(arguments: TinyLlama.Kind.allCases)
    func openModelTakesThePlainKinds(kind: TinyLlama.Kind) throws {
        let file = try TinyLlama(kind).open()
        let model = try openModel(gpu: gpu, file: file, contextTokens: 100)
        let brief = try openModel(gpu: gpu, file: file, contextTokens: 100, keepResidentSeconds: 0)
        #expect((brief as? LlamaModel)?.keepResidentSeconds == 0)
        #expect(model is LlamaModel)
        #expect(model.maxRows == 512 && model.maxGuesses == 63 && model.vocabulary == vocabulary && !model.canGuess)
        #expect(try model.draft(after: 1, count: 4).isEmpty)
        #expect(try openModel(gpu: gpu, file: file, contextTokens: 100, maxRows: 16, maxGuesses: 7).maxGuesses == 7)
        #expect(throws: ModelError.noGuessingLayer) {
            _ = try openModel(gpu: gpu, file: file, contextTokens: 100, guessing: .full)
        }
    }

    @Test func openModelRefusesByName() throws {
        var other = TinyLlama(.llama, vocabulary: 300)
        other.metadata["general.architecture"] = .string("gemma3")
        #expect(throws: ModelError.unsupportedSetting(key: "general.architecture", found: "gemma3")) {
            _ = try openModel(gpu: gpu, file: other.open(), contextTokens: 100)
        }
        var unread = TinyLlama(.llama, vocabulary: 300)
        unread.add("output.bias", [300], 0...1)
        #expect(throws: ModelError.unreadTensor("output.bias")) {
            _ = try openModel(gpu: gpu, file: unread.open(), contextTokens: 100)
        }
    }
}
