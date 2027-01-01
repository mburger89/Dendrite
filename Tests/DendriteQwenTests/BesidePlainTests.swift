import DendriteGGUF
import DendriteTestSupport
import Testing
@testable import Dendrite
@testable import DendriteLlama
@testable import DendriteMetal
@testable import DendriteQwen

/// A Qwen3.5 model beside a plain one in one process: neither uses the other's kernels or buffers.
@Suite(.serialized) struct BesidePlainTests {
    private let gpu: GPU

    init() throws { gpu = try GPU() }

    @Test(arguments: TinyLlama.Kind.allCases)
    func inTurnsEachGivesWhatItGivesAlone(kind: TinyLlama.Kind) throws {
        let files = try [TinyModel(seed: 11).open(), TinyLlama(kind).open()]
        func load(_ file: GGUFFile) throws -> any LanguageModel {
            try openModel(gpu: gpu, file: file, contextTokens: 600)
        }
        let steps: [[Int32]] = [(0..<40).map { $0 * 7 + 3 }, [11], (0..<8).map { $0 + 100 }, [12]]
        let alone = try files.map { file in
            let model = try load(file)
            return try steps.map { Array(try model.step($0, scores: .last).scores(row: 0)) }
        }
        let models = try files.map(load)
        #expect(models[0] is QwenModel && models[1] is LlamaModel)
        for (step, tokens) in steps.enumerated() {
            for (index, model) in models.enumerated() {
                let scores = Array(try model.step(tokens, scores: .last).scores(row: 0))
                #expect(scores == alone[index][step], "model \(index), step \(step)")
            }
        }
    }

    /// Each type's own most guesses, and the guessing layer goes to the model that has one.
    @Test func openModelPicksQwen() throws {
        let model = try openModel(gpu: gpu, file: TinyModel(seed: 11).open(), contextTokens: 100)
        #expect(model is QwenModel && model.maxGuesses == 7 && !model.canGuess)
        let guessing = try openModel(gpu: gpu, file: TinyModel(seed: 11, guessing: true).open(), contextTokens: 100,
                                     guessing: .full)
        #expect(guessing.canGuess)
    }
}
