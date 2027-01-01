import Testing
import DendriteGGUF
import DendriteMetal
import DendriteTestSupport
@testable import DendriteModel
import DendriteLlama
import DendriteQwen

/// The real model code on the narrow made-up file, with made-up text for its tokens.
@Suite(.serialized) struct TinyModelWritingTests {
    /// A tokenizer of another model would give ids the model has other words for, or none.
    @Test func aTokenizerOfAnotherSizeIsRefused() throws {
        let gpu = try GPU()
        let model = try QwenModel(gpu: gpu, file: TinyModel(seed: 11).open(), contextTokens: 16)
        let tokenizer = try Tokenizer(file: openVocabulary(pre: "qwen35", tokens: ["a", "<|im_end|>"], types: [1, 3],
                                                           merges: []))
        #expect(throws: QwenError.self) { _ = try TextGenerator(model: model, tokenizer: tokenizer) }
    }

    /// The rounds of a short greedy reply: 0 without copying, and more with it, whether or not a copy was found.
    private func rounds(_ model: any LanguageModel, guessing: Guessing = .planned, copying: Copying? = nil) throws -> Int {
        let tokens = (0..<model.vocabulary - 1).map { "t\($0)" } + ["<|im_end|>"]
        let types = [Int32](repeating: 1, count: tokens.count - 1) + [3]
        let tokenizer = try Tokenizer(file: openVocabulary(pre: "qwen35", tokens: tokens, types: types, merges: []))
        let writer = if let copying {
            try TextGenerator(model: model, tokenizer: tokenizer, guessing: guessing, copying: copying)
        } else {
            try TextGenerator(model: model, tokenizer: tokenizer, guessing: guessing)
        }
        return try writer.write(prompt: [1, 2, 3, 1, 2, 3], settings: SamplerSettings(temperature: 0), limit: 6) { _ in true }
            .rounds
    }

    @Test func aQwenModelCopiesOnlyWhenAsked() throws {
        let gpu = try GPU()
        let plain = try QwenModel(gpu: gpu, file: TinyModel(seed: 11).open(), contextTokens: 32, maxRows: 8)
        #expect(try rounds(plain) == 0)
        #expect(try rounds(plain, guessing: .off) == 0)
        #expect(try rounds(plain, copying: .planned) > 0)
        #expect(try rounds(plain, copying: .fixed(match: 3, most: 7)) > 0)
    }

    @Test func aQwenModelThatGuessesCopiesOnlyWhenAskedAndNotGuessing() throws {
        let model = try QwenModel(gpu: GPU(), file: TinyModel(seed: 11, guessing: true).open(), contextTokens: 32,
                                  maxRows: 8, guessing: .full)
        #expect(try rounds(model, guessing: .off) == 0)
        #expect(try rounds(model, guessing: .off, copying: .planned) > 0)
        #expect(try rounds(model, guessing: .off, copying: .fixed(match: 3, most: 7)) > 0)
        // A round has guesses or copies: asking for both is refused, not half done.
        for copying in [Copying.planned, .fixed(match: 3, most: 7)] {
            #expect(throws: ModelError.self) { _ = try rounds(model, copying: copying) }
        }
        _ = try rounds(model, copying: .off)
    }

    /// A plain model copies unless told not to.
    @Test func aLlamaModelCopiesByDefault() throws {
        let gpu = try GPU()
        let model = try LlamaModel(gpu: gpu, file: TinyLlama(.llama, seed: 11).open(), contextTokens: 32, maxRows: 8)
        #expect(try rounds(model) > 0)
        #expect(try rounds(model, copying: .off) == 0)
    }

    @Test func writesWhatTheStepsPickAndASeedRepeatsIt() throws {
        let model = try QwenModel(gpu: GPU(), file: TinyModel(seed: 11).open(), contextTokens: 64, maxRows: 8,
                                  maxGuesses: 0)
        let prompt: [Int32] = (0..<19).map { Int32($0 * 431 + 7) }
        func write(_ settings: SamplerSettings) throws -> String {
            var text = ""
            _ = try writeText(model, bytes: { Array("\($0) ".utf8) }, endOfText: [], prompt: prompt,
                              settings: settings, limit: 12) {
                text += $0
                return true
            }
            return text
        }
        let greedy = try write(SamplerSettings(temperature: 0))

        model.reset()
        var expected = "", tokens = Array(prompt[16...])
        _ = try model.step(Array(prompt[0..<8]), scores: .none)
        _ = try model.step(Array(prompt[8..<16]), scores: .none)
        for _ in 0..<12 {
            let token = try model.step(tokens, scores: .last).topTokens[0]
            expected += "\(token) "
            tokens = [token]
        }
        #expect(greedy == expected)

        let warm = SamplerSettings(temperature: 1.5, topK: 0, topP: 0.95, minP: 0, seed: 3)
        let sampled = try write(warm)
        #expect(try write(warm) == sampled)
        #expect(sampled != greedy)
    }
}
