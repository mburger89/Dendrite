// Only this import of the engine: it is all that a user of `QwenModel` has.
import DendriteQwen
import Testing

struct ImportTests {
    @Test func theSharedPartsComeWithDendriteQwen() throws {
        var sampler = try Sampler(SamplerSettings(temperature: 0))
        let pick = try [Float(1), 3, 2].withUnsafeBufferPointer { try sampler.pick($0) }
        #expect(pick == 1)
        #expect(QwenError.emptyStep == ModelError.emptyStep)
        #expect(Guessing.off != .planned)
        // Compiles only if the generator and the tokenizer are found and `QwenModel` can be given to them.
        let generator: (QwenModel, Tokenizer) throws -> TextGenerator = { try TextGenerator(model: $0, tokenizer: $1) }
        _ = generator
        #expect((QwenModel.self as Any) is any LanguageModel.Type)
    }
}
