import DendriteOps
import DendriteQwen
import DendriteTestSupport
import Testing

/// The size of a model's running state, which a checkpoint takes. No GPU, no model.
@Suite struct StateSizeTests {
    /// The 27B has 48 delta-net layers of rows of 5120, and a step rolls back its guesses and the token before them.
    @Test func theRunningStateOfThe27BHasItsSize() {
        let shape = DeltaNetShape(.qwen27B)
        func model(maxGuesses: Int) -> Int { 48 * DeltaNetState.fixedBytes(shape: shape, maxRollback: maxGuesses + 1) }
        #expect(16 + model(maxGuesses: 7) + 5120 * 4 == 188_518_416)
        #expect(16 + model(maxGuesses: 0) == 160_843_792)
    }

    /// Position and carried count, the delta-net layers' state, and with guessing the guessing layer's last row.
    @Test(arguments: [0, 7], [false, true])
    func aModelsStateIsThatOfItsLayers(maxGuesses: Int, guessing: Bool) throws {
        let configuration = try QwenConfiguration(file: TinyModel(seed: 1).open())
        let layer = DeltaNetState.fixedBytes(shape: DeltaNetShape(.qwen27B), maxRollback: maxGuesses + 1)
        #expect(QwenModel.fixedStateBytes(configuration: configuration, maxGuesses: maxGuesses, guessing: guessing)
            == 16 + 2 * layer + (guessing ? TinyModel.width * 4 : 0))
    }
}
