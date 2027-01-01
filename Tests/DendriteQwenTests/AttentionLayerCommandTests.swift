import Testing
@testable import dendrite_proof

/// `attention-layer` says so when a setting it was given would do nothing.
@Suite struct AttentionLayerCommandTests {
    @Test(arguments: [["--shape", "32/8/128"], ["--piece", "layer", "--shape", "32/8/128"]])
    func aShapeForAModelsLayerIsRefused(arguments: [String]) {
        let refusal = #expect(throws: ProofFailure.self) { try AttentionLayerTiming.run(arguments) }
        #expect(refusal?.description.contains("--shape goes with --piece step") == true,
                "\(refusal?.description ?? "")")
    }
}
