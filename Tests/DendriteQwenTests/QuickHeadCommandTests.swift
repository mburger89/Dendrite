import DendriteTestSupport
import Foundation
import Testing
@testable import dendrite_proof

/// `quickhead` refuses a file it was not written for before it dispatches anything.
@Suite struct QuickHeadCommandTests {
    @Test func aTableOfAnotherWidthIsRefused() throws {
        let model = try TinyModel(seed: 5).write()
        let states = FileManager.default.temporaryDirectory.appending(path: "dendrite-states-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: model)
            try? FileManager.default.removeItem(at: states)
        }
        try FileManager.default.createDirectory(at: states, withIntermediateDirectories: true)
        try Data("[]".utf8).write(to: states.appending(path: "rows.json"))
        try Data().write(to: states.appending(path: "states.f32"))
        let refusal = #expect(throws: ProofFailure.self) {
            try QuickHeadCommand.run(["--model", model.path, "--states", states.path])
        }
        #expect(refusal?.description.contains("27B only") == true, "\(refusal?.description ?? "")")
    }
}
