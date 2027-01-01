@testable import Dendrite
import Foundation
import Testing

@Test func theExamplesJoinerWaitsForAWholeCharacter() {
    var joiner = Joiner(), text = ""
    for byte in Array("a é € 😀".utf8) {
        joiner.bytes.append(byte)
        let piece = joiner.take()
        #expect(!piece.contains("\u{FFFD}"))
        text += piece
    }
    #expect(text == "a é € 😀")
    #expect(joiner.bytes.isEmpty)
}

@Test(.enabled(if: sessionsRun), arguments: [Kind.plain, .qwen])
func theExampleRuns(_ kind: Kind) throws {
    let model = try ModelFileOnDisk(kind, steady: true)
    let saved = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: saved) }
    try chat(model: model.url, contextTokens: 4096, saved: saved)
    // The example ends quietly where its saved chat does not fit, so that is asked here.
    let options = DendriteOptions(contextTokens: 4096)
    let session = try MetalEngine().open(model.url, options) { _ in true }
    defer { session.close() }
    #expect(try restore(session, of: model.url, from: saved))
}
