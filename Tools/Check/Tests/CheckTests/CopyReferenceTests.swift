import Foundation
import Testing
@testable import dendrite_check

@Suite struct CopyReferenceTests {
    @Test func aStretchThatThePromptHoldsCountsAsCopied() {
        let given: [Int32] = [1, 2, 3, 4, 5, 6]
        #expect(copiedShare(of: [1, 2, 3, 4], from: given, run: 3) == 1)
        // Two tokens in a row are too few; 3, 4, 5 count.
        #expect(copiedShare(of: [1, 2, 9, 3, 4, 5], from: given, run: 3) == 0.5)
        #expect(copiedShare(of: [6, 5, 4, 3], from: given, run: 3) == 0)
        #expect(copiedShare(of: [1], from: given, run: 3) == 0)
    }

    @Test func thereAreEightPromptsAndFourKeptApartForTuning() throws {
        let file = URL(fileURLWithPath: #filePath).appendingPathComponent("../../../../../Tests/Fixtures/copy-prompts.json")
            .standardizedFileURL
        let prompts = try JSONDecoder().decode(CopyPrompts.self, from: Data(contentsOf: file))
        #expect(prompts.prompts.count == 8 && prompts.tuning.count == 4)
        #expect(Set(prompts.all.map(\.name)).count == 12)
        #expect(Set(prompts.all.map(\.user)).count == 12)
    }

    @Test func onlyAMissingReplyFileIsEmpty() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("replies-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent("copy-replies.json")
        #expect(try writtenTexts(in: file).isEmpty)
        try Data("{".utf8).write(to: file)
        #expect(throws: (any Error).self) { try writtenTexts(in: file) }
    }
}
