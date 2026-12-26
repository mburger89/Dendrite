import DendriteTestSupport
import Foundation
import Testing

/// Which captures and limits a model file gets. No GPU, no model.
@Suite struct ModelFileTests {
    private static func captured(_ index: String) throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("captured-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(index.utf8).write(to: folder.appendingPathComponent("index.json"))
        return folder
    }

    @Test func theFourNewFilesRefuseCapturesOfManyRowsAtOnce() throws {
        let many = try Self.captured(#"{"rows":5}"#), one = try Self.captured(#"{"rows":5,"atOnce":1}"#)
        defer { for folder in [many, one] { try? FileManager.default.removeItem(at: folder) } }
        for file in ModelFile.allCases where file != .iq4Of27B {
            try requireFittingCaptures(one, for: file)
            let refusal = #expect(throws: CapturesNotOneRowAtATime.self) { try requireFittingCaptures(many, for: file) }
            #expect(refusal?.description.contains("dendrite-check capture --rows 1") == true)
        }
        for file: ModelFile? in [.iq4Of27B, nil] {
            try requireFittingCaptures(many, for: file)
            try requireFittingCaptures(one, for: file)
        }
    }

    @Test func otherFilesGetTheLimitsOfTheMeasuredOne() {
        for limits in [Limits(.iq4Of27B), Limits(nil)] {
            #expect(limits.shortLayerThreeOutput == 1e-5)
            #expect(limits.deltaNetPrompt == 1e-3)
            #expect(limits.guessingHeadNorm == 1e-3)
            for name in ["c512", "c1", "c5", "r5"] { #expect(limits.otherPaths(name) == 1e-3) }
        }
    }

    @Test func aFileIsToldByItsSize() {
        #expect(ModelFile(path: "/nonexistent") == nil)
        #expect(Set(ModelFile.allCases.map(\.rawValue)).count == 5)
    }
}
