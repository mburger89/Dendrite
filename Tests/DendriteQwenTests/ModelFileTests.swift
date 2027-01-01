import DendriteGGUF
import DendriteQwen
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

    @Test func everyFileButTheMeasuredOneRefusesCapturesOfManyRowsAtOnce() throws {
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
        #expect(Set(ModelFile.allCases.map(\.rawValue)).count == 9)
    }

    /// The four files of the plain layer are judged as strictly as the measured one until their own figures are in.
    @Test func thePlainFilesAreToldAndGetNoWiderLimit() {
        let files: [ModelFile] = [.q4OfDevstral, .q4OfLlama8B, .q4OfQwen3Of8B, .q4OfCoder7B]
        #expect(files.map(\.rawValue) == [14_334_446_752, 4_920_739_232, 5_027_783_488, 4_683_074_048])
        for limits in files.map({ Limits($0) }) {
            #expect(limits.shortLayerThreeOutput == 1e-5 && limits.deltaNetPrompt == 1e-3)
            for name in ["c512", "c1", "c5", "r5"] { #expect(limits.otherPaths(name) == 1e-3) }
        }
    }
}

/// A qwen35 file is checked whole when its configuration is read, before anything is made of it. No GPU.
@Suite struct QwenFileTests {
    private func configuration(guessing: Bool = false,
                               _ change: (inout TinyModel) -> Void) throws -> QwenConfiguration {
        var tiny = TinyModel(seed: 1, guessing: guessing)
        change(&tiny)
        return try QwenConfiguration(file: tiny.open())
    }

    /// Delta-net, attention and guessing layer.
    @Test(arguments: ["blk.1.ssm_out.weight", "blk.2.attn_output.weight", "blk.3.nextn.enorm.weight",
                      "blk.3.attn_q.weight"])
    func everyLayersTensorsAreChecked(name: String) throws {
        #expect(throws: GGUFError.missingTensor(name)) {
            try configuration(guessing: true) { $0.tensors[name] = nil }
        }
        let shape = try #require(TinyModel(seed: 1, guessing: true).tensors[name]?.shape)
        #expect(throws: QwenError.wrongShape(tensor: name, expected: shape, found: shape + [1])) {
            try configuration(guessing: true) { $0.tensors[name]?.shape.append(1) }
        }
        #expect(throws: QwenError.unsupportedType(tensor: name, type: .f16)) {
            try configuration(guessing: true) { $0.tensors[name]?.type = .f16 }
        }
    }

    /// Some files say that they have a guessing layer and leave it out.
    @Test func theGuessingLayerIsOnlyWantedWhereTheFileHasOne() throws {
        #expect(try configuration(guessing: true) { _ in }.hasGuessingLayer)
        #expect(try !configuration { _ in }.hasGuessingLayer)
        let without = try configuration(guessing: true) { tiny in
            for name in tiny.tensors.keys where name.hasPrefix("blk.3.") { tiny.tensors[name] = nil }
        }
        #expect(!without.hasGuessingLayer && without.layers == 3)
    }

    @Test func aTensorThatNothingReadsIsLetThrough() throws {
        #expect(try configuration { $0.add("blk.1.extra.weight", [4], -1...1) }.layers == 3)
    }
}
