import DendriteTestSupport
import Foundation
import Testing
@testable import dendrite_proof

private let folders: [(String, ModelFile)] = [
    ("reference", .iq4Of27B), ("reference-27b-q4", .q4Of27B), ("reference-4b-q4", .q4Of4B),
    ("reference-9b-q8", .q8Of9B), ("reference-9b-q8-mtp", .q8Of9BGuessing),
]

/// Which model a reference folder's answers were recorded from. The committed folders are read where they lie; nothing
/// here loads a model.
@Suite struct ReferenceModelTests {
    private static let fixtures = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .appending(path: "Fixtures")

    /// Each folder's answers, by its own model file's size.
    @Test(arguments: folders.indices)
    func theCommittedFoldersAreTakenByTheirOwnFiles(index: Int) throws {
        struct Recorded: Decodable {
            struct How: Decodable { let model: GuessModel? }
            let how: How?
            let model: GuessModel?
        }
        let (folder, own) = folders[index]
        let directory = Self.fixtures.appending(path: folder)
        let answers = try FileManager.default.contentsOfDirectory(atPath: directory.path).filter {
            $0.hasSuffix(".json") && $0 != "tokens.json" && $0 != "prompts.json"
        }
        #expect(answers.count >= 9)
        for name in answers {
            let file = try JSONDecoder().decode(Recorded.self, from: Data(contentsOf: directory.appending(path: name)))
            let model = try #require(file.how?.model ?? file.model, "\(folder)/\(name) records no model")
            try requireRecordedModel(model, in: name, bytes: own.rawValue)
        }
    }

    /// Every reading of a plain file was made by a program that records the model.
    @Test func aPlainFilesReadingThatRecordsNoModelIsRefused() throws {
        for architecture in ["llama", "mistral3", "qwen2", "qwen3"] {
            #expect(throws: ProofFailure.self) {
                try requireRecordedModel(nil, in: "long.1.json", bytes: 5, architecture: architecture)
            }
        }
        // The older folders of the Qwen3.5 files have some without.
        try requireRecordedModel(nil, in: "code.1.json", bytes: 5, architecture: "qwen35")
    }

    @Test func theTablesGoToTheResultsPageOfTheFilesKind() {
        #expect(resultsPage(architecture: "qwen35") == "docs/whole-model-results.md")
        #expect(resultsPage(architecture: "mistral3") == "docs/llama-mistral-results.md")
    }

    /// What a command says when it is given a folder of another model, here a tiny made-up one.
    private func failure(_ command: any ProofCommand.Type, folder: String) throws -> String {
        let model = try TinyModel(seed: 3).write()
        defer { try? FileManager.default.removeItem(at: model) }
        do {
            try command.run(["--dir", Self.fixtures.appending(path: folder).path, "--model", model.path])
            return ""
        } catch {
            return "\(error)"
        }
    }

    @Test func compareRefusesAnotherModelsFolder() throws {
        let message = try failure(Compare.self, folder: "reference-4b-q4")
        #expect(message.contains("recorded from another model") && message.contains("2740937888"), "\(message)")
    }

    @Test(arguments: [("reference-27b-q4", "guesses.1.json"), ("reference-9b-q8-mtp", "guesses.json")])
    func guessesRefusesAnotherModelsFolder(folder: String, file: String) throws {
        let message = try failure(GuessRun.self, folder: folder)
        #expect(message.hasPrefix("\(file) was recorded from another model"), "\(message)")
    }
}
