import Foundation
import Testing
@testable import dendrite_proof

/// The reference folders of the other model files hold llama.cpp's answers but no texts. None of this touches the GPU:
/// `compare` reads every file before the model.
@Suite struct ReferenceInputTests {
    /// A folder `reference` with the inputs of a text `code`, and `reference-x` beside it, empty.
    private func folders(_ body: (_ shared: URL, _ own: URL) throws -> Void) throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "dendrite-input-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let shared = root.appending(path: "reference"), own = root.appending(path: "reference-x")
        for folder in [shared, own] { try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true) }
        let ids = Array(repeating: 1, count: CompareLimits.textTokens)
        try JSONEncoder().encode(["texts": ["code": ids], "prompts": [:]]).write(to: shared.appending(path: "tokens.json"))
        try body(shared, own)
    }

    private func failure(comparing folder: URL) -> String {
        do {
            try Compare.run(["--dir", folder.path, "--model", "/nonexistent", "--texts", "code"])
            return ""
        } catch {
            return "\(error)"
        }
    }

    @Test func aMissingInputComesFromTheFolderBesideIt() throws {
        try folders { shared, own in
            #expect(referenceInput("tokens.json", in: own).standardizedFileURL
                    == shared.appending(path: "tokens.json").standardizedFileURL)
            try Data().write(to: own.appending(path: "tokens.json"))
            #expect(referenceInput("tokens.json", in: own).standardizedFileURL
                    == own.appending(path: "tokens.json").standardizedFileURL)
        }
    }

    @Test func aMissingAnswerOfLlamaCppIsAnErrorEvenWithOneBesideTheFolder() throws {
        try folders { shared, own in
            // The ids came from beside the folder, so the first thing missed is the reading.
            try Data(#"{"top":[],"logProbabilities":[]}"#.utf8).write(to: shared.appending(path: "code.512.json"))
            let message = failure(comparing: own)
            #expect(message.hasPrefix("code.512.json"), "\(message)")
        }
    }

    @Test func guessesAreReadWithAndWithoutTheModelThatMadeThem() throws {
        let text = #""texts":[{"name":"code","positions":[0],"guesses":[[1]],"second":[[2]],"best":[[1.0]],"gap":[[0.5]]}]"#
        for model in ["", #""model":{"bytes":1,"fileType":"7"},"#] {
            let file = try GuessReference.decode(Data("{\"depth\":1,\(model)\(text)}".utf8))
            #expect(file.texts.first?.guesses == [[1]])
        }
    }
}
