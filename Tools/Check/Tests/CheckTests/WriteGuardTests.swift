import Foundation
import Testing
@testable import dendrite_check

private let own = ModelInfo(bytes: 100, fileType: "15")
private let another = ModelInfo(bytes: 101, fileType: "15")

/// An empty folder of the given name, gone after `body`.
private func inFolder(_ name: String, _ body: (URL) throws -> Void) throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-check-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: root) }
    let folder = root.appendingPathComponent(name)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try body(folder)
}

private func put(_ text: String, _ name: String, in folder: URL) throws {
    try text.write(to: folder.appendingPathComponent(name), atomically: true, encoding: .utf8)
}

@Suite struct WriteGuardTests {
    @Test func aFolderNamedForAnotherFileIsRefused() throws {
        for (folder, name) in [("reference", "4b-q4"), ("reference-9b-q8", "9b-q8-mtp"), ("reference-27b-q4", "27b-iq4"),
                               ("reference-4b-q4", "unknown")] {
            try inFolder(folder) { url in
                #expect { try requireRightModel(writingIn: url, own, shortName: name) } throws: { "\($0)".contains(folder) }
            }
        }
    }

    @Test func itsOwnFolderAndFoldersForNoOneFileGoThrough() throws {
        for (folder, name) in [("reference", "27b-iq4"), ("reference-4b-q4", "4b-q4"), ("reference-long", "27b-iq4"),
                               ("scratch", "4b-q4")] {
            try inFolder(folder) { try requireRightModel(writingIn: $0, own, shortName: name) }
        }
        // A folder that is not there yet holds nothing.
        try inFolder("scratch") { try requireRightModel(writingIn: $0.appendingPathComponent("new"), own, shortName: "4b-q4") }
    }

    /// A header with the 4B's sizes is enough: the folder is refused before llama.cpp reads anything.
    @Test func theTextsOfAnotherModelsFolderAreNotRewritten() throws {
        try inFolder("reference") { folder in
            var file = Data("GGUF".utf8)
            func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { file.append(contentsOf: $0) } }
            let numbers: [(String, UInt32)] = [
                ("qwen35.embedding_length", 2560), ("qwen35.attention.head_count", 16), ("qwen35.ssm.time_step_rank", 32),
                ("qwen35.block_count", 32), ("general.file_type", 15),
            ]
            put(UInt32(3))
            put(UInt64(0))  // tensors
            put(UInt64(numbers.count + 1))
            let architecture = "general.architecture"
            put(UInt64(architecture.utf8.count))
            file.append(contentsOf: architecture.utf8)
            put(UInt32(8))  // string
            put(UInt64(6))
            file.append(contentsOf: "qwen35".utf8)
            for (key, value) in numbers {
                put(UInt64(key.utf8.count))
                file.append(contentsOf: key.utf8)
                put(UInt32(4))  // u32
                put(value)
            }
            while file.count % 32 != 0 { file.append(0) }
            let model = folder.appendingPathComponent("model.gguf")
            try file.write(to: model)
            #expect { try referenceTokens(modelPath: model.path, directory: folder) } throws: {
                "\($0)".contains("holds the answers of 27b-iq4")
            }
        }
    }

    @Test(arguments: ["greedy.json", "code.512.json", "guesses.json"])
    func answersOfAnotherModelAreNotReplaced(file: String) throws {
        let model = #"{"bytes":101,"fileType":"15"}"#
        let text = file == "guesses.json" ? #"{"depth":4,"model":\#(model),"texts":[]}"# : #"{"how":{"model":\#(model)}}"#
        try inFolder("scratch") { url in
            try put(text, file, in: url)
            #expect { try requireRightModel(writingIn: url, own, shortName: "4b-q4") } throws: { "\($0)".contains(file) }
            try requireRightModel(writingIn: url, another, shortName: "4b-q4")
        }
    }

    @Test func theFileToBeReplacedIsReadWhateverItsName() throws {
        try inFolder("scratch") { url in
            try put(#"{"model":{"bytes":101,"fileType":"15"}}"#, "out.txt", in: url)
            #expect(throws: CheckError.self) {
                try requireRightModel(writingIn: url, own, shortName: "4b-q4", replacing: url.appendingPathComponent("out.txt"))
            }
        }
    }

    @Test func filesThatNameNoModelAreNoObstacle() throws {
        try inFolder("scratch") { url in
            try put(#"{"texts":{},"prompts":{}}"#, "tokens.json", in: url)
            try put("[]", "prompts.json", in: url)
            try put(#"{"depth":4,"texts":[]}"#, "guesses.json", in: url)
            try requireRightModel(writingIn: url, own, shortName: "4b-q4")
        }
    }
}
