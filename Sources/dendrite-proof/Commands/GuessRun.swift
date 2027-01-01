import DendriteGGUF
import DendriteMetal
import DendriteQwen
import Foundation

/// Our guesses over the committed texts beside llama.cpp's (a reference folder's guesses files). The judging is in
/// GuessJudging.swift.
enum GuessRun: ProofCommand {
    static let name = "guesses"
    static let usage = """
        guesses [--dir Tests/Fixtures/reference] [--head full|quick] [--model PATH (default: $DENDRITE_MODEL)]
          Drafts four tokens at the positions of the reference's chains, after reading just the text before each.
          Fails unless llama.cpp's guesses come out, but for near ties. Where a folder has a guesses.1.json, made with
          llama.cpp taking one token at a time, that file decides and guesses.json is judged beside it and only
          reported.
        """
    static let valueOptions: Set<String> = ["--model", "--dir", "--head"]
    static let flags: Set<String> = []

    /// Room for a text of 500 tokens and the guesses behind it.
    private static let contextTokens = 600

    private struct Tokens: Decodable { let texts: [String: [Int32]] }

    static func run(_ arguments: [String]) throws {
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        // Before anything of the reference folder, whose texts, taken from beside it, were made for these files alone.
        let file = try GGUFFile(url: URL(filePath: path))
        try requireQwen35(file, for: name)
        // The reference is llama.cpp's guesses, which come from the whole table, so that is the default here.
        let head = try Write.head(option("head", in: arguments) == nil ? ["--head", "full"] : arguments)
        let directory = URL(filePath: try option("dir", in: arguments) ?? "Tests/Fixtures/reference")
        // Before the model, which takes long to load.
        func read(_ name: String) -> Result<GuessReference, any Error>? {
            let path = directory.appending(path: name)
            guard FileManager.default.fileExists(atPath: path.path) else { return nil }
            return Result { try GuessReference.decode(Data(contentsOf: path)) }
        }
        let files = try GuessFiles(many: read("guesses.json"), single: read("guesses.1.json"))
        let reference = files.deciding
        let tokens = try JSONDecoder().decode(Tokens.self,
                                              from: Data(contentsOf: referenceInput("tokens.json", in: directory)))
        let texts = try reference.texts.map { text in
            guard let ids = tokens.texts[text.name], text.positions.allSatisfy(ids.indices.contains),
                  text.positions == text.positions.sorted() else {
                throw ProofFailure("\(text.name): no tokens for it, or its positions do not fit them")
            }
            return (name: text.name, ids: ids, positions: text.positions)
        }
        // `GuessFiles` has seen to it that the two files, where both judge, name the same model.
        try requireRecordedModel(reference.model, in: files.decidingName, bytes: file.mappingLength)
        let model = try QwenModel(gpu: GPU(), file: file, contextTokens: contextTokens, guessing: head)
        print("guesses scored with the \(try Write.headName(asked: head, used: model.guessingHead) ?? "no") head")
        var ours: [OurGuess] = []
        for text in texts {
            model.reset()
            ours += try draftedChains(text.name, tokens: text.ids, positions: text.positions, depth: reference.depth,
                                      read: { _ = try model.step($0, scores: .none) },
                                      draft: { try model.draft(after: $0, count: $1) })
        }
        let judged = try files.judge(ours)
        judged.lines.forEach { print($0) }
        guard judged.passed else { throw ProofFailure("the guesses did not pass") }
    }
}
