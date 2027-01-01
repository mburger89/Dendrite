import Dendrite
import DendriteGGUF
import DendriteLlama
import DendriteMetal
import Foundation

/// An input of a reference folder (a text, its ids, the prompts). The folders of the other Qwen3.5 and 3.8 files hold no
/// texts of their own, so what is not there is taken from the folder `reference` beside it. Never used for llama.cpp's
/// answers.
func referenceInput(_ name: String, in directory: URL) -> URL {
    let own = directory.appending(path: name)
    if FileManager.default.fileExists(atPath: own.path) { return own }
    return directory.standardizedFileURL.deletingLastPathComponent().appending(path: "reference/\(name)")
}

/// Refuses to take from the folder `reference` what `directory` lacks, for a model that folder was not made for: another
/// architecture or vocabulary gives other ids, and figures from them would mean nothing.
func requireOwnInputs(_ files: [String], in directory: URL, architecture: String, vocabulary: Int) throws {
    guard architecture != "qwen35" || vocabulary != 248_320 else { return }
    for file in files where !FileManager.default.fileExists(atPath: directory.appending(path: file).path) {
        throw ProofFailure("\(directory.lastPathComponent) has no \(file), and that of the folder reference was made for "
            + "another model than this \(architecture) file with \(vocabulary) tokens")
    }
}

/// Refuses answers that were recorded from another model file than the one being run, which `bytes` is the size of. Only
/// for the Qwen3.5 and 3.8 files, whose first folders were made before the model was recorded, is a file that records
/// none let through.
func requireRecordedModel(_ recorded: GuessModel?, in file: String, bytes: Int,
                          architecture: String = "qwen35") throws {
    guard let recorded else {
        guard architecture != "qwen35" else { return }
        throw ProofFailure("\(file) records no model, and the answers for a \(architecture) file have to name theirs")
    }
    guard recorded.bytes != bytes else { return }
    throw ProofFailure("\(file) was recorded from another model (a file of \(recorded.bytes) bytes) than the one being run "
        + "(\(bytes) bytes): give the folder of this model's answers, or that model")
}

/// The page that the tables of a file's comparison go into.
func resultsPage(architecture: String) -> String {
    architecture == "qwen35" ? "docs/whole-model-results.md" : "docs/llama-mistral-results.md"
}

/// The whole model beside llama.cpp's reference answers (Tests/Fixtures/reference). The judging is in CompareJudging.swift.
enum Compare: ProofCommand {
    static let name = "compare"
    static let usage = """
        compare --dir Tests/Fixtures/reference [--model PATH (default: $DENDRITE_MODEL)] [--steps 512,8,1]
              [--texts code,english,german,data]
        compare --long DIR [--model PATH] [--judge-from POSITION] [--first-step ROWS]
          Reads the reference texts in steps of those sizes and writes the three greedy texts, and judges the answers
          against llama.cpp's. Loads the whole model. Fails unless everything passes, and always when something was left out.
          --long judges one long text, DIR/long.*, instead: all of it in steps of 512 and 8, its end one token at a time.
          --judge-from also judges the positions from POSITION on by themselves, and reads one at a time from there on.
          --first-step reads in steps of 512 once more, beginning with a step of ROWS.
          --without-query-scale leaves the file's query scale out, to see that the comparison then fails.
        """

    static let valueOptions: Set<String> = ["--model", "--dir", "--steps", "--texts", "--long",
                                            "--judge-from", "--first-step"]
    static let flags: Set<String> = ["--without-query-scale"]

    private static let maxRows = 512

    // The reference files.
    private struct Tokens: Decodable {
        let texts: [String: [Int32]]
        let prompts: [String: [Int32]]
        /// The start token every text and prompt begins with; absent where the vocabulary adds none.
        let start: Int32?
    }
    private struct ReadingFile: Decodable {
        let top: [[Float]]
        let logProbabilities: [Float]
    }
    private struct Prompt: Decodable { let name: String }
    private struct GreedyFile: Decodable {
        struct Text: Decodable {
            let name: String
            let promptTokens, written: [Int32]
            let ended: Bool
            let top, replayedTop: [[Float]]
        }
        let texts: [Text]
    }
    /// Which model file made a reading or the greedy texts.
    private struct Recorded: Decodable {
        struct How: Decodable {
            let model: GuessModel?
            let tokensPerDecode: Int?
        }
        let how: How?
    }
    private struct Text {
        let name: String
        let ids: [Int32]
        let batched, single: ReferenceReading
    }

    private static func read<T: Decodable>(_ type: T.Type, _ file: String, in directory: URL) throws -> T {
        let input = file == "tokens.json" || file == "prompts.json"
        do {
            let url = input ? referenceInput(file, in: directory) : directory.appending(path: file)
            return try JSONDecoder().decode(type, from: Data(contentsOf: url))
        } catch {
            throw ProofFailure("\(file): \(error.localizedDescription)")
        }
    }

    private static func requireRecordedModel(_ files: [String], in directory: URL, file model: GGUFFile) throws {
        let architecture = try architecture(of: model)
        for file in files {
            try dendrite_proof.requireRecordedModel(read(Recorded.self, file, in: directory).how?.model, in: file,
                                                    bytes: model.mappingLength, architecture: architecture)
        }
    }

    private static func requireOneTokenReadings(_ files: [String], in directory: URL, file: GGUFFile) throws {
        let architecture = try architecture(of: file)
        for name in files {
            try requireOneTokenReading(read(Recorded.self, name, in: directory).how?.tokensPerDecode, in: name,
                                       architecture: architecture)
        }
    }

    private static func lists(_ values: [[Float]], of count: Int, _ file: String) throws -> [[ScoredToken]] {
        try values.map {
            let list = try tokenList($0)
            guard list.count == count else { throw ProofFailure("\(file): a list of \(list.count) tokens, not \(count)") }
            return list
        }
    }

    private static func reading(_ file: String, in directory: URL) throws -> ReferenceReading {
        let contents = try read(ReadingFile.self, file, in: directory)
        return ReferenceReading(top: try lists(contents.top, of: CompareLimits.listed, file),
                                logProbabilities: contents.logProbabilities.map(Double.init))
    }

    static func run(_ arguments: [String]) throws {
        guard let model = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let numbers = try ["judge-from", "first-step"].map { name in
            try option(name, in: arguments).map { text in
                guard let number = Int(text) else { throw ProofFailure("--\(name) takes a number") }
                return number
            }
        }
        if try option("long", in: arguments) == nil, numbers.contains(where: { $0 != nil }) {
            throw ProofFailure("--judge-from and --first-step belong to --long")
        }
        let unscaled = arguments.contains("--without-query-scale")
        if let folder = try option("long", in: arguments) {
            guard try ["dir", "steps", "texts"].allSatisfy({ try option($0, in: arguments) == nil }) else {
                throw ProofFailure("--long takes no --dir, --steps or --texts")
            }
            return try runLong(model: model, directory: URL(filePath: folder), judgeFrom: numbers[0], firstStep: numbers[1],
                               withoutQueryScale: unscaled)
        }
        guard let folder = try option("dir", in: arguments) else { throw ProofFailure("--dir is needed") }
        let steps = try (option("steps", in: arguments) ?? CompareLimits.steps.map(String.init).joined(separator: ","))
            .split(separator: ",", omittingEmptySubsequences: false).map {
                guard let step = Int($0), (1...maxRows).contains(step) else { throw ProofFailure("--steps takes numbers from 1 to \(maxRows)") }
                return step
            }
        let names = try (option("texts", in: arguments) ?? CompareLimits.texts.joined(separator: ","))
            .split(separator: ",", omittingEmptySubsequences: false).map {
                guard CompareLimits.texts.contains(String($0)) else { throw ProofFailure("--texts takes \(CompareLimits.texts.joined(separator: ", "))") }
                return String($0)
            }
        try requireNoRepeats(steps, in: "--steps")
        try requireNoRepeats(names, in: "--texts")

        // Every file is read before the model, so that a missing or broken one costs no load.
        let directory = URL(filePath: folder)
        let tokens = try read(Tokens.self, "tokens.json", in: directory)
        let texts = try names.map { name in
            guard let ids = tokens.texts[name] else { throw ProofFailure("tokens.json: no text \(name)") }
            try requireTextLength(ids.count, of: name)
            let text = Text(name: name, ids: ids, batched: try reading("\(name).512.json", in: directory),
                            single: try reading("\(name).1.json", in: directory))
            guard text.batched.top.count == ids.count, text.single.top.count == ids.count else {
                throw ProofFailure("\(name): \(ids.count) tokens, but the readings have other lengths")
            }
            return text
        }
        let greedy = try read(GreedyFile.self, "greedy.json", in: directory).texts
        let prompts = try read([Prompt].self, "prompts.json", in: directory).map(\.name)
        try requireGreedyNames(greedy.map(\.name), prompts: prompts)
        guard !greedy.isEmpty else { throw ProofFailure("greedy.json: no texts") }
        for text in greedy {
            guard tokens.prompts[text.name] == text.promptTokens, !text.promptTokens.isEmpty,
                  text.written.count == CompareLimits.greedyTokens || text.ended else {
                throw ProofFailure("greedy.json: \(text.name) does not fit tokens.json, or is short")
            }
        }

        let file = try GGUFFile(url: URL(filePath: model))
        if unscaled { try requireQueryScale(file) }
        // First: that the answers are of another model file says more than that the folder's inputs don't fit it.
        try requireRecordedModel(names.flatMap { ["\($0).512.json", "\($0).1.json"] } + ["greedy.json"], in: directory,
                                 file: file)
        let deciding = try requireFittingInputs(["tokens.json", "prompts.json"] + names.map { "\($0).txt" }, in: directory,
                                                file: file)
        try requireOneTokenReadings(names.map { "\($0).1.json" }, in: directory, file: file)
        let tokenizer = try Tokenizer(file: file)
        try requireStarts(tokens, tokenizer.startToken)
        let gpu = try GPU()
        var failures: [String] = []

        for name in names {
            let written = try String(contentsOf: referenceInput("\(name).txt", in: directory), encoding: .utf8)
            let same = tokenizer.encode(written, parsesSpecial: false, addsStart: true) == tokens.texts[name]
            print("tokenizer, \(name): \(same ? "the committed ids" : "OTHER IDS than the committed ones")")
            if !same { failures.append("the tokenizer gives other ids for \(name)") }
        }

        let loaded = try open(gpu, file, contextTokens: compareContext(prompts: greedy.map(\.promptTokens.count),
                                                                      texts: texts.map(\.ids.count)),
                              withoutQueryScale: unscaled)

        func token(_ id: Int) -> String { tokenCell(id, tokenizer.bytes(of: Int32(id))) }
        var stepResults: [(Int, StepJudgement)] = []
        var differences: [String] = []
        for step in steps {
            let cases = try texts.map { text in
                TextCase(name: text.name, ours: try readText(text, on: loaded, step: step), batched: text.batched, single: text.single)
            }
            let judged = try judgeStep(cases, deciding: deciding.texts)
            stepResults.append((step, judged))
            let rows = differenceRows(judged.differences, step: "\(step)", token: token)
            differences += rows
            // Shown as they come, so that a run that stops early has still said something.
            show("Texts, \(step) to a step: \(judged.positions) positions", picksHeader + [picksRow(step, judged)])
            show(nil, differenceHeader(textDifferenceNames) + rows)
            failures += judged.failures.map { "step \(step): \($0)" }
        }

        let endOfText = Set(tokenizer.endOfText.map(Int.init))
        var greedySummary: [String] = []
        var greedyDifferences: [String] = []
        for text in greedy {
            let reference = GreedyReference(written: text.written.map(Int.init),
                                            top: try lists(text.top, of: CompareLimits.greedyListed, "greedy.json"),
                                            replayedTop: try lists(text.replayedTop, of: CompareLimits.greedyListed, "greedy.json"))
            let free = try judgeFree(text.name, try writeFreely(text, reference, on: loaded, endOfText: endOfText), reference,
                                     endOfText: endOfText, deciding: deciding.greedy)
            let fed = try judgeGreedy(text.name, try readWritten(text, reference, on: loaded), reference,
                                      deciding: deciding.greedy)
            let summary = greedyRows(text.name, free: free, fed: fed, positions: reference.written.count)
            let rows = differenceRows(free.first.map { [$0] } ?? [], step: "free", token: token)
                + differenceRows(fed.differences, step: "fed", token: token)
            greedySummary += summary
            greedyDifferences += rows
            show("Greedy, \(text.name)", greedyHeader + summary)
            show(nil, differenceHeader(greedyReadings) + rows)
            failures += free.failures + fed.failures
        }

        show("Tables for \(resultsPage(architecture: try architecture(of: file)))", picksHeader + stepResults.map { picksRow($0.0, $0.1) })
        show(nil, meanHeader + stepResults.flatMap { meanRows($0.0, $0.1) })
        show(nil, differenceHeader(textDifferenceNames) + differences)
        show(nil, spreadHeader + spreadRows(stepResults))
        show(nil, greedyHeader + greedySummary)
        show(nil, differenceHeader(greedyReadings) + greedyDifferences)

        if let partial = partialRun(steps: steps, texts: names) { failures.append(partial) }
        print("")
        guard failures.isEmpty else {
            throw ProofFailure("FAILED\n" + failures.map { "  \($0)" }.joined(separator: "\n"))
        }
        print("PASSED")
    }

    private static func open(_ gpu: GPU, _ file: GGUFFile, contextTokens: Int,
                             withoutQueryScale: Bool) throws -> any LanguageModel {
        guard withoutQueryScale else {
            return try openModel(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows)
        }
        // Said in the output, so that such a run is never taken for a comparison of the model as it is.
        print("the query scale is left out")
        return try LlamaModel(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows,
                              withoutQueryScale: true)
    }

    /// Holds the inputs against the model before it is loaded, and says which readings decide for its architecture.
    private static func requireFittingInputs(_ inputs: [String], in directory: URL, file: GGUFFile) throws -> Deciding {
        let name = try architecture(of: file)
        let vocabulary = file.longArrays["tokenizer.ggml.tokens"]?.count ?? 0
        try requireOwnInputs(inputs, in: directory, architecture: name, vocabulary: vocabulary)
        return Deciding(architecture: name)
    }

    /// Every text and prompt begins with the start token the file's own tokenizer adds, once, or with none.
    private static func requireStarts(_ tokens: Tokens, _ startToken: Int32?) throws {
        guard tokens.start == startToken else {
            throw ProofFailure("tokens.json has start token \(tokens.start.map(String.init) ?? "none"), and this model wants "
                + "\(startToken.map(String.init) ?? "none")")
        }
        for (name, ids) in tokens.texts.merging(tokens.prompts, uniquingKeysWith: { first, _ in first }) {
            try requireStart(ids, startToken, of: name)
        }
    }

    /// One text longer than the others, to see that the answers stay the same deep into a context.
    private static func runLong(model path: String, directory: URL, judgeFrom: Int?, firstStep: Int?,
                                withoutQueryScale: Bool) throws {
        let name = "long"
        let tokens = try read(Tokens.self, "tokens.json", in: directory)
        guard let ids = tokens.texts[name], ids.count > CompareLimits.longSinglePositions else {
            throw ProofFailure("tokens.json: no text \(name) of more than \(CompareLimits.longSinglePositions) tokens")
        }
        let readings = try longReadings(count: ids.count, judgeFrom: judgeFrom, firstStep: firstStep)
        let text = Text(name: name, ids: ids, batched: try reading("\(name).512.json", in: directory),
                        single: try reading("\(name).1.json", in: directory))
        guard text.batched.top.count == ids.count, text.single.top.count == ids.count else {
            throw ProofFailure("\(name): \(ids.count) tokens, but the readings have other lengths")
        }

        let file = try GGUFFile(url: URL(filePath: path))
        if withoutQueryScale { try requireQueryScale(file) }
        try requireRecordedModel(["\(name).512.json", "\(name).1.json"], in: directory, file: file)
        let deciding = try requireFittingInputs(["tokens.json", "\(name).txt"], in: directory, file: file)
        try requireOneTokenReadings(["\(name).1.json"], in: directory, file: file)
        let tokenizer = try Tokenizer(file: file)
        try requireStarts(tokens, tokenizer.startToken)
        let gpu = try GPU()
        let written = try String(contentsOf: referenceInput("\(name).txt", in: directory), encoding: .utf8)
        guard tokenizer.encode(written, parsesSpecial: false, addsStart: true) == ids else {
            throw ProofFailure("the tokenizer gives other ids for \(name)")
        }
        let loaded = try open(gpu, file, contextTokens: ids.count, withoutQueryScale: withoutQueryScale)

        func token(_ id: Int) -> String { tokenCell(id, tokenizer.bytes(of: Int32(id))) }
        var failures: [String] = []
        for asked in readings {
            let ours = try readText(text, on: loaded, step: asked.step, from: asked.from, firstStep: asked.firstStep)
            let whole = TextCase(name: name, ours: ours, batched: text.batched.from(asked.from),
                                 single: text.single.from(asked.from))
            let named = "\(asked.step) to a step" + (asked.firstStep.map { " after a first of \($0)" } ?? "")
            // The later positions are also judged by themselves: among all of them their differences would count for little.
            var starts = [asked.from]
            if let judgeFrom, judgeFrom > asked.from { starts.append(judgeFrom) }
            for first in starts {
                var judged = try judgeStep([whole.from(first - asked.from)], deciding: deciding.texts)
                for index in judged.differences.indices { judged.differences[index].position += first }
                show("\(named): positions \(first) to \(ids.count - 1)", picksHeader + [picksRow(asked.step, judged)])
                show(nil, meanHeader + meanRows(asked.step, judged))
                show(nil, differenceHeader(textDifferenceNames)
                    + differenceRows(judged.differences, step: "\(asked.step)", token: token))
                show(nil, spreadHeader + spreadRows([(asked.step, judged)]))
                fflush(stdout)
                failures += judged.failures.map { "\(named), from position \(first): \($0)" }
            }
        }
        print("")
        guard failures.isEmpty else {
            throw ProofFailure("FAILED\n" + failures.map { "  \($0)" }.joined(separator: "\n"))
        }
        print("PASSED")
    }

    /// Reads a text from an empty model, `step` tokens at a time, scoring every row. Before `from` it is only read, in
    /// steps as large as they can be.
    private static func readText(_ text: Text, on model: some LanguageModel, step: Int, from: Int = 0,
                                 firstStep: Int? = nil) throws -> OurReading {
        model.reset()
        var rows: [PositionRow] = []
        var logs: [Double] = []
        for start in stride(from: 0, to: from, by: maxRows) {
            _ = try model.step(Array(text.ids[start..<min(start + maxRows, from)]), scores: .none)
        }
        for range in stepRanges(count: text.ids.count, from: from, step: step, firstStep: firstStep) {
            let chunk = Array(text.ids[range])
            let result = try model.step(chunk, scores: .all)
            for row in 0..<chunk.count {
                let position = range.lowerBound + row
                let scores = result.scores(row: row)
                let listed = (text.batched.top[position] + text.single.top[position]).map(\.id)
                rows.append(try PositionRow(scores: scores, wanted: listed, gpuPick: Int(result.topTokens[row])))
                if position + 1 < text.ids.count {
                    logs.append(try logProbability(scores, of: Int(text.ids[position + 1])))
                }
            }
        }
        return OurReading(rows: rows, logProbabilities: logs)
    }

    /// Writes as the model is used: the prompt in as few steps as it takes, then the GPU's own pick fed back, until the text ends or has
    /// its full length. The scores are read back only to be judged.
    private static func writeFreely(_ text: GreedyFile.Text, _ reference: GreedyReference, on model: some LanguageModel,
                                    endOfText: Set<Int>) throws -> [PositionRow] {
        model.reset()
        var rows: [PositionRow] = []
        var next = text.promptTokens
        while rows.count < CompareLimits.greedyTokens {
            let result = try readPrompt(next, maxRows: maxRows) { try model.step($0, scores: $1 ? .last : .none) }
            let pick = result.topTokens[0]
            let position = rows.count
            let listed = position < reference.written.count
                ? (reference.top[position] + reference.replayedTop[position]).map(\.id) : []
            rows.append(try PositionRow(scores: result.scores(row: 0), wanted: listed, gpuPick: Int(pick)))
            if endOfText.contains(Int(pick)) { break }
            next = [pick]
        }
        return rows
    }

    /// Reads the prompt and then llama.cpp's written tokens one at a time, keeping the row that chose each.
    private static func readWritten(_ text: GreedyFile.Text, _ reference: GreedyReference,
                                    on model: some LanguageModel) throws -> [PositionRow] {
        model.reset()
        var rows: [PositionRow] = []
        for position in text.written.indices {
            let next = position == 0 ? text.promptTokens : [text.written[position - 1]]
            let result = try readPrompt(next, maxRows: maxRows) { try model.step($0, scores: $1 ? .last : .none) }
            let listed = (reference.top[position] + reference.replayedTop[position]).map(\.id)
            rows.append(try PositionRow(scores: result.scores(row: 0), wanted: listed, gpuPick: Int(result.topTokens[0])))
        }
        return rows
    }

    // MARK: - Report

    private static let textDifferenceNames = ["batched", "single"]

    /// A Markdown table, under a heading if it starts a part.
    private static func show(_ heading: String?, _ table: [String]) {
        if let heading { print("\n== \(heading)") }
        print("")
        for line in table { print(line) }
    }
}
