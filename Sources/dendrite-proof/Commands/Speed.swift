import DendriteGGUF
import DendriteMetal
import DendriteQwen
import DendriteSpeed
import Foundation

/// Our side of the speed comparison with llama.cpp. What is measured, and how, is `DendriteSpeed`'s, which
/// `dendrite-check speed` uses as well.
enum Speed: ProofCommand {
    static let name = "speed"
    static let usage = """
        speed [--model PATH (default: $DENDRITE_MODEL)] [--part write,check,read-512,read-2000,read-8000,pause|steady]
              [--turn N] [--rest SECONDS (default 5)] [--quick]
          Writing, checking guesses and reading with the whole model, one JSON line for each set. Loads the whole model.
          `steady` is a diagnosis: 512 tokens read 20 times at once and 10 times rested, a line for each.
        """
    static let valueOptions: Set<String> = ["--model", "--part", "--turn", "--rest"]
    static let flags: Set<String> = ["--quick"]

    static func run(_ arguments: [String]) throws {
        guard let model = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let parts = try (option("part", in: arguments)
            ?? SpeedPart.allCases.filter { $0 != .steady }.map(\.rawValue).joined(separator: ","))
            .split(separator: ",", omittingEmptySubsequences: false).map {
                guard let part = SpeedPart(rawValue: String($0)) else {
                    throw ProofFailure("--part takes \(SpeedPart.allCases.map(\.rawValue).joined(separator: ", "))")
                }
                return part
            }
        guard let turn = Int(try option("turn", in: arguments) ?? "1") else { throw ProofFailure("--turn takes a number") }
        guard let rest = Double(try option("rest", in: arguments) ?? "5"), rest >= 0 else {
            throw ProofFailure("--rest takes seconds")
        }
        let plan = SpeedPlan(quick: arguments.contains("--quick"))
        let first = plan.tokens()[0]

        // All that llama.cpp's load does too, the word list included.
        var engine: QwenSpeedEngine?
        let load = try milliseconds {
            let gpu = try GPU()
            let file = try GGUFFile(url: URL(filePath: model))
            let tokenizer = try Tokenizer(file: file)
            let qwen = try QwenModel(gpu: gpu, file: file, contextTokens: plan.contextTokens, maxRows: plan.stepTokens,
                                     maxGuesses: plan.maxGuesses)
            _ = try qwen.step([first], scores: .last)
            engine = QwenSpeedEngine(qwen, tokenizer, rows: plan.maxGuesses + 1)
        }
        guard let engine else { throw ProofFailure("nothing was loaded") }
        let run = SpeedRun(engine: engine, name: "ours", turn: turn, plan: plan, rest: rest) {
            print($0.jsonLine)
            fflush(stdout)  // So that a run that is stopped keeps what it has measured.
        }
        run.memory(parts[0], kind: .load, seconds: load / 1000)
        for part in parts {
            try run.run(part)
            run.memory(part, kind: .memory)
        }
    }
}

private final class QwenSpeedEngine: SpeedEngine {
    private let model: QwenModel
    /// Held as llama.cpp holds its word list.
    private let tokenizer: Tokenizer
    /// Where the scores are copied to, as llama.cpp copies its own to the CPU.
    private var host: [Float]

    init(_ model: QwenModel, _ tokenizer: Tokenizer, rows: Int) {
        (self.model, self.tokenizer) = (model, tokenizer)
        host = [Float](repeating: 0, count: rows * model.configuration.vocabulary)
    }

    func step(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep {
        var result: StepResult?
        let wall = try milliseconds { result = try model.step(tokens, scores: allScored ? .all : .last) }
        guard let result else { throw ProofFailure("a step without a result") }
        let vocabulary = model.configuration.vocabulary
        let copy = milliseconds {
            host.withUnsafeMutableBufferPointer { host in
                for row in result.topTokens.indices {
                    guard let start = host.baseAddress, let scores = result.scores(row: row).baseAddress else { return }
                    (start + row * vocabulary).update(from: scores, count: vocabulary)
                }
            }
        }
        return SpeedStep(wallMs: wall, gpuMs: result.time.gpuSeconds * 1000, extraMs: copy, picks: result.topTokens)
    }

    func keep(_ kept: Int, of rows: Int) throws { try model.keep(kept) }
    func reset() { model.reset() }
}
