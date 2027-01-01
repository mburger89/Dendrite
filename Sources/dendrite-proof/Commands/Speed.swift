import Dendrite
import DendriteGGUF
import DendriteMetal
import DendriteSpeed
import Foundation

/// Our side of the speed comparison with llama.cpp. What is measured, and how, is `DendriteSpeed`'s, which
/// `dendrite-check speed` uses as well.
enum Speed: ProofCommand {
    static let name = "speed"
    static let usage = """
        speed [--model PATH (default: $DENDRITE_MODEL)]
              [--part write,write-2000,write-6000,check,read-512,read-2000,read-8000,pause|steady|session-6000]
              [--turn N] [--rest SECONDS (default 5)] [--quick]
          Writing, checking guesses and reading with the whole model, one JSON line for each set. Loads the whole model.
          `steady` is a diagnosis: 512 tokens read 20 times at once and 10 times rested, a line for each.
          `write-2000` and `write-6000` are `write` after a longer prompt. `session-6000` writes as `write-6000` through a
          session, and has the process to itself: it opens the model its own way.
        """
    static let valueOptions: Set<String> = ["--model", "--part", "--turn", "--rest"]
    static let flags: Set<String> = ["--quick"]

    static func run(_ arguments: [String]) throws {
        guard let model = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let parts = try parts(option("part", in: arguments))
        guard let turn = Int(try option("turn", in: arguments) ?? "1") else { throw ProofFailure("--turn takes a number") }
        guard let rest = Double(try option("rest", in: arguments) ?? "5"), rest >= 0 else {
            throw ProofFailure("--rest takes seconds")
        }
        let plan = SpeedPlan(quick: arguments.contains("--quick"))
        if parts == [.session6000] {
            try session(model, turn: turn, plan: plan)
            return
        }
        let first = plan.tokens()[0]

        // All that llama.cpp's load does too, the word list included.
        var engine: OurSpeedEngine?
        let load = try milliseconds {
            let gpu = try GPU()
            let file = try GGUFFile(url: URL(filePath: model))
            let tokenizer = try Tokenizer(file: file)
            let loaded = try openModel(gpu: gpu, file: file, contextTokens: plan.contextTokens,
                                       maxRows: plan.stepTokens, maxGuesses: plan.maxGuesses)
            _ = try loaded.step([first], scores: .last)
            engine = OurSpeedEngine(loaded, tokenizer, rows: plan.maxGuesses + 1)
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

    /// `--part`, or nil for what runs without it.
    static func parts(_ text: String?) throws -> [SpeedPart] {
        guard let text else { return [.write, .check, .read512, .read2000, .read8000, .pause] }
        let parts = try text.split(separator: ",", omittingEmptySubsequences: false).map {
            guard let part = SpeedPart(rawValue: String($0)) else {
                throw ProofFailure("--part takes \(SpeedPart.allCases.map(\.rawValue).joined(separator: ", "))")
            }
            return part
        }
        guard parts == [.session6000] || !parts.contains(.session6000) else {
            throw ProofFailure("session-6000 has a process of its own: two models are never open in one")
        }
        return parts
    }

    /// The session as an app opens it, with guesses off.
    private static func session(_ model: String, turn: Int, plan: SpeedPlan) throws {
        let session = try MetalEngine().open(URL(filePath: model),
                                             DendriteOptions(contextTokens: plan.contextTokens, guesses: false)) { _ in true }
        defer { session.close() }
        let run = SpeedRun(engine: NoEngine(), name: "ours", turn: turn, plan: plan) {
            print($0.jsonLine)
            fflush(stdout)
        }
        try run.run(SessionWriter(session))
    }
}

/// The session part has a session in place of an engine.
private struct NoEngine: SpeedEngine {
    func step(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep { throw SpeedError.sessionPart }
    func keep(_ kept: Int, of rows: Int) throws { throw SpeedError.sessionPart }
    func reset() throws { throw SpeedError.sessionPart }
}

/// Writes through a session as an app does: greedy, without a filter, its closures doing nothing but note the time of
/// each token. An end token is banned, not merely passed over, so that the whole limit is written; where the model's
/// best token is another, which made-up text nearly always leaves it, the ban costs one look into a set.
struct SessionWriter: SpeedSession {
    private let session: any DendriteSession

    init(_ session: any DendriteSession) {
        self.session = session
    }

    func write(after prompt: [Int32], limit: Int) throws -> SessionWrite {
        guard let last = prompt.last else { throw ProofFailure("an empty prompt") }
        session.rewind(to: 0)
        _ = try session.read(Array(prompt.dropLast())) { _ in true }
        let settings = WriteSettings(temperature: 0, topK: 0, topP: 1, minP: 0, seed: 0, limit: limit, ignoresEnd: true)
        var written: [Int32] = [], times: [UInt64] = []
        written.reserveCapacity(limit)
        times.reserveCapacity(limit)
        var result: WriteResult?
        let call = try milliseconds {
            result = try session.write(after: [last], settings, filter: nil, onStep: { _ in true }) {
                times.append(DispatchTime.now().uptimeNanoseconds)
                written.append($0)
                return true
            }
        }
        guard let result, result.end == .limit, written.count == limit else {
            throw ProofFailure("the session wrote \(written.count) of \(limit) tokens")
        }
        return SessionWrite(written: written, stepMs: zip(times.dropFirst(), times).map { Double($0 - $1) / 1e6 },
                            writeSeconds: result.writeSeconds, callMs: call)
    }
}

private final class OurSpeedEngine: SpeedEngine {
    private let model: any LanguageModel
    /// Held as llama.cpp holds its word list.
    private let tokenizer: Tokenizer
    /// Where the scores are copied to, as llama.cpp copies its own to the CPU.
    private var host: [Float]

    init(_ model: any LanguageModel, _ tokenizer: Tokenizer, rows: Int) {
        (self.model, self.tokenizer) = (model, tokenizer)
        host = [Float](repeating: 0, count: rows * model.vocabulary)
    }

    func step(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep {
        var result: StepResult?
        let wall = try milliseconds { result = try model.step(tokens, scores: allScored ? .all : .last) }
        guard let result else { throw ProofFailure("a step without a result") }
        let vocabulary = model.vocabulary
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
