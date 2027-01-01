@testable import Dendrite
import DendriteMetal
import DendriteTestSupport
import Foundation
import Testing

let sessionsRun = (try? GPU())?.hasAccelerators == true

/// The bytes of the tiny vocabulary are the tokens of the same numbers.
func letters(_ text: String) -> [Int32] { text.utf8.map { Int32($0) } }

/// Made-up text, whose tokens have nothing to do with each other.
func madeUp(_ count: Int, from start: Int = 0) -> [Int32] {
    (start..<start + count).map { Int32(($0 &* 7919 &+ 3) % 251) }
}

/// The three tiny kinds: a plain model, and one with running state with and without its guessing layer.
enum Kind: CaseIterable, CustomTestStringConvertible {
    case plain, qwen, guessing

    var testDescription: String {
        switch self {
        case .plain: "plain"
        case .qwen: "running state"
        case .guessing: "running state with a guessing layer"
        }
    }

    var rewindsFreely: Bool { self == .plain }
    /// Whether a reply of the steady model is guessed: the plain model copies it, the guessing layer drafts it.
    var guesses: Bool { self != .qwen }
}

/// A tiny model as a file, which goes with this value.
///
/// A `steady` one has layers that add nothing, so that the next token follows from the last alone: after "a" come
/// "b", "c", "d" and "a" again, each with its capital as the second best, and every guess is right. Every other token
/// counts as "d". Without it the weights are random, and every token depends on all before it.
final class ModelFileOnDisk {
    let kind: Kind, url: URL

    init(_ kind: Kind, steady: Bool = false, change: (inout [String: [Float]]) -> Void = { _ in }) throws {
        self.kind = kind
        switch kind {
        case .plain:
            var model = TinyLlama(.llama).withVocabulary()
            var values = [String: [Float]]()
            if steady {
                values = Self.steady(model.tensors.mapValues { $0.shape.reduce(1, *) }, width: model.width,
                                     vocabulary: model.vocabulary)
            }
            change(&values)
            for (name, new) in values { model.store(name, model.tensors[name]?.shape ?? [new.count], new) }
            url = try model.write()
        case .qwen, .guessing:
            var model = TinyModel(seed: kind == .qwen ? 5 : 6, guessing: kind == .guessing).withVocabulary()
            var values = [String: [Float]]()
            if steady {
                values = Self.steady(model.tensors.mapValues { $0.shape.reduce(1, *) }, width: model.rowWidth,
                                     vocabulary: model.tokenCount)
            }
            change(&values)
            for (name, new) in values { model.tensors[name]?.data = new.withUnsafeBytes { Data($0) } }
            url = try model.write()
        }
    }

    deinit { try? FileManager.default.removeItem(at: url) }

    /// `sizes`: how many values each of the model's tensors has.
    private static func steady(_ sizes: [String: Int], width: Int, vocabulary: Int) -> [String: [Float]] {
        var values = [String: [Float]]()
        let phases = 4
        var embedding = [Float](repeating: 0, count: width * vocabulary)
        var output = embedding
        for token in 0..<vocabulary { embedding[token * width + phases - 1] = 1 }
        for (first, score) in [(Int(UInt8(ascii: "a")), Float(1)), (Int(UInt8(ascii: "A")), 0.5)] {
            for phase in 0..<phases {
                embedding[(first + phase) * width + phases - 1] = 0
                embedding[(first + phase) * width + phase] = 1
                output[(first + (phase + 1) % phases) * width + phase] = score
            }
        }
        values["token_embd.weight"] = embedding
        values["output.weight"] = output
        values["output_norm.weight"] = [Float](repeating: 1, count: width)
        for (name, size) in sizes {
            if ["attn_output.weight", "ffn_down.weight", "ssm_out.weight"].contains(where: name.hasSuffix) {
                values[name] = [Float](repeating: 0, count: size)
            }
            if ["enorm.weight", "hnorm.weight", "shared_head_norm.weight"].contains(where: name.hasSuffix) {
                values[name] = [Float](repeating: 1, count: size)
            }
        }
        if sizes["blk.3.nextn.eh_proj.weight"] != nil {
            // The embedding's half of what goes in comes out, the state's half does not.
            var projection = [Float](repeating: 0, count: 2 * width * width)
            for index in 0..<width { projection[index * 2 * width + index] = 1 }
            values["blk.3.nextn.eh_proj.weight"] = projection
        }
        return values
    }

    func open(context: Int = 400, guesses: Bool = true, slots: Int = 2, gpu: GPU? = nil,
              stream: ((GPU) throws -> CommandStream)? = nil) throws -> MetalSession {
        try MetalSession(url, DendriteOptions(contextTokens: context, guesses: guesses, checkpointSlots: slots),
                         gpu: gpu, stream: stream) { _ in true }
    }
}

/// The best token, up to `limit` of them.
func greedy(_ limit: Int, penalty: Float = 0, window: Int = 64, ignoresEnd: Bool = false) -> WriteSettings {
    WriteSettings(temperature: 0, topK: 0, topP: 1, minP: 0, seed: 1, presencePenalty: penalty, penaltyWindow: window,
                  limit: limit, ignoresEnd: ignoresEnd)
}

extension MetalSession {
    /// A reply's tokens, and how it went.
    @discardableResult
    func reply(after new: [Int32], _ settings: WriteSettings, filter: (any DendriteTokenFilter)? = nil)
        throws(DendriteProblem) -> (tokens: [Int32], result: WriteResult) {
        var written: [Int32] = []
        let result = try write(after: new, settings, filter: filter, onStep: { _ in true }) {
            written.append($0)
            return true
        }
        return (written, result)
    }

    @discardableResult
    func readAll(_ new: [Int32]) throws(DendriteProblem) -> Bool {
        try read(new) { _ in true }
    }
}

/// A filter that allows what `allowed` says after what was accepted so far; nil is anything.
final class Rules: DendriteTokenFilter {
    var allowed: ([Int32]) -> Set<Int32>?
    var active: ([Int32]) -> Bool = { _ in true }
    /// Called at the end of each call, for a test that calls the session from inside one.
    var inside: () -> Void = {}
    /// Called first in each call with the method's name.
    var seen: (String) -> Void = { _ in }
    private(set) var accepted: [Int32] = []
    private(set) var refusals = 0, masks = 0, asked = 0

    init(_ allowed: @escaping ([Int32]) -> Set<Int32>?) { self.allowed = allowed }

    var isActive: Bool {
        seen("isActive")
        return active(accepted)
    }

    func allows(_ token: Int32) -> Bool {
        seen("allows")
        asked += 1
        defer { inside() }
        let may = allowed(accepted)?.contains(token) ?? true
        if !may { refusals += 1 }
        return may
    }

    func mask(_ scores: UnsafeMutableBufferPointer<Float>) {
        seen("mask")
        masks += 1
        defer { inside() }
        guard let set = allowed(accepted) else { return }
        for token in scores.indices where !set.contains(Int32(token)) { scores[token] = -.infinity }
    }

    func accept(_ token: Int32) {
        accepted.append(token)
        seen("accept")
        inside()
    }
}

/// Keeps the first row it is asked about.
final class FirstRow: DendriteTokenFilter {
    var scores: [Float] = []
    var isActive: Bool { scores.isEmpty }
    func allows(_ token: Int32) -> Bool { false }
    func mask(_ row: UnsafeMutableBufferPointer<Float>) { scores = Array(row) }
    func accept(_ token: Int32) {}
}

/// Whether two greedy replies to `prompt` are the same, or first part at two tokens whose scores are within 1e-3 of the
/// best score of that row, read all anew.
func samePicks(_ first: [Int32], _ second: [Int32], after prompt: [Int32], of model: ModelFileOnDisk,
               context: Int = 400) throws -> Bool {
    guard first != second else { return true }
    guard let at = zip(first, second).map({ $0 != $1 }).firstIndex(of: true) else { return false }
    let row = FirstRow()
    try model.open(context: context).reply(after: prompt + first[..<at], greedy(1), filter: row)
    guard let best = row.scores.max() else { return false }
    return [first[at], second[at]].allSatisfy { best - row.scores[Int($0)] <= 1e-3 * abs(best) }
}

/// The problem that `body` throws.
func thrown(_ body: () throws -> Void, sourceLocation: SourceLocation = #_sourceLocation) -> DendriteProblem? {
    do {
        try body()
        Issue.record("nothing is thrown", sourceLocation: sourceLocation)
        return nil
    } catch {
        let problem = error as? DendriteProblem
        #expect(problem != nil, "\(error)", sourceLocation: sourceLocation)
        #expect(problem.map { !$0.reason.isEmpty && !$0.reason.contains("/") } == true, sourceLocation: sourceLocation)
        return problem
    }
}
