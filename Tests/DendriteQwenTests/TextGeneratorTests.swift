import Foundation
import Testing
import DendriteGGUF
import DendriteMetal
@testable import DendriteQwen

/// Stands in for the model: after each step the next token of a script has the best score.
private final class ScriptedModel: SteppedModel {
    static let vocabulary = 32

    final class Step: ScoredStep {
        let topTokens: [Int32]
        private let table: UnsafeMutableBufferPointer<Float>
        private(set) var scoresRead = 0

        init(best: Int32?) {
            topTokens = best.map { [$0] } ?? []
            table = .allocate(capacity: ScriptedModel.vocabulary)
            table.initialize(repeating: 0)
            if let best { table[Int(best)] = 100 }
        }

        deinit { table.deallocate() }

        func scores(row: Int) -> UnsafeBufferPointer<Float> {
            scoresRead += 1
            return UnsafeBufferPointer(table)
        }
    }

    let maxRows: Int, contextTokens: Int
    private let script: [Int32]
    private var next = 0
    private(set) var steps: [(tokens: [Int32], scored: Bool)] = []
    private(set) var results: [Step] = []
    private(set) var resets = 0

    init(_ script: [Int32], maxRows: Int = 4, contextTokens: Int = 100) {
        self.script = script
        self.maxRows = maxRows
        self.contextTokens = contextTokens
    }

    let canGuess = false, maxGuesses = 0
    var position: Int { 0 }
    func keep(_ accepted: Int) throws { Issue.record("nothing was guessed") }
    func draft(after token: Int32, count: Int) throws -> [Int32] {
        Issue.record("this model cannot guess")
        return []
    }

    func reset() { resets += 1 }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        let scored = scores == .last
        steps.append((tokens, scored))
        let step = Step(best: scored ? script[next] : nil)
        if scored { next += 1 }
        results.append(step)
        return step
    }
}

/// Token 0 ends a reply; 4 and 5 are the two halves of "é"; 6 is the first byte of a longer character.
private let pieces: [[UInt8]] = [Array("<end>".utf8), Array("a".utf8), Array("b".utf8), Array("c".utf8),
                                 [0xC3], [0xA9], [0xE4], [0xF0, 0x9F],
                                 [0xB8], [0xAD], [0xF0], [0x9F], [0x98], [0x80],  // 8 to 13
                                 [0xE0], [0xED], [0xA0], [0xF4], [0x90]]          // 14 to 18

private func write(_ model: ScriptedModel, prompt: [Int32] = [1], temperature: Float = 0, limit: Int = 100,
                   stopAfter: Int = .max) throws -> (texts: [String], statistics: WriteStatistics) {
    var texts: [String] = []
    let settings = SamplerSettings(temperature: temperature)
    let statistics = try writeText(model, bytes: { pieces[Int($0)] }, endOfText: [0], prompt: prompt,
                                   settings: settings, limit: limit) {
        texts.append($0)
        return texts.count < stopAfter
    }
    return (texts, statistics)
}

struct TextGeneratorTests {
    @Test func aStopWhileThePromptIsReadEndsItThere() throws {
        let model = ScriptedModel([1, 2, 0])
        var asked = 0
        let statistics = try writeText(model, bytes: { pieces[Int($0)] }, endOfText: [0],
                                       prompt: Array(repeating: 3, count: 13), settings: SamplerSettings(temperature: 0),
                                       limit: 100, shouldStop: { asked += 1; return asked == 3 }) { _ in
            Issue.record("no text was written")
            return true
        }
        #expect(model.steps.map(\.tokens.count) == [4, 4])
        #expect(statistics.end == .stopped && statistics.writtenTokens == 0 && statistics.promptTokens == 13)
    }

    @Test func promptIsReadInStepsWithScoresOnlyAtItsEnd() throws {
        let model = ScriptedModel([1, 2, 0])
        let result = try write(model, prompt: Array(repeating: 3, count: 9))
        #expect(model.resets == 1)
        #expect(model.steps.map(\.tokens) == [[3, 3, 3, 3], [3, 3, 3, 3], [3], [1], [2]])
        #expect(model.steps.map(\.scored) == [false, false, true, true, true])
        #expect(result.texts == ["a", "b"])
        #expect(result.statistics.end == .endOfText)
        #expect(result.statistics.promptTokens == 9 && result.statistics.writtenTokens == 2)
        #expect(result.statistics.readSeconds >= 0 && result.statistics.writeSeconds >= 0)
    }

    @Test func temperatureZeroDoesNotReadTheScores() throws {
        let greedy = ScriptedModel([1, 2, 0]), sampled = ScriptedModel([1, 2, 0])
        _ = try write(greedy)
        #expect(greedy.results.map(\.scoresRead) == [0, 0, 0])
        #expect(try write(sampled, temperature: 1).texts == ["a", "b"])  // 100 above the rest
        #expect(sampled.results.map(\.scoresRead) == [1, 1, 1])
    }

    @Test func stopsAtTheLimit() throws {
        let model = ScriptedModel([1, 2, 3, 1])
        let result = try write(model, limit: 2)
        #expect(result.texts == ["a", "b"])
        #expect(result.statistics.end == .limit && result.statistics.writtenTokens == 2)
        #expect(model.steps.count == 2)  // The last token written is not read.
        let none = ScriptedModel([1])
        #expect(try write(none, limit: 0).statistics.end == .limit)
        #expect(none.steps.isEmpty)
    }

    @Test func returningFalseStopsAtOnce() throws {
        let model = ScriptedModel([1, 2, 3, 0])
        let result = try write(model, stopAfter: 2)
        #expect(result.texts == ["a", "b"])
        #expect(result.statistics.end == .stopped)
        #expect(model.steps.count == 2)
    }

    /// The context holds 5: a prompt of 3 and two tokens written and read, then one more picked from the last scores.
    @Test func stopsWhenTheContextIsFull() throws {
        let model = ScriptedModel([1, 2, 3, 1], contextTokens: 5)
        let result = try write(model, prompt: [1, 1, 1])
        #expect(result.texts == ["a", "b", "c"])
        #expect(result.statistics.end == .contextFull)
        #expect(model.steps.flatMap(\.tokens).count == 5)
    }

    @Test func aPromptThatDoesNotFitOrIsEmptyIsRefused() {
        let model = ScriptedModel([1], contextTokens: 5)
        #expect(throws: QwenError.contextFull(tokens: 6, capacity: 5)) {
            try write(model, prompt: Array(repeating: 1, count: 6))
        }
        #expect(throws: QwenError.self) { try write(model, prompt: []) }
        #expect(model.steps.isEmpty)
    }

    @Test func halfACharacterIsHeldBack() throws {
        #expect(try write(ScriptedModel([1, 4, 5, 2, 0])).texts == ["a", "é", "b"])
        // Bytes that cannot go on are given out, repaired, with what follows.
        #expect(try write(ScriptedModel([4, 1, 5, 0])).texts == ["\u{FFFD}a", "\u{FFFD}"])
    }

    @Test func whatIsLeftAtTheEndIsGivenOutRepaired() throws {
        for (script, limit) in [([1, 6, 0], 100), ([1, 7, 2], 2)] {
            let result = try write(ScriptedModel(script.map(Int32.init)), limit: limit)
            #expect(result.texts == ["a", "\u{FFFD}"])
        }
    }
}

extension TextGeneratorTests {
    /// 中 is E4 B8 AD, 😀 is F0 9F 98 80: one byte to a token.
    @Test func aCharacterOfThreeOrFourBytesIsGivenOutOnceWhole() throws {
        #expect(try write(ScriptedModel([1, 6, 8, 9, 2, 0])).texts == ["a", "中", "b"])
        #expect(try write(ScriptedModel([1, 10, 11, 12, 13, 2, 0])).texts == ["a", "😀", "b"])
    }

    /// E0, ED, F0 and F4 allow only part of the range for the second byte. A wrong one is not waited on.
    @Test func aWrongSecondByteIsNotHeld() throws {
        for (lead, second) in [(14, 13), (15, 16), (10, 13), (17, 18)] as [(Int32, Int32)] {
            let bytes = pieces[Int(lead)] + pieces[Int(second)]
            let texts = try write(ScriptedModel([lead, second, 1, 0])).texts
            #expect(texts == [String(decoding: bytes, as: UTF8.self), "a"], "\(bytes)")
        }
    }

    @Test func aPromptOfWholeStepsIsScoredOnlyInTheLast() throws {
        let one = ScriptedModel([0]), two = ScriptedModel([0])
        _ = try write(one, prompt: [1, 2, 3, 1])
        _ = try write(two, prompt: [1, 2, 3, 1, 2, 3, 1, 2])
        #expect(one.steps.map(\.tokens) == [[1, 2, 3, 1]])
        #expect(one.steps.map(\.scored) == [true])
        #expect(two.steps.map(\.tokens) == [[1, 2, 3, 1], [2, 3, 1, 2]])
        #expect(two.steps.map(\.scored) == [false, true])
    }

    @Test func returningFalseAtTheFirstPieceStops() throws {
        let model = ScriptedModel([1, 2, 0])
        let result = try write(model, stopAfter: 1)
        #expect(result.texts == ["a"])
        #expect(result.statistics.end == .stopped && result.statistics.writtenTokens == 1)
        #expect(model.steps.count == 1)
    }

    @Test func anEndTokenAsTheFirstTokenWritesNothing() throws {
        let model = ScriptedModel([0])
        let result = try write(model)
        #expect(result.texts.isEmpty)
        #expect(result.statistics.end == .endOfText && result.statistics.writtenTokens == 0)
        #expect(model.steps.count == 1)
    }
}

/// The real model code on the narrow made-up file, with made-up text for its tokens.
@Suite(.serialized) struct TinyModelWritingTests {
    /// A tokenizer of another model would give ids the model has other words for, or none.
    @Test func aTokenizerOfAnotherSizeIsRefused() throws {
        let gpu = try GPU()
        let model = try QwenModel(gpu: gpu, file: TinyModel(seed: 11).open(), contextTokens: 16)
        let tokenizer = try Tokenizer(file: openVocabulary(pre: "qwen35", tokens: ["a", "<|im_end|>"], types: [1, 3],
                                                           merges: []))
        #expect(throws: QwenError.self) { _ = try TextGenerator(model: model, tokenizer: tokenizer) }
    }

    @Test func writesWhatTheStepsPickAndASeedRepeatsIt() throws {
        let model = try QwenModel(gpu: GPU(), file: TinyModel(seed: 11).open(), contextTokens: 64, maxRows: 8,
                                  maxGuesses: 0)
        let prompt: [Int32] = (0..<19).map { Int32($0 * 431 + 7) }
        func write(_ settings: SamplerSettings) throws -> String {
            var text = ""
            _ = try writeText(model, bytes: { Array("\($0) ".utf8) }, endOfText: [], prompt: prompt,
                              settings: settings, limit: 12) {
                text += $0
                return true
            }
            return text
        }
        let greedy = try write(SamplerSettings(temperature: 0))

        model.reset()
        var expected = "", tokens = Array(prompt[16...])
        _ = try model.step(Array(prompt[0..<8]), scores: .none)
        _ = try model.step(Array(prompt[8..<16]), scores: .none)
        for _ in 0..<12 {
            let token = try model.step(tokens, scores: .last).topTokens[0]
            expected += "\(token) "
            tokens = [token]
        }
        #expect(greedy == expected)

        let warm = SamplerSettings(temperature: 1.5, topK: 0, topP: 0.95, minP: 0, seed: 3)
        let sampled = try write(warm)
        #expect(try write(warm) == sampled)
        #expect(sampled != greedy)
    }
}
