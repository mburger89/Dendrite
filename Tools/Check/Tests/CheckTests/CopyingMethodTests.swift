import DendriteQwen
import DendriteSpeed
import Testing
@testable import dendrite_check

// What llama.cpp's methods have to do as they do in llama.cpp, on made-up tokens. Each draft is asked with the whole
// text: the prompt and every token written, the last one being the one just picked.

private let phrase: [Int32] = Array(1...20)

/// A source that has begun with `prompt`.
private func begun(_ method: CopyingMethod, _ prompt: [Int32]) -> any CopySource {
    let source = method.source()
    source.begin(prompt)
    return source
}

@Suite struct CopyingMethodSettingTests {
    @Test func theDefaultsAreLlamasOwn() throws {
        #expect(try CopyingMethod("simple") == .simple(match: 12, most: 48))
        #expect(try CopyingMethod("map-k") == .mapKey(match: 12, most: 48, hits: 1))
        #expect(try CopyingMethod("map-k4v") == .mapKey4(match: 12, most: 48, hits: 1))
        #expect(try CopyingMethod("mod") == .mod(match: 24, most: 64, least: 48))
    }

    @Test func theLengthsCanBeGivenAndAreNamedBack() throws {
        #expect(try CopyingMethod("simple:8:16") == .simple(match: 8, most: 16))
        #expect(try CopyingMethod("mod:24:24:8") == .mod(match: 24, most: 24, least: 8))
        #expect(try CopyingMethod("map-k:12:24").name == "map-k:12:24:1")
        for name in ["simple:12:48", "map-k:12:48:1", "map-k4v:8:16:2", "mod:24:64:48"] {
            #expect(try CopyingMethod(name).name == name)
        }
        for wrong in ["", "lookup", "simple:12", "simple:0:4", "mod:24:64", "simple:a:4", "mod:24:8:16", "map-k:12:48:1:9"] {
            #expect(throws: CheckError.self) { _ = try CopyingMethod(wrong) }
        }
    }
}

@Suite struct SimpleCopyingTests {
    @Test func theTokensAfterTheLastEarlierPlaceAreDraftedUpToTheLength() {
        // 3, 4 stood once before; 5, 6, 7, 8 followed.
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 3]
        let source = begun(.simple(match: 2, most: 4), prompt)
        #expect(source.guesses(after: prompt + [4], limit: 63) == [5, 6, 7, 8])
        #expect(begun(.simple(match: 2, most: 4), prompt).guesses(after: prompt + [4], limit: 3) == [5, 6, 7])
    }

    @Test func aTextNoLongerThanBothLengthsAndAWordGivesNone() {
        // llama.cpp asks for more than size_n + size_m + 1 tokens of history: here 7.
        let short: [Int32] = [1, 2, 3, 4, 5, 1]
        #expect(begun(.simple(match: 2, most: 4), short).guesses(after: short + [2], limit: 63).isEmpty)
        let long: [Int32] = [9, 9, 1, 2, 3, 4, 5, 1]
        #expect(begun(.simple(match: 2, most: 4), long).guesses(after: long + [2], limit: 63) == [3, 4, 5, 1])
    }

    @Test func aCopyShorterThanTheMatchIsNotDrafted() {
        // The earlier place ends one token before the history does: llama.cpp drafts nothing of one token for a match of 2.
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 8]
        #expect(begun(.simple(match: 2, most: 4), prompt).guesses(after: prompt + [8], limit: 63).isEmpty)
    }
}

@Suite struct MapCopyingTests {
    // llama.cpp's searches never match at the very first token, so one stands before the phrase.
    private let prompt = [99] + phrase + [100, 101, 1, 2]

    @Test func aWrongDraftDropsTheKeyForGood() {
        let source = begun(.mapKey(match: 3, most: 4, hits: 1), prompt)
        #expect(source.guesses(after: prompt + [3], limit: 63) == [4, 5, 6, 7])
        source.record(guessed: 4, kept: 0)
        // The same key again: the accepted length of nothing stays.
        let later = prompt + [3, 50, 51, 1, 2, 3]
        #expect(source.guesses(after: later, limit: 63).isEmpty)
    }

    @Test func theNextDraftOfAKeyIsAsLongAsWhatWasAccepted() {
        let source = begun(.mapKey(match: 3, most: 4, hits: 1), prompt)
        _ = source.guesses(after: prompt + [3], limit: 63)
        source.record(guessed: 4, kept: 2)
        #expect(source.guesses(after: prompt + [3, 50, 51, 1, 2, 3], limit: 63) == [4, 5])
    }

    @Test func aDraftCutToTheRoomThereIsShortensTheNextOne() {
        // As in llama.cpp: the accepted length is of the cut draft.
        let source = begun(.mapKey(match: 3, most: 4, hits: 1), prompt)
        #expect(source.guesses(after: prompt + [3], limit: 2) == [4, 5])
        source.record(guessed: 2, kept: 2)
        #expect(source.guesses(after: prompt + [3, 50, 51, 1, 2, 3], limit: 63) == [4, 5])
    }

    @Test func aNewReplyKnowsNothingOfTheLast() {
        let source = begun(.mapKey(match: 3, most: 4, hits: 1), prompt)
        _ = source.guesses(after: prompt + [3], limit: 63)
        source.record(guessed: 4, kept: 0)
        source.begin(prompt)
        #expect(source.guesses(after: prompt + [3], limit: 63) == [4, 5, 6, 7])
    }

    @Test func theMinimumOfHitsHoldsForFourValuesOnly() {
        let one = begun(.mapKey(match: 3, most: 4, hits: 2), prompt)
        #expect(one.guesses(after: prompt + [3], limit: 63) == [4, 5, 6, 7])
        let four = begun(.mapKey4(match: 3, most: 4, hits: 2), prompt)
        #expect(four.guesses(after: prompt + [3], limit: 63).isEmpty)
        #expect(four.guesses(after: prompt + [3, 50, 51, 1, 2, 3], limit: 63) == [4, 5, 6, 7])
    }

    @Test func fourValuesDraftNothingWhenNoneStandsOut() {
        // After 1, 2, 3 came 4, 4 once and 9, 9 once: neither is twice the other.
        let prompt: [Int32] = [0, 1, 2, 3, 4, 4, 30, 31, 1, 2, 3, 9, 9, 40, 41, 42, 43, 1, 2]
        let source = begun(.mapKey4(match: 3, most: 2, hits: 1), prompt)
        #expect(source.guesses(after: prompt + [3], limit: 63).isEmpty)
        // llama.cpp counts the place it counted last once more at the next draft of the key, so 9, 9 now stands out.
        #expect(source.guesses(after: prompt + [3, 60, 61, 62, 63, 1, 2, 3], limit: 63) == [9, 9])
    }
}

@Suite struct ModCopyingTests {
    private let prompt = phrase + [100, 101, 1, 2]
    /// The draft for `prompt` and 3 with a match of 3.
    private let rest: [Int32] = [4, 5, 6, 7, 8, 9, 10, 11]

    @Test func theStoredNextTokensAreFollowedUpToTheMost() {
        let source = begun(.mod(match: 3, most: 8, least: 2), prompt)
        #expect(source.guesses(after: prompt + [3], limit: 63) == rest)
        #expect(begun(.mod(match: 3, most: 8, least: 2), prompt).guesses(after: prompt + [3], limit: 3) == [4, 5, 6])
    }

    @Test func aDraftShorterThanTheLeastIsDropped() {
        // After 4, 5, 6 the store knows 7, 8 and 9, and nothing after 7, 8, 9.
        let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        let text = prompt + [4, 5, 6]
        #expect(begun(.mod(match: 3, most: 8, least: 3), prompt).guesses(after: text, limit: 63) == [7, 8, 9])
        #expect(begun(.mod(match: 3, most: 8, least: 4), prompt).guesses(after: text, limit: 63).isEmpty)
    }

    @Test func aRunGoesOnIntoItsOwnDraft() {
        let prompt = [Int32](repeating: 5, count: 8)
        let source = begun(.mod(match: 3, most: 16, least: 1), prompt)
        #expect(source.guesses(after: prompt + [5], limit: 63) == [Int32](repeating: 5, count: 16))
    }

    @Test func fiveDraftsUnderAQuarterClearTheStore() {
        let source = begun(.mod(match: 3, most: 8, least: 2), prompt)
        for _ in 0..<4 {
            #expect(source.guesses(after: prompt + [3], limit: 63) == rest)
            source.record(guessed: 8, kept: 1)
        }
        #expect(source.guesses(after: prompt + [3], limit: 63) == rest)
        source.record(guessed: 8, kept: 1)
        // The store is empty, and the text is too short for llama.cpp to have added it again: it waits for 32 tokens.
        #expect(source.guesses(after: prompt + [3], limit: 63).isEmpty)
        // Then it takes in the whole text, where 1, 2, 3 was last followed by what comes after the phrase's copy.
        let longer = prompt + [3] + (200..<240).map { Int32($0) } + [1, 2, 3]
        #expect(source.guesses(after: longer, limit: 63) == (200..<208).map { Int32($0) })
    }

    @Test func aQuarterRightBreaksTheStreak() {
        let source = begun(.mod(match: 3, most: 8, least: 2), prompt)
        for kept in [1, 1, 1, 1, 2, 1, 1, 1, 1] {
            #expect(source.guesses(after: prompt + [3], limit: 63) == rest)
            source.record(guessed: 8, kept: kept)
        }
        #expect(source.guesses(after: prompt + [3], limit: 63) == rest)
    }

    @Test func theShareIsOfTheWholeDraftNotOfTheCutOne() {
        // As in llama.cpp: a draft of 8 cut to 1, accepted whole, is an eighth.
        let source = begun(.mod(match: 3, most: 8, least: 2), prompt)
        for _ in 0..<5 {
            #expect(source.guesses(after: prompt + [3], limit: 1) == [4])
            source.record(guessed: 1, kept: 1)
        }
        #expect(source.guesses(after: prompt + [3], limit: 63).isEmpty)
    }

    @Test func aNewReplyStartsWithAnEmptyStore() {
        let source = begun(.mod(match: 3, most: 8, least: 2), prompt)
        source.begin((300..<330).map { Int32($0) })
        #expect(source.guesses(after: (300..<330).map { Int32($0) } + [1, 2, 3], limit: 63).isEmpty)
    }
}

/// An engine that writes a fixed text whatever it reads, and lets the writing loop check drafts against it.
private final class ScriptEngine: SteppedModel {
    struct Step: ScoredStep {
        let topTokens: [Int32]
        func scores(row: Int) -> UnsafeBufferPointer<Float> { UnsafeBufferPointer(start: nil, count: 0) }
    }

    let maxRows = 512, contextTokens = 4096, maxGuesses = 63
    let canGuess = false
    private(set) var position = 0
    private var last = 0
    private let prompt: Int, script: [Int32]

    init(prompt: Int, script: [Int32]) { (self.prompt, self.script) = (prompt, script) }

    func reset() { position = 0 }
    func draft(after token: Int32, count: Int) throws -> [Int32] { [] }
    func keep(_ accepted: Int) throws { position = last + accepted }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        let start = position
        last = start
        position += tokens.count
        // The token after position p of the sequence is the script's p - prompt + 1.
        let picks = switch scores {
        case .none: [Int32]()
        case .last: [script[position - prompt]]
        case .all: (start..<position).map { script[$0 - prompt + 1] }
        }
        return Step(topTokens: picks)
    }
}

@Suite struct CopyingThroughTheWritingLoopTests {
    @Test(arguments: ["simple:4:8", "map-k:4:8:1", "map-k4v:4:8:1", "mod:4:8:2"])
    func theReplyIsThePlainOneAndCopiesAreChecked(_ name: String) throws {
        let prompt = phrase + phrase
        let script = phrase + phrase + [Int32(99)] + phrase + [500]
        let writer = FollowingWriter(guessing: false, copies: try CopyingMethod(name).source())
        let engine = ScriptEngine(prompt: prompt.count, script: script)
        let reply = try writer.write(engine, prompt: prompt, settings: SamplerSettings(temperature: 0), limit: 60,
                                     given: nil, bytes: { _ in [] }, endOfText: [500])
        #expect(reply.tokens == Array(script.prefix(60)))
        #expect(reply.statistics.guessesKept > 0)
    }
}
