@testable import Dendrite
import DendriteTestSupport
import Foundation
import Metal
import Testing

/// The interface's list of points, each a test named after it (9, saved states, comes with the state calls), and the
/// design review's points on stopping and on a full context.
@Suite(.enabled(if: sessionsRun))
struct SessionTests {
    @Test(arguments: Kind.allCases)
    func theSteadyModelGoesRoundItsLetters(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open()
        let (written, result) = try session.reply(after: letters("xa"), greedy(40))
        #expect(written == letters(String(repeating: "bcda", count: 10)))
        #expect(result.end == .limit && result.writtenTokens == 40 && result.readTokens == 2)
        // What the tests of guessing rest on: some of these are guessed or copied, and right. How many are guessed
        // follows the time that rounds are measured to take.
        #expect(kind.guesses ? result.kept > 0 && result.guessed >= result.kept : result.guessed == 0)
        #expect(session.tokens == letters("xa") + written && session.readCount == session.tokens.count - 1)
        #expect(result.readSeconds > 0 && result.writeSeconds > 0)
    }

    /// The control of the helper that compares texts: tokens that are no tie are told apart.
    @Test(arguments: Kind.allCases)
    func aDifferenceThatIsNoTieIsFound(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        #expect(try samePicks(letters("bc"), letters("bc"), after: letters("xa"), of: model))
        #expect(try !samePicks(letters("bc"), letters("bC"), after: letters("xa"), of: model))
        #expect(try !samePicks(letters("bc"), letters("b"), after: letters("xa"), of: model))
    }

    @Test(arguments: Kind.allCases)
    func point1_aChatGoneOnWithIsTheChatReadAtOnce(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let first = madeUp(30), second = madeUp(12, from: 100)
        let session = try model.open()
        let before = try session.reply(after: first, greedy(10)).tokens
        #expect(before.count == 10)
        let after = try session.reply(after: second, greedy(12))
        #expect(after.result.readTokens == second.count + 1)  // the unread token too
        #expect(session.tokens == first + before + second + after.tokens)

        let fresh = try model.open().reply(after: first + before + second, greedy(12)).tokens
        #expect(try samePicks(after.tokens, fresh, after: first + before + second, of: model))

        // A text read in parts.
        let parts = try model.open()
        try parts.readAll(Array(first[..<7]))
        try parts.readAll(Array(first[7...]))
        #expect(parts.tokens == first && parts.readCount == first.count)
        let gone = try parts.reply(after: before + second, greedy(12)).tokens
        #expect(try samePicks(gone, fresh, after: first + before + second, of: model))
    }

    @Test(arguments: Kind.allCases)
    func point2_goingBackGivesWhatAFreshReadGives(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let text = madeUp(60)
        let session = try model.open()
        #expect(session.rewindsFreely == kind.rewindsFreely)
        try session.readAll(Array(text[..<10]))
        try session.setCheckpoint(0)
        try session.readAll(Array(text[10..<30]))
        try session.setCheckpoint(1)
        try session.readAll(Array(text[30...]))

        /// Goes back, and writes after what is left as a fresh read of it does.
        func goBack(to count: Int, leaves left: Int, sourceLocation: SourceLocation = #_sourceLocation) throws {
            #expect(session.rewind(to: count) == left, sourceLocation: sourceLocation)
            #expect(session.tokens == Array(text.prefix(left)), sourceLocation: sourceLocation)
            #expect(session.readCount == left, sourceLocation: sourceLocation)
            let next = madeUp(3, from: 200 + count)
            let (written, _) = try session.reply(after: next, greedy(6))
            let prompt = Array(text.prefix(left)) + next
            let fresh = try model.open().reply(after: prompt, greedy(6)).tokens
            #expect(try samePicks(written, fresh, after: prompt, of: model), "\(written) \(fresh)",
                    sourceLocation: sourceLocation)
            // As it was before going back.
            session.rewind(to: left)
            try session.readAll(Array(text.suffix(from: session.tokens.count)))
        }
        // Past the end and at the end nothing is forgotten.
        #expect(session.rewind(to: 1000) == 60 && session.rewind(to: 60) == 60 && session.tokens == text)
        // At the second checkpoint, which stays, and between the two.
        try goBack(to: 30, leaves: 30)
        try goBack(to: 45, leaves: kind.rewindsFreely ? 45 : 30)
        try goBack(to: 20, leaves: kind.rewindsFreely ? 20 : 10)
        // The second checkpoint went with the tokens before it.
        try goBack(to: 45, leaves: kind.rewindsFreely ? 45 : 10)
        try goBack(to: 5, leaves: kind.rewindsFreely ? 5 : 0)
        // And the first went with these.
        try goBack(to: 15, leaves: kind.rewindsFreely ? 15 : 0)
        try goBack(to: -3, leaves: 0)
    }

    @Test(arguments: Kind.allCases)
    func point2_goingBackToTheReadCountForgetsTheUnreadTokenAlone(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        let (written, _) = try session.reply(after: madeUp(20), greedy(5))
        #expect(session.tokens.count == 25 && session.readCount == 24)
        #expect(session.rewind(to: session.readCount) == 24)
        #expect(session.tokens == madeUp(20) + written.dropLast() && session.readCount == 24)
        let again = try session.reply(after: [try #require(written.last)], greedy(4)).tokens
        let longer = try model.open().reply(after: madeUp(20) + written, greedy(4)).tokens
        #expect(try samePicks(again, longer, after: madeUp(20) + written, of: model))
    }

    @Test(arguments: Kind.allCases)
    func point3_unreadTokenIsReadWithWhatComesNext(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let prompt = madeUp(20)
        let whole = try model.open().reply(after: prompt, greedy(12)).tokens
        let session = try model.open()
        let start = try session.reply(after: prompt, greedy(5)).tokens
        var asked: [Int] = []
        var rest: [Int32] = []
        let result = try session.write(after: [], greedy(7), filter: nil, onStep: { asked.append($0); return true },
                                       onToken: { rest.append($0); return true })
        #expect(result.readTokens == 1 && asked == [0] && result.writtenTokens == 7)
        #expect(try samePicks(start + rest, whole, after: prompt, of: model))

        // With nothing unread there are no scores to pick from: after `read`, after a limit of 0, and at the start.
        let empty = try model.open()
        #expect(thrown { try empty.reply(after: [], greedy(1)) }?.kind == .misuse)
        try empty.readAll(prompt)
        #expect(thrown { try empty.reply(after: [], greedy(1)) }?.kind == .misuse)
        let none = try empty.reply(after: madeUp(3), greedy(0))
        #expect(none.tokens.isEmpty && none.result.end == .limit && none.result.readTokens == 3)
        #expect(empty.readCount == 23 && empty.tokens == prompt + madeUp(3))
        #expect(thrown { try empty.reply(after: [], greedy(1)) }?.kind == .misuse)
        // A read with nothing to read reads nothing.
        #expect(try empty.read([]) { _ in false })
    }

    @Test(arguments: Kind.allCases)
    func point3_unreadTokenIsLeftOutOfACheckpoint(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        let (written, _) = try session.reply(after: madeUp(20), greedy(5))
        try session.setCheckpoint(0)
        #expect(session.readCount == 24 && session.tokens.count == 25)
        try session.readAll(madeUp(10, from: 50))
        #expect(session.rewind(to: 25) == (kind.rewindsFreely ? 25 : 24))
        session.rewind(to: 24)
        #expect(session.tokens == madeUp(20) + written.dropLast())
        let gone = try session.reply(after: [try #require(written.last)], greedy(5)).tokens
        let fresh = try model.open().reply(after: madeUp(20) + written, greedy(5)).tokens
        #expect(try samePicks(gone, fresh, after: madeUp(20) + written, of: model))
    }

    @Test(arguments: Kind.allCases)
    func point6_aPenaltyGivesTheSameTokensWithAndWithoutGuesses(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let settings = greedy(40, penalty: 10, window: 6)
        let with = try model.open().reply(after: letters("xa"), settings)
        let without = try model.open(guesses: false).reply(after: letters("xa"), settings)
        #expect(with.tokens == without.tokens && with.tokens.count == 40)
        // It changed the reply.
        #expect(with.tokens != letters(String(repeating: "bcda", count: 10)))
        #expect(without.result.guessed == 0)
        #expect(kind.guesses ? with.result.kept > 0 : with.result.guessed == 0)
    }

    @Test(arguments: Kind.allCases)
    func point6_aTokenOfThePromptsTailCounts(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let prompt = letters("bxa")
        let all = try model.open().reply(after: prompt, greedy(1, penalty: 10, window: 3)).tokens
        #expect(all == letters("B"))
        let tail = try model.open().reply(after: prompt, greedy(1, penalty: 10, window: 2)).tokens
        #expect(tail == letters("b"))
    }

    @Test(arguments: Kind.allCases)
    func point6_aBadPenaltyOrSettingIsMisuseAndReadsNothing(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(5))
        var nan = greedy(3), hot = greedy(3)
        nan.minP = .nan
        hot.temperature = -1
        for settings in [greedy(3, penalty: -1), greedy(3, penalty: .nan), greedy(3, penalty: .infinity),
                         nan, hot] {
            #expect(thrown { try session.reply(after: madeUp(4, from: 9), settings) }?.kind == .misuse)
            #expect(session.tokens == madeUp(5) && session.readCount == 5)
        }
        #expect(try session.reply(after: madeUp(4, from: 9), greedy(3)).tokens.count == 3)
    }

    /// Also the design review's point on stopping at the very first `onStep` and in the middle of a long text.
    @Test(arguments: Kind.allCases, [true, false])
    func point7_stoppingInOnStepKeepsWhatWasRead(kind: Kind, writing: Bool) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open(context: 1500)
        let text = madeUp(1200)
        /// How many tokens were read before the call.
        var before = 0
        /// Reads `new`, and stops at the call of `onStep` with this number.
        func stop(at call: Int, _ new: [Int32]) throws -> [Int] {
            var told: [Int] = []
            let onStep: (Int) -> Bool = {
                told.append($0)
                return told.count - 1 != call
            }
            if writing {
                let result = try session.write(after: new, greedy(5), filter: nil, onStep: onStep) { _ in
                    Issue.record("a token is written")
                    return true
                }
                #expect(result.end == .stopped && result.writtenTokens == 0)
                #expect(result.readTokens == session.readCount - before)
            } else {
                #expect(try !session.read(new, onStep: onStep))
            }
            return told
        }
        #expect(try stop(at: 0, text) == [0])
        #expect(session.tokens.isEmpty && session.readCount == 0)
        #expect(try stop(at: 1, text) == [0, 512])
        #expect(session.tokens == Array(text[..<512]) && session.readCount == 512)
        before = 512
        #expect(try stop(at: 1, Array(text[512...])) == [0, 512])
        #expect(session.tokens == Array(text[..<1024]) && session.readCount == 1024)
        // The chat goes on.
        let gone = try session.reply(after: Array(text[1024...]), greedy(5)).tokens
        let fresh = try model.open(context: 1500).reply(after: text, greedy(5)).tokens
        #expect(try samePicks(gone, fresh, after: text, of: model, context: 1500))
    }

    /// The unread token is read in the first step, and `onStep` does not count it.
    @Test(arguments: Kind.allCases)
    func point7_onStepCountsOnlyTheNewTokens(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open(context: 800)
        let start = try session.reply(after: madeUp(10), greedy(3)).tokens
        var told: [Int] = []
        #expect(try !session.read(madeUp(600, from: 20)) {
            told.append($0)
            return false
        })
        // Stopped before anything: the unread token is still there, unread.
        #expect(told == [0] && session.tokens == madeUp(10) + start && session.readCount == 12)
        told = []
        #expect(try !session.read(madeUp(600, from: 20)) {
            told.append($0)
            return told.count < 2
        })
        #expect(told == [0, 511] && session.tokens == madeUp(10) + start + madeUp(511, from: 20))
        #expect(session.readCount == session.tokens.count)
    }

    @Test(arguments: Kind.allCases)
    func point7_stoppingInOnTokenKeepsWhatWasGivenOut(kind: Kind) throws {
        for steady in [false, true] {
            let model = try ModelFileOnDisk(kind, steady: steady)
            let prompt = steady ? letters("xa") : madeUp(20)
            let whole = try model.open().reply(after: prompt, greedy(30)).tokens
            // Among the stops, with guesses, are some at a right guess and some at the pick after them.
            for stop in [1, 2, 3, 4, 7, 9, 16, 23] {
                let session = try model.open()
                var given: [Int32] = []
                let result = try session.write(after: prompt, greedy(30), filter: nil, onStep: { _ in true }) { token in
                    given.append(token)
                    #expect(session.tokens == prompt + given)
                    #expect(session.readCount >= session.tokens.count - 1 && session.readCount <= session.tokens.count)
                    return given.count < stop
                }
                #expect(result.end == .stopped && result.writtenTokens == stop && given.count == stop)
                #expect(session.tokens == prompt + given && session.readCount == session.tokens.count - 1)
                given += try session.reply(after: [], greedy(30 - stop)).tokens
                #expect(try samePicks(given, whole, after: prompt, of: model), "stopped after \(stop)")
            }
        }
    }

    /// The first token after the prompt's is a guess where there are guesses, and one that is given out was kept.
    @Test(arguments: Kind.allCases)
    func point7_aStopAtARightGuessCountsItAsKept(kind: Kind) throws {
        let session = try ModelFileOnDisk(kind, steady: true).open()
        var given = 0
        let result = try session.write(after: letters("abcdabcda"), greedy(30), filter: nil, onStep: { _ in true }) { _ in
            given += 1
            return given < 2
        }
        #expect(result.end == .stopped && result.writtenTokens == 2)
        #expect(kind.guesses ? result.guessed > 0 && result.kept == 1 : result.kept == 0)
    }

    /// With a choice between two letters at each place, drawn with a seed.
    @Test(arguments: Kind.allCases)
    func aSeedGivesTheSameDrawsWithAndWithoutGuesses(kind: Kind) throws {
        // The capital comes close behind its letter.
        let model = try ModelFileOnDisk(kind, steady: true) { values in
            values["output.weight"] = values["output.weight"]?.map { $0 == 0.5 ? 0.9 : $0 }
        }
        let row = FirstRow()
        try model.open().reply(after: letters("xa"), greedy(1), filter: row)
        let gap = row.scores[Int(UInt8(ascii: "b"))] - row.scores[Int(UInt8(ascii: "B"))]
        #expect(gap > 0)
        func reply(seed: UInt64, guesses: Bool) throws -> [Int32] {
            // The capital has about one chance in eight. topP and minP keep it: swapped, they would not.
            let settings = WriteSettings(temperature: gap / 2, topK: 0, topP: 0.999, minP: 0.05, seed: seed, limit: 48)
            return try model.open(guesses: guesses).reply(after: letters("xa"), settings).tokens
        }
        let first = try reply(seed: 3, guesses: true)
        #expect(try reply(seed: 3, guesses: true) == first)
        #expect(try reply(seed: 3, guesses: false) == first)
        #expect(try reply(seed: 4, guesses: true) != first)
        #expect(first.contains { $0 < 97 } && first.contains { $0 >= 97 }, "\(first)")
    }

    /// The penalty's window says how many tokens count: below 0 there are none.
    @Test(arguments: Kind.allCases)
    func aPenaltyWindowUnderZeroCountsAsZero(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        for window in [-1, .min, 0] {
            let written = try model.open().reply(after: letters("xa"), greedy(8, penalty: 10, window: window)).tokens
            #expect(written == letters("bcdabcda"))
        }
    }

    @Test(arguments: [-1, Float.nan, .infinity])
    func aBadPenaltyIsCalledThat(penalty: Float) throws {
        let session = try ModelFileOnDisk(.plain).open()
        let problem = thrown { try session.reply(after: madeUp(3), greedy(3, penalty: penalty)) }
        #expect(problem?.kind == .misuse && problem?.reason.contains("penalty") == true)
    }

    @Test(arguments: Kind.allCases)
    func aUsedSlotIsOverwritten(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(5))
        try session.setCheckpoint(0)
        try session.readAll(madeUp(4, from: 5))
        try session.setCheckpoint(0)
        try session.readAll(madeUp(3, from: 9))
        #expect(session.rewind(to: 9) == 9)
        let after = try session.reply(after: madeUp(1, from: 9), greedy(6)).tokens
        #expect(try samePicks(after, model.open().reply(after: madeUp(10), greedy(6)).tokens, after: madeUp(10),
                              of: model))
        // The first point of the slot is gone.
        #expect(session.rewind(to: 5) == (kind.rewindsFreely ? 5 : 0))
    }

    @Test(arguments: Kind.allCases)
    func point8_theContextIsNeverOverfilled(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open(context: 30)
        let full = try session.reply(after: madeUp(20), greedy(100))
        #expect(full.result.end == .contextFull && full.tokens.count == 10 && session.tokens.count == 30)
        #expect(session.readCount == 29)

        // Too long, by one: nothing is read, and nothing changes.
        #expect(thrown { try session.readAll(madeUp(1)) }?.kind == .context)
        #expect(thrown { try session.reply(after: madeUp(1), greedy(5)) }?.kind == .context)
        #expect(session.tokens.count == 30 && session.readCount == 29)
        // Full: the unread token is read, and nothing is written.
        let none = try session.reply(after: [], greedy(5))
        #expect(none.result.end == .contextFull && none.tokens.isEmpty && session.readCount == 30)

        // Exactly full with what is new.
        let other = try model.open(context: 30)
        #expect(thrown { try other.readAll(madeUp(31)) }?.kind == .context)
        #expect(other.tokens.isEmpty)
        let exact = try other.reply(after: madeUp(30), greedy(5))
        #expect(exact.result.end == .contextFull && exact.tokens.isEmpty && exact.result.readTokens == 30)
        #expect(other.readCount == 30)
        // With a limit of 0 or less nothing was to be written.
        for limit in [0, -3] {
            let read = try model.open(context: 30).reply(after: madeUp(30), greedy(limit))
            #expect(read.result.end == .limit)
        }
        // A limit that is exactly what fits is reached, and one more is not.
        #expect(try model.open(context: 30).reply(after: madeUp(20), greedy(10)).result.end == .limit)
        #expect(try model.open(context: 30).reply(after: madeUp(20), greedy(11)).result.end == .contextFull)
    }

    /// The design review's point: a context that fills up inside a run of right guesses.
    @Test(arguments: Kind.allCases, 20...30)
    func point8_aRunOfRightGuessesStopsAtAFullContext(kind: Kind, context: Int) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open(context: context)
        let full = try session.reply(after: letters("xa"), greedy(100))
        #expect(full.result.end == .contextFull)
        #expect(session.tokens.count == context && full.tokens.count == context - 2)
        #expect(kind.guesses ? full.result.kept > 0 : full.result.kept == 0)
    }

    @Test(arguments: Kind.allCases)
    func point8_aReplyThatEndsIsNotInTheTokens(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true) { values in
            // After "c" the reply ends.
            var output = values["output.weight"] ?? []
            let width = 64, end = 261
            output[end * width + 2] = 2
            values["output.weight"] = output
        }
        let session = try model.open()
        let (written, result) = try session.reply(after: letters("xa"), greedy(20))
        #expect(result.end == .ended && written == letters("bc") && session.tokens == letters("xabc"))
        #expect(session.readCount == 4)
    }

    @Test(arguments: Kind.allCases)
    func point11_checkEstimatesWhatTheSessionHolds(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        for options in [DendriteOptions(contextTokens: 100), DendriteOptions(contextTokens: 2000, guesses: false,
                                                                             checkpointSlots: 5)] {
            guard case .runs(let estimate, _) = MetalEngine().check(model.url, options) else {
                Issue.record("check refuses it")
                return
            }
            let session = try MetalEngine().open(model.url, options) { _ in true }
            #expect(session.contextTokens == options.contextTokens)
            #expect(abs(estimate - session.memoryBytes) <= session.memoryBytes / 10, "\(estimate) \(session.memoryBytes)")
        }
    }

    @Test(arguments: Kind.allCases)
    func point11_openRefusesWhatCheckRefuses(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let long = DendriteOptions(contextTokens: 5000)
        guard case .refused(let expected) = MetalEngine().check(model.url, long) else {
            Issue.record("check does not refuse it")
            return
        }
        #expect(expected.kind == .context)
        #expect(thrown { _ = try MetalEngine().open(model.url, long) { _ in true } } == expected)
        var values: [Double] = []
        #expect(thrown {
            _ = try MetalEngine().open(model.url, DendriteOptions(contextTokens: 100)) {
                values.append($0)
                return false
            }
        }?.kind == .stopped)
        #expect(values == [0])
    }

    /// Checkpoints are taken at opening, so that more than the Mac has is refused then.
    @Test(arguments: [Kind.qwen, .guessing])
    func point11_tooManyCheckpointsForTheMemoryAreRefused(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        #expect(thrown { _ = try model.open(slots: .max) }?.kind == .memory)
        // `check` says the same, and nothing is loaded before the refusal.
        let options = DendriteOptions(contextTokens: 400, checkpointSlots: .max)
        guard case .refused(let problem) = MetalEngine().check(model.url, options) else {
            Issue.record("check accepts it")
            return
        }
        var told: [Double] = []
        let refused = thrown {
            _ = try MetalEngine().open(model.url, options) {
                told.append($0)
                return true
            }
        }
        #expect(problem.kind == .memory && refused == problem && !told.contains(1), "\(told)")
    }

    @Test func aPlainModelTakesNoMemoryForCheckpoints() throws {
        let model = try ModelFileOnDisk(.plain)
        let session = try model.open(slots: .max)
        try session.readAll(madeUp(5))
        try session.setCheckpoint(.max - 1)
        #expect(session.memoryBytes == (try model.open(slots: 0)).memoryBytes)
        #expect(session.rewind(to: 2) == 2)
    }

    @Test(arguments: Kind.allCases)
    func point12_encodingReadsControlTextOnlyWhenAsked(kind: Kind) throws {
        let session = try ModelFileOnDisk(kind).open()
        let vocabulary = session.vocabulary
        #expect(vocabulary.encode("<|im_start|>", readsControl: true) == [TinyVocabulary.imStart])
        #expect(vocabulary.encode("<|im_start|>", readsControl: false) == letters("<|im_start|>"))
        for reads in [true, false] {
            #expect(vocabulary.encode("<think>", readsControl: reads) == [TinyVocabulary.think])
        }
        #expect(vocabulary.isControl(TinyVocabulary.imEnd) && vocabulary.ends(TinyVocabulary.imEnd))
        #expect(vocabulary.isUserDefined(TinyVocabulary.think) && !vocabulary.isControl(TinyVocabulary.think))
        session.close()
        #expect(vocabulary.encode("a", readsControl: true) == letters("a") && vocabulary.count == 9000)
    }
}
