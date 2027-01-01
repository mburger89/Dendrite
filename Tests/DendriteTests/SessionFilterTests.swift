@testable import Dendrite
import DendriteTestSupport
import Testing

/// The interface's points on the filter.
@Suite(.enabled(if: sessionsRun))
struct SessionFilterTests {
    /// Allows one token at a time: the one of `script` that comes after what was accepted.
    private func script(_ tokens: [Int32]) -> Rules {
        Rules { accepted in accepted.count < tokens.count ? [tokens[accepted.count]] : nil }
    }

    @Test(arguments: Kind.allCases, [true, false])
    func point4_onlyAllowedTokensAreWrittenAndAccepted(kind: Kind, guesses: Bool) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        // What the model writes by itself, then what it would not, then what it would again.
        let wanted = letters("bcdabcda" + "zqz" + "abcdabcdabcd" + "BCDa")
        let rules = script(wanted)
        let session = try model.open(guesses: guesses)
        let (written, result) = try session.reply(after: letters("xa"), greedy(wanted.count), filter: rules)
        #expect(written == wanted && rules.accepted == wanted)
        #expect(session.tokens == letters("xa") + wanted)
        // `mask` only after a refusal.
        #expect(rules.refusals > 0 && rules.masks == rules.refusals)
        #expect(guesses && kind.guesses ? result.kept > 0 : result.guessed == 0)
    }

    @Test(arguments: Kind.allCases, [true, false])
    func point4_aFilterThatAllowsWhatTheModelWritesMasksNothing(kind: Kind, guesses: Bool) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let wanted = letters(String(repeating: "bcda", count: 6))
        let rules = script(wanted)
        let written = try model.open(guesses: guesses).reply(after: letters("xa"), greedy(24), filter: rules).tokens
        #expect(written == wanted && rules.accepted == wanted)
        #expect(rules.masks == 0 && rules.asked == 24)
    }

    /// What a filter's methods see of the sequence: all that was given and written, the token in hand included.
    @Test(arguments: Kind.allCases, [true, false])
    func theTokensAreUpToDateInsideTheFilter(kind: Kind, guesses: Bool) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let prompt = [Int32](repeating: letters("x")[0], count: 99) + letters("a")
        // What the model writes by itself, then what it would not, then what it would again.
        let wanted = letters("bcdabcda" + "zqz" + "abcdabcdabcd" + "BCDa")
        for empty in [true, false] {
            let session = try model.open(guesses: guesses)
            if !empty { try session.readAll(Array(prompt.prefix(40))) }
            let rules = script(wanted)
            var seen: Set<String> = []
            rules.seen = { [weak rules] method in
                guard let rules else { return }
                seen.insert(method)
                let expected = prompt + rules.accepted
                #expect(session.tokens == expected, "\(method) after \(rules.accepted.count)")
                // In `accept`, a token not guessed is not read yet. At a pick, all before it is.
                let least = method == "accept" ? expected.count - 1 : expected.count
                let most = method == "accept" && !(guesses && kind.guesses) ? least : expected.count
                #expect((least...most).contains(session.readCount),
                        "\(method) after \(rules.accepted.count): \(session.readCount)")
            }
            let result = try session.write(after: Array(prompt.dropFirst(empty ? 0 : 40)), greedy(wanted.count),
                                           filter: rules, onStep: { _ in true }, onToken: { _ in true })
            #expect(result.writtenTokens == wanted.count && rules.accepted == wanted)
            #expect(seen == ["isActive", "allows", "mask", "accept"])
            #expect(guesses && kind.guesses ? result.kept > 0 : result.guessed == 0)
        }
    }

    @Test(arguments: Kind.allCases)
    func point4_aFilterThatSleepsIsNotAsked(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let rules = Rules { _ in [] }
        rules.active = { _ in false }
        let written = try model.open().reply(after: letters("xa"), greedy(12), filter: rules).tokens
        #expect(rules.accepted == written && written.count == 12 && rules.asked == 0 && rules.masks == 0)
    }

    @Test(arguments: Kind.allCases)
    func point4_aFilterThatLeavesNothingIsMisuse(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open()
        try session.readAll(letters("x"))
        try session.setCheckpoint(0)
        let rules = Rules { accepted in accepted.count < 9 ? nil : [] }
        #expect(thrown { try session.reply(after: letters("a"), greedy(30), filter: rules) }?.kind == .misuse)
        // Found while writing, it counts as the other errors do: the sequence is empty, checkpoints and all.
        #expect(session.tokens.isEmpty && session.readCount == 0)
        #expect(session.rewind(to: 1) == 0)
        #expect(try session.reply(after: letters("xa"), greedy(8)).tokens == letters("bcdabcda"))
    }

    @Test(arguments: Kind.allCases)
    func point4_whereOnlyTheEndIsAllowedTheReplyEnds(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let end = TinyVocabulary.imEnd
        let only = Rules { _ in [end] }
        let ended = try model.open().reply(after: letters("xa"), greedy(8, ignoresEnd: true), filter: only)
        #expect(ended.result.end == .ended && ended.tokens.isEmpty && only.accepted.isEmpty)

        // With more allowed it goes on, though the end scores higher than what is left.
        let more = Rules { _ in [end, Int32(UInt8(ascii: "z"))] }
        let model2 = try ModelFileOnDisk(kind, steady: true) { values in
            var output = values["output.weight"] ?? []
            for phase in 0..<4 { output[Int(end) * 64 + phase] = 2 }
            values["output.weight"] = output
        }
        let on = try model2.open().reply(after: letters("xa"), greedy(8, ignoresEnd: true), filter: more)
        #expect(on.result.end == .limit && on.tokens == letters("zzzzzzzz") && more.accepted == on.tokens)
    }

    @Test(arguments: Kind.allCases)
    func point5_aFilterThatWakesInARunOfRightGuessesBindsTheNextRow(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let banned = Int32(UInt8(ascii: "c"))
        /// Awake from this many accepted tokens on, when "c" may no longer follow.
        func reply(from: Int, guesses: Bool) throws -> (tokens: [Int32], result: WriteResult, rules: Rules) {
            let rules = Rules { _ in Set((0..<9000).map { Int32($0) }).subtracting([banned]) }
            rules.active = { $0.count >= from }
            let (tokens, result) = try model.open(guesses: guesses).reply(after: letters("xa"), greedy(40),
                                                                          filter: rules)
            return (tokens, result, rules)
        }
        // Wherever in a step the filter wakes.
        for from in 13...21 {
            let with = try reply(from: from, guesses: true), without = try reply(from: from, guesses: false)
            #expect(with.tokens == without.tokens, "awake from \(from)")
            #expect(!with.tokens.dropFirst(from).contains(banned) && with.tokens.prefix(from).contains(banned))
            #expect(with.rules.accepted == with.tokens)
            #expect(kind.guesses ? with.result.kept > 0 : with.result.guessed == 0)
        }
    }
}
