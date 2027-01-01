import Foundation
import Testing
@testable import DendriteSpeed

private let plan = GuessPlan()

/// A reply record: `seconds` for 100 timed tokens.
private func reply(_ engine: String, _ turn: Int, _ prompt: Int, seconds: Double, arm: GuessArm = .guess,
                   mode: ReplyMode = .greedy, tokens: Int = 100, noisy: Bool = false, quick: Bool = false,
                   head: String? = "quick", thermal: Int = 0) -> String {
    var record = GuessRecord(kind: .reply, engine: engine, arm: arm, mode: mode, turn: turn)
    let kept = engine == "ours" ? 2 : 1
    record.take(MeasuredReply(tokens: tokens, seconds: seconds, readSeconds: 0.5, promptTokens: 30,
                              differing: engine == "ours" ? 3 : 0,
                              rounds: [.init(guesses: 4, kept: kept, draftMs: 10, checkMs: 100, ms: 115),
                                       .init(guesses: 4, kept: kept, draftMs: 12, checkMs: 110, ms: 125)]))
    (record.prompt, record.text) = (prompt, ReplyPrompt.all[prompt].kind)
    (record.noisy, record.quick) = (noisy, quick)
    record.head = engine == "ours" ? head : nil
    record.thermal = thermal
    return record.jsonLine
}

/// ABBA for every prompt of an arm: ours takes `ours` seconds a reply in each of its turns, llama.cpp `llama`.
private func arm(_ arm: GuessArm = .guess, mode: ReplyMode = .greedy, ours: (Double, Double) = (5, 5),
                 llama: (Double, Double) = (6, 6), prompts: [Int]? = nil) -> [String] {
    (prompts ?? plan.prompts(arm)).flatMap { prompt in
        [reply("ours", 1, prompt, seconds: ours.0, arm: arm, mode: mode),
         reply("llama", 2, prompt, seconds: llama.0, arm: arm, mode: mode),
         reply("llama", 3, prompt, seconds: llama.1, arm: arm, mode: mode),
         reply("ours", 4, prompt, seconds: ours.1, arm: arm, mode: mode)]
    }
}

private func summary(_ lines: [String], header: String = "## hold guess-greedy-first-a 2026") -> String {
    GuessSummary.lines(([header] + lines).joined(separator: "\n")).joined(separator: "\n")
}

private func line(_ start: String, _ text: String) throws -> String {
    try #require(text.split(separator: "\n").first { $0.hasPrefix(start) }.map(String.init), "no line \(start) in\n\(text)")
}

@Suite struct GuessSummaryTests {
    @Test func turnsArePooledAsTokensOverSeconds() throws {
        // Ours 200 tokens in 4 + 6 s, llama.cpp's in 8 + 8 s.
        var records = arm(ours: (4, 6), llama: (8, 8))
        records[0] = reply("ours", 1, 0, seconds: 4)
        let text = summary(records)
        let code = try line("guess greedy, code:", text)
        #expect(code.contains("ours 20.00 tok/s, llama.cpp 12.50 tok/s, ratio 1.600"), "\(code)")
        #expect(code.contains("turns 40.0 % / 0.0 %") && code.contains("NOISY"))
        #expect(code.contains("kept 50.0 % / 25.0 %"), "\(code)")
        #expect(code.contains("own picks differing 6/200 / 0/200"), "\(code)")
    }

    @Test func theOverallRatioIsTotalTimeOverAllReplies() throws {
        var records = arm(ours: (5, 5), llama: (6, 6))
        // One long reply weighs more than a short one: prompt 0 takes llama.cpp 26 s in each turn, not 6.
        records[1] = reply("llama", 2, 0, seconds: 26)
        records[2] = reply("llama", 3, 0, seconds: 26)
        let overall = try line("guess greedy, all 11 replies:", summary(records))
        #expect(overall.contains("ours 110.0 s, llama.cpp 172.0 s, ratio 1.564"), "\(overall)")
        #expect(!overall.contains("NOISY"))
    }

    @Test func anIncompleteTurnGivesNoRatio() throws {
        var records = arm()
        records.removeLast()  // ours, turn 4, of the last prompt
        let text = summary(records)
        let last = try line("guess greedy, Chinese:", text)
        #expect(last.contains("TURNS MISSING") && last.contains("ratio -"), "\(last)")
        let overall = try line("guess greedy, all 11 replies:", text)
        #expect(overall.contains("ratio -") && overall.contains("TURNS MISSING"), "\(overall)")
        #expect(try line("guess greedy, code:", text).contains("ratio 1.200"))
        // A prompt that was never run is missing too.
        let half = summary(arm(prompts: [0, 1, 2]))
        #expect(try line("guess greedy, all 11 replies:", half).contains("ratio -"))
    }

    @Test func aBuildOrAStopMarksItsHold() throws {
        for note in ["gpu.sh: NOISY: a Swift build ran during this timing", "guess-compare: STOPPED: turn 4"] {
            let text = summary(arm() + [note])
            #expect(try line("guess greedy, code:", text).contains("NOISY"))
            #expect(try line("guess greedy, all 11 replies:", text).contains("NOISY"))
        }
        let other = GuessSummary.lines((["## hold guess-greedy-first-a 1"] + arm() + ["## hold plain-greedy-a 2"]
            + arm(.plain) + ["gpu.sh: NOISY: a Swift build ran during this timing"]).joined(separator: "\n"))
            .joined(separator: "\n")
        #expect(try !line("guess greedy, code:", other).contains("NOISY"))
        #expect(try line("plain greedy, code:", other).contains("NOISY"))
    }

    @Test func pooledFiguresLeaveNoisyPairsOut() throws {
        // The first pair of one reply is spoilt: its 50 s are in no total, nor is that pair of any other reply.
        var records = arm()
        records[0] = reply("ours", 1, 0, seconds: 50, noisy: true)
        let text = summary(records)
        let code = try line("guess greedy, code:", text)
        #expect(code.contains("ours 20.00 tok/s, llama.cpp 16.67 tok/s, ratio 1.200"), "\(code)")
        #expect(code.contains("NOISY") && code.contains("1 noisy pair left out"), "\(code)")
        #expect(code.contains("own picks differing 6/200 / 0/200"), "picks do not depend on timing: \(code)")
        let overall = try line("guess greedy, all 11 replies:", text)
        #expect(overall.contains("ours 55.0 s, llama.cpp 66.0 s, ratio 1.200"), "\(overall)")
        #expect(overall.contains("NOISY") && overall.contains("1 noisy pair left out"), "\(overall)")
    }

    @Test func pooledFiguresGiveNoRatioWithoutACleanPair() throws {
        let text = summary(arm() + ["gpu.sh: NOISY: a Swift build ran during this timing"])
        let overall = try line("guess greedy, all 11 replies:", text)
        #expect(overall.contains("ratio -") && overall.contains("2 noisy pairs left out"), "\(overall)")
    }

    @Test func aHoldRunAgainReplacesItsEarlierRun() throws {
        let raw = ["## hold a 1"] + arm(ours: (50, 50)) + ["## hold a 2"] + arm(ours: (5, 5))
        let text = GuessSummary.lines(raw.joined(separator: "\n")).joined(separator: "\n")
        #expect(try line("guess greedy, code:", text).contains("ratio 1.200"))
    }

    @Test func enginesThatDidNotWriteAsManyTokensGiveNoRatio() throws {
        var records = arm()
        records[1] = reply("llama", 2, 0, seconds: 6, tokens: 90)
        let code = try line("guess greedy, code:", summary(records))
        #expect(code.contains("DIFFERENT WORK") && code.contains("ratio -"), "\(code)")
    }

    @Test func roundTimesAreByTheNumberOfGuesses() throws {
        let text = summary(arm())
        let ours = try line("  guess ours, 4 guesses:", text)
        #expect(ours.contains("44 rounds, median draft 11.00 ms, check 105.00 ms, round 120.00 ms"), "\(ours)")
    }

    @Test func repliesScoredWithDifferentHeadsAreNotPooled() throws {
        var records = arm()
        records[0] = reply("ours", 1, 0, seconds: 5, head: "full")
        let text = summary(records)
        let code = try line("guess greedy, code:", text)
        #expect(code.contains("ratio -") && code.contains("MIXED HEADS"), "\(code)")
        let overall = try line("guess greedy, all 11 replies:", text)
        #expect(overall.contains("ratio -") && overall.contains("MIXED HEADS"), "\(overall)")
        // Each reply of one head: the replies are fine by themselves, but not one figure over them.
        records = arm(prompts: [0]) + arm(prompts: Array(1...10)).map {
            $0.replacingOccurrences(of: "\"head\":\"quick\"", with: "\"head\":\"full\"")
        }
        #expect(try line("guess greedy, code:", summary(records)).contains("ratio 1.200"))
        #expect(try line("guess greedy, all 11 replies:", summary(records)).contains("ratio -"))
    }

    @Test func aQuickRunInTheSameFileIsLeftOut() throws {
        let quick = [1, 2, 3, 4].map {
            reply($0 == 1 || $0 == 4 ? "ours" : "llama", $0, 0, seconds: 1, tokens: 39, quick: true)
        }
        let raw = ["## hold guess-greedy-first-a 1"] + arm() + ["## hold quick 2"] + quick
        let text = GuessSummary.lines(raw.joined(separator: "\n")).joined(separator: "\n")
        #expect(!text.contains("QUICK RUN"), "\(text)")
        #expect(try line("guess greedy, all 11 replies:", text).contains("ratio 1.200"))
        #expect(try line("guess greedy, code:", text).contains("ratio 1.200"))
    }

    @Test func aReplyOnAWarmMachineIsNoisy() throws {
        var records = arm()
        records[1] = reply("llama", 2, 0, seconds: 6, thermal: 1)
        let text = summary(records)
        #expect(try line("guess greedy, code:", text).contains("NOISY"))
        #expect(try line("guess greedy, all 11 replies:", text).contains("NOISY"))
        #expect(try !line("guess greedy, story:", text).contains("NOISY"))
    }

    @Test func aQuickRunSaysSo() throws {
        let records = [0, 7].flatMap { prompt in
            [1, 2, 3, 4].map { reply($0 == 1 || $0 == 4 ? "ours" : "llama", $0, prompt, seconds: 1, quick: true) }
        }
        let text = summary(records)
        #expect(text.contains("QUICK RUN"))
        #expect(try line("guess greedy, all 2 replies:", text).contains("ratio 1.000"))
    }
}

@Suite struct GuessRunTests {
    @Test func theWarmUpIsNotTimedAndEveryReplyComesAfterARest() {
        var log: [String] = []
        var records: [GuessRecord] = []
        let run = GuessSpeedRun(engine: "ours", arm: .plain, mode: .sampled, turn: 4, plan: plan,
                                pause: { log.append("rest \($0)") }, emit: { records.append($0) })
        run.run(prompts: [0, 3], loadSeconds: 2, warmUp: { log.append("warm") }) { prompt in
            log.append("reply \(prompt)")
            return MeasuredReply(tokens: 10, seconds: 1, readSeconds: 0.1, promptTokens: 5, differing: 1, rounds: [])
        }
        #expect(log == ["warm", "rest 5.0", "reply 0", "rest 5.0", "reply 3"])
        #expect(records.map(\.kind) == [.load, .reply, .reply, .memory])
        #expect(records[2].text == "story" && records[2].tokens == 10 && records[2].rounds == 0)
        #expect(records[3].footprintBytes ?? 0 > 0)
    }

    /// A reply written by a machine that warmed up is run again, so its record has to say it is noisy.
    @Test func aWarmMachineMakesARecordNoisy() {
        var records: [GuessRecord] = []
        var states = [0, 0, 2, 0]
        let run = GuessSpeedRun(engine: "ours", arm: .plain, mode: .greedy, turn: 1, plan: plan, pause: { _ in },
                                thermal: { states.isEmpty ? 0 : states.removeFirst() }, emit: { records.append($0) })
        run.run(prompts: [0], loadSeconds: 1, warmUp: {}) { _ in
            MeasuredReply(tokens: 1, seconds: 1, readSeconds: 0, promptTokens: 1, differing: 0, rounds: [])
        }
        #expect(records.map(\.noisy) == [false, true, false])
    }

    @Test func everyRecordOfARunNamesItsHead() {
        var records: [GuessRecord] = []
        let run = GuessSpeedRun(engine: "ours", arm: .guess, mode: .greedy, turn: 1, plan: plan, head: "full",
                                pause: { _ in }, emit: { records.append($0) })
        run.run(prompts: [0], loadSeconds: 1, warmUp: {}) { _ in
            MeasuredReply(tokens: 1, seconds: 1, readSeconds: 0, promptTokens: 1, differing: 0, rounds: [])
        }
        #expect(records.map(\.head) == ["full", "full", "full"])
    }

    @Test func bothEnginesMustReadThePromptAlike() throws {
        let texts = GivenTexts(mode: .greedy, replies: [GivenReply(prompt: 0, promptTokens: [1, 2], tokens: [3])])
        #expect(try texts.reply(0, promptTokens: [1, 2]).tokens == [3])
        #expect(throws: GuessSpeedError.self) { _ = try texts.reply(0, promptTokens: [1]) }
        #expect(throws: GuessSpeedError.self) { _ = try texts.reply(1, promptTokens: [1, 2]) }
    }

    @Test func theChatSettingsAreThoseOfRounds() {
        #expect(plan.sampling(.sampled, thinking: false) == .init(temperature: 0.7, topP: 0.8, topK: 20))
        #expect(plan.sampling(.sampled, thinking: true) == .init(temperature: 0.6, topP: 0.95, topK: 20))
        #expect(plan.prompts(.guess).count == 11 && plan.prompts(.plain) == [0, 3, 7])
    }
}

@Suite struct CopyingArmTests {
    /// The names of the fixtures' prompts, in the form `copy-reference` writes them.
    private static func files(replies names: [String]) throws -> (folder: URL, replies: String, prompts: String) {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("copies-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let prompts = folder.appendingPathComponent("copy-prompts.json")
        try Data(#"""
            {"prompts": [{"name": "rename", "user": "Rename it."}, {"name": "fix", "user": "Fix it."}],
             "tuning": [{"name": "rename", "user": "Rename that."}]}
            """#.utf8).write(to: prompts)
        let texts = names.enumerated().map { index, name in
            #"{"name": "\#(name)", "promptTokens": [1, \#(index)], "written": [7, 8], "ended": true, "text": "x"}"#
        }
        let replies = folder.appendingPathComponent("copy-replies.json")
        try Data(#"{"how": {}, "texts": [\#(texts.joined(separator: ","))]}"#.utf8).write(to: replies)
        return (folder, replies.path, prompts.path)
    }

    @Test func theRepliesAreNumberedAsTheirPromptsWithTheTuningOnesLast() throws {
        let made = try Self.files(replies: ["tuning: rename", "rename", "fix"])
        defer { try? FileManager.default.removeItem(at: made.folder) }
        let copies = try CopyingReplies.read(replies: made.replies, prompts: made.prompts)
        #expect(copies.prompts.map(\.kind) == ["rename", "fix", "tuning: rename"])
        #expect(copies.prompts[2].chat(for: .qwen25).contains("Rename that."))
        #expect(copies.texts.mode == .greedy)
        #expect(try copies.texts.reply(0, promptTokens: [1, 1]).tokens == [7, 8])
        #expect(try copies.texts.reply(2, promptTokens: [1, 0]).prompt == 2)
    }

    @Test func aPromptWithoutAReplyIsOnlyMissingWhenAskedFor() throws {
        let made = try Self.files(replies: ["fix"])
        defer { try? FileManager.default.removeItem(at: made.folder) }
        let copies = try CopyingReplies.read(replies: made.replies, prompts: made.prompts)
        #expect(try copies.texts.reply(1, promptTokens: [1, 0]).tokens == [7, 8])
        #expect(throws: GuessSpeedError.self) { _ = try copies.texts.reply(0, promptTokens: [1, 0]) }
    }

    @Test func repliesRecordedFromAnotherModelAreRefused() throws {
        let made = try Self.files(replies: ["fix"])
        defer { try? FileManager.default.removeItem(at: made.folder) }
        let recorded = try String(contentsOfFile: made.replies, encoding: .utf8)
            .replacingOccurrences(of: #""how": {}"#, with: #""how": {"model": {"bytes": 7, "fileType": "15"}}"#)
        try Data(recorded.utf8).write(to: URL(filePath: made.replies))
        let copies = try CopyingReplies.read(replies: made.replies, prompts: made.prompts)
        try copies.requireModel(bytes: 7)
        #expect(throws: GuessSpeedError.self) { try copies.requireModel(bytes: 8) }
    }

    @Test func theCopyingArmFollowsWholeRepliesOfTheEightPromptsWithoutAGuessingLayer() {
        #expect(GuessArm(rawValue: "copy") == .copy)
        #expect(GuessArm.allCases.filter(\.usesGuessingLayer) == [.guess, .four])
        #expect(plan.prompts(.copy) == Array(0..<8))
        #expect(plan.limit(.copy) == 900 && plan.limit(.guess) == 200 && plan.limit(.plain) == 200)
        #expect(GuessPlan(quick: true).limit(.copy) == 40)
        #expect(plan.copyGuesses == 63)
    }

    @Test func aRecordNamesTheCopyingAndItsOwnPrompt() {
        var records: [GuessRecord] = []
        let run = GuessSpeedRun(engine: "llama", arm: .copy, mode: .greedy, turn: 2, plan: plan, copying: "mod:24:64:48",
                                asked: [ReplyPrompt(kind: "rename", system: nil, user: "u")],
                                pause: { _ in }, emit: { records.append($0) })
        run.run(prompts: [0], loadSeconds: 1, warmUp: {}) { _ in
            MeasuredReply(tokens: 1, seconds: 1, readSeconds: 0, promptTokens: 1, differing: 0, rounds: [])
        }
        #expect(records.map(\.copying) == Array(repeating: "mod:24:64:48", count: 3))
        #expect(records[1].text == "rename")
    }

    private func copyRecords(copying: (Int) -> String) -> [String] {
        plan.prompts(.copy).flatMap { prompt in
            [("ours", 1), ("llama", 2), ("llama", 3), ("ours", 4), ("llama", 5), ("ours", 6), ("ours", 7), ("llama", 8)].map { engine, turn in
                var record = GuessRecord(kind: .reply, engine: engine, arm: .copy, mode: .greedy, turn: turn)
                record.take(MeasuredReply(tokens: 100, seconds: 5, readSeconds: 0, promptTokens: 3, differing: 0, rounds: []))
                (record.prompt, record.text) = (prompt, "prompt \(prompt)x")
                record.copying = engine == "ours" ? "planned" : copying(turn)
                return record.jsonLine
            }
        }
    }

    @Test func theSummaryOfTheCopyingArmNamesItsPromptsByTheRecords() throws {
        let text = summary(copyRecords { _ in "simple:12:48" })
        #expect(try line("copy greedy, prompt 7x:", text).contains("ratio 1.000"))
        #expect(text.contains("copy llama copies by simple:12:48") && text.contains("copy ours copies by planned"))
    }

    @Test func twoKindsOfCopyingAreNotOneMeasurement() throws {
        let text = summary(copyRecords { $0 == 2 ? "simple:12:48" : "simple:12:24" })
        #expect(try line("copy greedy, prompt 0x:", text).contains("ratio -"))
        #expect(try line("copy greedy, all 8 replies:", text).contains("MIXED COPYING"))
    }
}
