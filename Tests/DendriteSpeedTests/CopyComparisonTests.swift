import Testing
@testable import DendriteSpeed

/// One reply of 100 timed tokens in `seconds`.
private func reply(_ engine: String, _ turn: Int, _ prompt: Int, seconds: Double, copying: String?,
                   arm: GuessArm = .copy, noisy: Bool = false) -> String {
    var record = GuessRecord(kind: .reply, engine: engine, arm: arm, mode: .greedy, turn: turn)
    record.take(MeasuredReply(tokens: 100, seconds: seconds, readSeconds: 0.5, promptTokens: 30, differing: 0,
                              rounds: [.init(guesses: 40, kept: 25, draftMs: 1, checkMs: 100, ms: 101)]))
    (record.prompt, record.text, record.noisy, record.copying) = (prompt, "p\(prompt)", noisy, copying)
    return record.jsonLine
}

/// One raw file of a model and one way of copying: the four tuning prompts, each turn taking `seconds` a reply.
private func tuning(_ model: String, _ copying: String, _ seconds: [Double], engine: String = "ours") -> String {
    let lines = seconds.enumerated().flatMap { turn, each in
        ["## hold \(model).\(engine).\(copying).\(turn) x"]
            + (8..<12).map { reply(engine, turn + 1, $0, seconds: each, copying: copying) }
    }
    return (["## model \(model) 5 bytes"] + lines).joined(separator: "\n")
}

private func line(_ start: String, _ lines: [String]) throws -> String {
    try #require(lines.first { $0.hasPrefix(start) }, "no line \(start) in\n\(lines.joined(separator: "\n"))")
}

@Suite struct SettingsSummaryTests {
    @Test func theLeastTotalOverTheFilesWins() throws {
        let out = SettingsSummary.lines([
            tuning("a", "planned:16:64", [1, 1, 1]), tuning("b", "planned:16:64", [3, 3, 3]),
            tuning("a", "planned:16:16", [2, 2, 2]), tuning("b", "planned:16:16", [1, 1, 1]),
        ])
        // 4 prompts: 16 s against 12 s.
        #expect(try line("ours planned:16:64:", out).contains("16.00 s"))
        #expect(try line("ours planned:16:16:", out).contains("12.00 s"))
        #expect(try line("chosen for ours", out).contains("planned:16:16"))
    }

    @Test func withinOnePercentTheSmallerRoundAndThenTheLookNearTheLastCopyWin() throws {
        let out = SettingsSummary.lines([
            tuning("a", "planned:16:64", [1.0, 1.0, 1.0]), tuning("a", "planned:0:16", [1.005, 1.005, 1.005]),
            tuning("a", "planned:16:16", [1.008, 1.008, 1.008]), tuning("a", "fixed:3:15", [1.2, 1.2, 1.2]),
        ])
        #expect(try line("chosen for ours", out).contains("planned:16:16"), "\(out)")
    }

    /// A setting seen once is for screening: it is not chosen over those measured in more turns.
    @Test func onlyTheMostMeasuredSettingsCanWinAndNoisyTurnsAreLeftOut() throws {
        let llama = tuning("a", "simple:12:24", [1, 1, 1], engine: "llama")
            + "\n## hold extra x\n"
            + (8..<12).map { reply("llama", 4, $0, seconds: 0.1, copying: "simple:12:24", noisy: true) }
            .joined(separator: "\n")
        let out = SettingsSummary.lines([tuning("a", "planned:0:16", [1]), tuning("a", "planned:16:16", [2, 2, 2]),
                                         tuning("a", "planned:16:64", [3, 3, 3]), llama])
        // The noisy turn counts for nothing in the figure, and is said to be left out.
        #expect(try line("llama.cpp simple:12:24:", out).contains("4.00 s over 3 turns"), "\(out)")
        #expect(try line("llama.cpp simple:12:24:", out).contains("1 turn left out"))
        #expect(try line("chosen for ours", out).contains("planned:16:16"), "\(out)")
        #expect(try line("ours planned:16:16:", out).contains("8.00 s"), "\(out)")
        #expect(try line("ours planned:0:16:", out).contains("1 turn"))
    }

    /// A confirmed setting that lost a turn to noise must not drop out unseen: nothing is chosen until it is run again.
    @Test func aConfirmedSettingThatLacksATurnStopsTheChoice() throws {
        var lost = tuning("a", "planned:16:16", [0.5, 0.5])
        lost += "\n## hold a.ours.planned:16:16.2 x\n"
            + (8..<12).map { reply("ours", 3, $0, seconds: 0.5, copying: "planned:16:16", noisy: true) }
            .joined(separator: "\n")
        let out = SettingsSummary.lines([lost, tuning("a", "planned:16:64", [1, 1, 1])])
        #expect(try line("NOT CHOSEN for ours", out).contains("tune.a.planned:16:16.t3"), "\(out)")
        #expect(!out.contains { $0.hasPrefix("chosen for ours") })
    }

    @Test func llamaIsNotGivenASlowerMethodForATurnThatIsMissing() throws {
        let out = SettingsSummary.lines([
            tuning("a", "simple:12:48", [2, 2, 2], engine: "llama"), tuning("a", "mod:24:24:8", [1, 1], engine: "llama"),
            tuning("a", "map-k:12:24", [5], engine: "llama"),
        ])
        #expect(try line("NOT CHOSEN for llama.cpp, a", out).contains("tune-llama.a.mod:24:24:8.t3"), "\(out)")
        #expect(!out.contains { $0.hasPrefix("chosen for llama.cpp") })
    }

    /// llama.cpp writes its method out in full; the unit, and so what has to be run again, has the name as it was given.
    @Test func aMethodIsNamedAsItWasAskedFor() throws {
        func raw(_ given: String, _ full: String, _ seconds: Double, noisy: Bool = false) -> String {
            (["## model a 5 bytes", "## hold tune-llama.a.\(given).t1 x"]
                + (8..<12).map { reply("llama", 1, $0, seconds: seconds, copying: full, noisy: noisy) })
                .joined(separator: "\n")
        }
        let chosen = SettingsSummary.lines([raw("map-k:12:48", "map-k:12:48:1", 1)])
        #expect(try line("chosen for llama.cpp, a", chosen).contains("map-k:12:48 ("), "\(chosen)")
        // A method whose only turn stayed noisy could be the fastest: it must not drop out unseen.
        let out = SettingsSummary.lines([raw("map-k:12:48", "map-k:12:48:1", 0.5, noisy: true),
                                         raw("simple:12:24", "simple:12:24", 1)])
        #expect(try line("NOT CHOSEN for llama.cpp, a", out).contains("tune-llama.a.map-k:12:48.t1"), "\(out)")
        #expect(try line("NOT CHOSEN for llama.cpp, a", out).contains("TUNE_SETTINGS"))
        #expect(!out.contains { $0.hasPrefix("chosen for llama.cpp") })
    }

    @Test func aSettingWithoutEveryFileIsNotRanked() throws {
        let out = SettingsSummary.lines([tuning("a", "planned:16:64", [1]), tuning("b", "planned:16:64", [1]),
                                         tuning("a", "planned:16:16", [0.1])])
        #expect(try line("ours planned:16:16:", out).contains("MISSING"))
        #expect(try line("chosen for ours", out).contains("planned:16:64"))
    }

    @Test func llamaGetsItsBestForEachFile() throws {
        let out = SettingsSummary.lines([
            tuning("a", "simple:12:48", [2], engine: "llama"), tuning("a", "mod:24:24:8", [1], engine: "llama"),
            tuning("b", "simple:12:48", [1], engine: "llama"), tuning("b", "mod:24:24:8", [3], engine: "llama"),
        ])
        #expect(try line("chosen for llama.cpp, a", out).contains("mod:24:24:8"))
        #expect(try line("chosen for llama.cpp, b", out).contains("simple:12:48"))
    }
}

@Suite struct OnOffSummaryTests {
    /// Turns 1 to 8 of one reply each, on and off in the same hold.
    private func raw(_ copying: String?, _ seconds: [Double]) -> String {
        (["## model a 5 bytes"] + seconds.enumerated().flatMap { turn, each in
            ["## hold a.\(copying ?? "off").\(turn) x",
             reply("ours", turn + 1, 0, seconds: each, copying: copying, arm: .plain)]
        }).joined(separator: "\n")
    }

    @Test func theMedianOfThePairedTurnsDecides() throws {
        let out = OnOffSummary.lines(off: raw(nil, [10, 10, 10, 10]), on: raw("planned", [10.05, 10.05, 10.3, 10.02]))
        #expect(try line("on / off, time, all replies", out).contains("median 1.005 (1.002 to 1.030) over 4 pairs"))
        #expect(try line("verdict", out).contains("at most 1 % slower: yes"))
        let slower = OnOffSummary.lines(off: raw(nil, [10, 10]), on: raw("planned", [10.2, 10.3]))
        #expect(try line("verdict", slower).contains("at most 1 % slower: NO"))
    }

    @Test func repliesThatCopiedInTwoWaysGiveNoVerdict() throws {
        let on = raw("planned", [10, 10]) + "\n## hold x y\n"
            + reply("ours", 3, 0, seconds: 10, copying: "planned:16:16", arm: .plain)
        let out = OnOffSummary.lines(off: raw(nil, [10, 10, 10]), on: on)
        #expect(try line("verdict", out).contains("MIXED COPYING"), "\(out)")
    }

    /// A verdict over fewer replies than were run has to say which it lacks.
    @Test func aPromptWithoutACleanReplyOnBothSidesIsNamedInTheVerdict() throws {
        func side(_ noisy: Bool) -> String {
            (["## model a 5 bytes"] + (1...2).flatMap { turn in
                ["## hold a.\(turn) x", reply("ours", turn, 0, seconds: 10, copying: nil, arm: .plain),
                 reply("ours", turn, 1, seconds: 10, copying: nil, arm: .plain, noisy: noisy)]
            }).joined(separator: "\n")
        }
        let out = OnOffSummary.lines(off: side(false), on: side(true))
        #expect(try line("verdict", out).contains("without p1"), "\(out)")
        #expect(try !line("verdict", OnOffSummary.lines(off: side(false), on: side(false))).contains("without"))
    }

    @Test func aTurnWithoutItsPairAndTooFewPairsAreSaid() throws {
        let out = OnOffSummary.lines(off: raw(nil, [10, 10, 10]), on: raw("planned", [10]))
        #expect(try line("on / off, time, all replies", out).contains("over 1 pairs"))
        #expect(try line("verdict", out).contains("too few pairs"))
    }
}

@Suite struct CopyArmSummaryTests {
    private func raw() -> String {
        (["## hold c x"] + (0..<8).flatMap { prompt in
            [1, 4, 6, 7].map { reply("ours", $0, prompt, seconds: 1, copying: "planned") }
                + [2, 3, 5, 8].map { reply("llama", $0, prompt, seconds: 1.2, copying: "simple:12:24") }
        }).joined(separator: "\n")
    }

    @Test func theCopyingArmHasFourTurnsAShareOfCopiedTextAndPairs() throws {
        let out = GuessSummary.lines(raw())
        #expect(try line("copy greedy, p0:", out).contains("ratio 1.200"))
        #expect(try line("copy greedy, p0:", out).contains("copied 25.0 % / 25.0 % of the tokens"))
        #expect(try line("copy greedy, all 8 replies:", out).contains("ratio 1.200"))
        #expect(try line("copy greedy, paired", out).contains("median 1.200 (1.200 to 1.200) over 4 pairs"))
        #expect(out.joined(separator: "\n").contains("llama.cpp copies by a single method"))
    }

    @Test func aNoisyPairIsLeftOutOfThePairsAndCounted() throws {
        let noisy = raw() + "\n## hold d x\n" + reply("ours", 1, 0, seconds: 9, copying: "planned", noisy: true)
        let out = GuessSummary.lines(noisy)
        #expect(try line("copy greedy, paired", out).contains("1 noisy pair left out"), "\(out)")
    }
}
