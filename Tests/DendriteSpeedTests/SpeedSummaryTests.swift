import Testing
@testable import DendriteSpeed

private func set(_ engine: String, _ turn: Int, _ kind: SpeedRecord.Kind, _ label: String, wall: [Double],
                 extra: Double, written: [Int32] = [], noisy: Bool = false) -> String {
    var record = SpeedRecord(engine: engine, part: kind == .read ? .read512 : .write, turn: turn, kind: kind, label: label)
    record.wallMs = wall
    record.extraMs = wall.map { _ in extra }
    record.written = written
    record.noisy = noisy
    if kind == .read { record.tokens = 512 }
    return record.jsonLine
}

/// Four pairs: ours in turns 1, 4, 6 and 7, llama.cpp's in 2, 3, 5 and 8. Each engine's two times are its first four
/// turns' and its last four turns'.
private func writes(ours: [Double] = [99, 101], llama: [Double] = [110, 110], noisy: Bool = false,
                    llamaWrote: [Int32] = [1, 2]) -> [String] {
    (1...8).map { turn in
        [1, 4, 6, 7].contains(turn)
            ? set("ours", turn, .write, "write", wall: [ours[turn <= 4 ? 0 : 1]], extra: 1, written: [1, 2],
                  noisy: noisy && turn == 1)
            : set("llama", turn, .write, "write", wall: [llama[turn <= 4 ? 0 : 1]], extra: 2, written: llamaWrote)
    }
}

private func summary(_ lines: [String]) -> String {
    SpeedSummary.lines((["## part write"] + lines).joined(separator: "\n")).joined(separator: "\n")
}

/// The one line of the summary that starts so.
private func line(_ start: String, _ text: String) throws -> String {
    try #require(text.split(separator: "\n").first { $0.hasPrefix(start) }.map(String.init), "no line \(start) in\n\(text)")
}

@Suite struct SpeedSummaryTests {
    @Test func bothDefinitionsAreGiven() throws {
        let text = summary(writes())
        // With the scores on the host: ours 100 + 1 against llama's 110.
        let host = try line("write, median, scores on the host", text)
        #expect(host.contains("101.00") && host.contains("110.00") && host.contains("1.089"))
        // To the picked token: ours 100 against 110 + 2.
        let pick = try line("write, median, to the picked token", text)
        #expect(pick.contains("100.00") && pick.contains("112.00") && pick.contains("1.120"))
        #expect(!text.contains("NOISY"))
        #expect(text.contains("wrote the same 2 tokens"))
    }

    @Test func theLineThatNamesTheModelIsNoPart() {
        let raw = (["## model 4b-q4 2740937888 bytes", "## part write"] + writes()).joined(separator: "\n")
        let text = SpeedSummary.lines(raw).joined(separator: "\n")
        #expect(!text.contains("(no part)") && !text.contains("NO RECORDS"), "\(text)")
        #expect(text.contains("== write"))
    }

    /// The rows left to the next step are the delta-net's, which only the Qwen3.5 and 3.8 files have.
    @Test(arguments: [("27b-q4", true), ("9b-q8", true), ("4b-q4", true), ("llama8b-q4", false), ("devstral-q4", false),
                      ("qwen3-8b-q4", false), ("coder7b-q4", false)])
    func theDeltaNetsLinesAreForItsFilesOnly(model: String, delta: Bool) {
        let raw = (["## model \(model) 5 bytes", "## part write"] + writes()).joined(separator: "\n")
        #expect(SpeedSummary.lines(raw).joined(separator: "\n").contains("delta-net") == delta)
    }

    @Test func turnsFarApartAreMarked() throws {
        let row = try line("write, median, to the picked token", summary(writes(ours: [95, 105])))
        #expect(row.contains("10.0 %") && row.contains("NOISY"))
    }

    @Test func aNoisySetMarksItsCase() throws {
        #expect(try line("write, mean, to the picked token", summary(writes(noisy: true))).contains("NOISY"))
    }

    @Test func aNoisyPairIsLeftOutOfThePairsAndCounted() throws {
        let text = summary(writes(noisy: true))
        #expect(try line("write, paired", text).contains("over 3 pairs, 1 noisy pair left out"), "\(text)")
    }

    @Test func aBuildBesideAHoldMakesItsPairsNoisy() throws {
        let text = summary(writes() + ["gpu.sh: NOISY: a Swift build ran during this timing"])
        #expect(try line("write, paired", text).contains("no pairs, 4 noisy pairs left out"), "\(text)")
    }

    @Test func noisyTurnsAreLeftOutOfTheWeightsRead() throws {
        let text = SpeedSummary.lines((["## weights 1000000000", "## part write"]
                                       + writes(ours: [50, 100], noisy: true)).joined(separator: "\n"))
            .joined(separator: "\n")
        // Ours' clean turns are 4, 6 and 7: 50, 100 and 100 ms.
        #expect(try line("weights read", text).contains("ours 12.0 GB/s"), "\(text)")
        #expect(try line("weights read", text).contains("1 noisy turn left out"), "\(text)")
    }

    /// A process that runs two parts says what it holds after each: the later one counts.
    @Test func twoMemoryRecordsOfATurnStillGiveARatio() throws {
        let memory = (1...8).flatMap { turn in
            [1_000_000_000, 2_000_000_000].map { bytes in
                let ours = [1, 4, 6, 7].contains(turn)
                var record = SpeedRecord(engine: ours ? "ours" : "llama", part: .write, turn: turn, kind: .memory,
                                         label: "memory")
                record.allocatedBytes = ours ? bytes : bytes * 2
                return record.jsonLine
            }
        }
        let text = summary(writes() + memory)
        #expect(try line("Metal allocated after the cases", text).hasSuffix("0.500"), "\(text)")
    }

    @Test func differentTextsAreSaid() {
        #expect(summary(writes(llamaWrote: [1, 3])).contains("DIFFERENT TOKENS"))
    }

    @Test func aMissingTurnGivesNoRatio() throws {
        let row = try line("write, median, to the picked token", summary(Array(writes().dropLast())))
        #expect(row.contains("ratio -") && row.contains("TURNS MISSING") && !row.contains("tokens per second"))
    }

    @Test func theRatioIsAlsoSaidAsAShare() throws {
        #expect(try line("write, median, to the picked token", summary(writes())).contains("1.120 (12.0 % more tokens per second)"))
        #expect(try line("write, median, to the picked token", summary(writes(llama: [90, 90])))
            .contains("(8.0 % fewer tokens per second)"))
    }

    @Test func readingIsTheMedianOfEveryRunOfBothOrders() throws {
        func turn(_ engine: String, _ turn: Int, _ wall: [Double]) -> String {
            set(engine, turn, .read, "read 512", wall: wall, extra: 0)
        }
        // Ours in turns 1, 4, 6 and 7: the median of all eight runs is 2000, not the mean of the turns' medians.
        let lines = [turn("ours", 1, [2000, 2000, 2000, 2000, 2000]), turn("llama", 2, [2560]), turn("llama", 3, [2560]),
                     turn("ours", 4, [4000]), turn("llama", 5, [2560]), turn("ours", 6, [4000]), turn("ours", 7, [4000]),
                     turn("llama", 8, [2560])]
        let row = try line("read 512, to the picked token", summary(lines))
        #expect(row.contains("256.0") && row.contains("200.0") && row.contains("1.280") && row.contains("NOISY"))
        // One order alone is not the whole of it.
        #expect(try line("read 512, to the picked token", summary(Array(lines.prefix(4)))).contains("ratio -"))
    }

    /// A part run again replaces the earlier run, and what the lock's script said about a run stays with it.
    @Test func theLatestRunOfAPartCounts() throws {
        let raw = (["## part write"] + writes(ours: [50, 50]) + ["## part write"] + writes()).joined(separator: "\n")
        let text = SpeedSummary.lines(raw).joined(separator: "\n")
        #expect(try line("write, median, to the picked token", text).contains("100.00"))
    }

    @Test func theHoldsOfAPartArePutTogether() throws {
        let all = writes()
        let raw = (["## part write hold a x"] + all[0..<4] + ["## part write hold b x"] + all[4...]).joined(separator: "\n")
        let text = SpeedSummary.lines(raw).joined(separator: "\n")
        #expect(try line("write, median, to the picked token", text).contains("1.120"))
    }

    @Test func aSwiftBuildDuringAHoldMarksThePartNoisy() throws {
        let text = summary(writes() + ["gpu.sh: NOISY: a Swift build ran during this timing"])
        #expect(text.contains("a Swift build ran"))
        #expect(try line("write, median, to the picked token", text).contains("NOISY"))
    }

    @Test func aPartWithoutRecordsSaysSo() {
        let text = summary(["speed-compare: STOPPED: turn 1 ours status 1"])
        #expect(text.contains("NO RECORDS") && text.contains("STOPPED: turn 1 ours status 1"))
    }

    @Test func sameTokensIsOnlySaidOfAllTurns() {
        let text = summary(Array(writes().dropLast()))
        #expect(!text.contains("wrote the same") && text.contains("tokens not compared"))
    }

    @Test func aBrokenLineIsNotPassedOver() {
        #expect(summary(writes() + ["{\"engine\":\"ours\",\"par"]).contains("UNREADABLE"))
    }

    @Test func theLocksStopIsSaidAndProgressIsNot() {
        let text = summary(writes() + ["speed-compare: write, turn 2, llama", "gpu.sh: STOPPED FOR TIME: its results are incomplete."])
        #expect(text.contains("STOPPED FOR TIME") && !text.contains("turn 2, llama"))
    }

    private func load(_ engine: String, _ turn: Int, seconds: Double) -> [String] {
        [SpeedRecord.Kind.load, .memory].map { kind in
            var record = SpeedRecord(engine: engine, part: .write, turn: turn, kind: kind, label: kind.rawValue)
            record.seconds = kind == .load ? seconds : nil
            record.allocatedBytes = engine == "ours" ? 11_000_000_000 : 10_000_000_000
            record.footprintBytes = engine == "ours" ? 1_000_000_000 : 2_000_000_000
            return record.jsonLine
        }
    }

    @Test func loadAndMemoryHaveRatiosThatSayWhichWayTheyGo() throws {
        let records = [(1, 9.0), (4, 1.0), (6, 1.0), (7, 1.0)].flatMap { load("ours", $0.0, seconds: $0.1) }
            + [(2, 2.0), (3, 2.0), (5, 2.0), (8, 7.0)].flatMap { load("llama", $0.0, seconds: $0.1) }
        let text = summary(records)
        // Every load reads a warm file cache, so the median of all of them.
        #expect(try line("load, llama.cpp's time / ours (above 1: ours loads sooner), medians", text).hasSuffix("2.000"))
        #expect(try line("Metal allocated after the cases, ours / llama.cpp's (above 1: ours holds more)", text).contains("1.100"))
        #expect(try line("footprint after load, ours / llama.cpp's (above 1: ours holds more)", text).contains("0.500"))
        #expect(try line("load, llama.cpp's time / ours", summary(load("ours", 1, seconds: 1))).hasSuffix("-"))
    }

    /// Pair by pair, turns of one hold, so that what the machine did meanwhile is in both halves of each ratio.
    @Test func pairedTurnsAreGivenWithTheirSpread() throws {
        var lines = writes(ours: [100, 100], llama: [110, 110])
        lines[1] = set("llama", 2, .write, "write", wall: [120], extra: 2, written: [1, 2])
        let row = try line("write, paired", summary(lines))
        // Scores on the host: 110 / 101, but 120 / 101 in the first pair.
        #expect(row.contains("median 1.089 (1.089 to 1.188) over 4 pairs"), "\(row)")
        #expect(try line("write, paired", summary(Array(lines.dropLast()))).contains("over 3 pairs"))
    }

    /// The speed of writing is bound by the memory: what a file's figure is compared by is how much of it is read.
    @Test func writingGivesTheWeightsReadPerSecond() throws {
        let text = summary(["## weights 5000000000"] + writes(ours: [99, 101]))
        #expect(try line("weights read", text).contains("5.00 GB a step, ours 50.0 GB/s"), "\(text)")
        #expect(!summary(writes()).contains("weights read"))
    }

    private func pause(_ engine: String, _ turn: Int, _ label: String, wall: Double, extra: Double) -> String {
        var record = SpeedRecord(engine: engine, part: .pause, turn: turn, kind: .pause, label: label)
        record.wallMs = [wall, wall, wall]
        record.extraMs = [extra, extra, extra]
        return record.jsonLine
    }

    @Test func thePauseShowsWhatIdleCostsEachEngine() throws {
        let lines = [("ours", 1, 0.1), ("llama", 2, 1.0), ("llama", 3, 1.0), ("ours", 4, 0.1), ("llama", 5, 1.0),
                     ("ours", 6, 0.1), ("llama", 8, 1.0), ("ours", 7, 0.1)].flatMap { engine, turn, extra in
            let base = engine == "ours" ? 100.0 : 104.0
            return [pause(engine, turn, "straight", wall: base, extra: extra),
                    pause(engine, turn, "after idle", wall: engine == "ours" ? 340 : 105, extra: extra)]
        }
        let text = summary(lines)
        // To the picked token: llama.cpp's own pick is added, ours is in the step already.
        #expect(try line("one token straight after a step", text).contains("ours 100.00 ms, llama.cpp 105.00 ms"))
        #expect(try line("one token after 15 s idle", text).contains("ours 340.00 ms, llama.cpp 106.00 ms"))
        #expect(try line("extra after the pause", text).contains("ours 240.00 ms, llama.cpp 1.00 ms"))
        #expect(try line("extra after the pause", summary(Array(lines.dropLast(2)))).contains("ours -"))
    }

    @Test func theSummarySaysHowOftenASetIsRunAgain() {
        #expect(summary(writes()).contains("run once more at most"))
    }
}

/// `write 6000` as `writes()` makes writing, with 200 times each: ours 100 ms in the first 50 and 110 ms in the rest.
private func longWrites(label: String, part: SpeedPart, written: [Int32]) -> [String] {
    (1...8).map { turn in
        let ours = [1, 4, 6, 7].contains(turn)
        var record = SpeedRecord(engine: ours ? "ours" : "llama", part: part, turn: turn, kind: .write, label: label)
        record.wallMs = (0..<200).map { $0 < 50 ? 100 : 110 }
        record.extraMs = record.wallMs.map { _ in ours ? 1 : 2 }
        record.written = written
        return record.jsonLine
    }
}

/// A session's runs: the three warm-up tokens of writing are its first three.
private func sessions(ms: Double = 121, written: [Int32] = Array(0..<200), noisy: Set<Int> = []) -> [String] {
    [1, 4, 6, 7].map { turn in
        var record = SpeedRecord(engine: "ours", part: .session6000, turn: turn, kind: .session, label: "session 6000")
        record.wallMs = [500, 500, 500] + Array(repeating: ms, count: 196)
        record.written = written
        record.seconds = ms * 199 / 1000
        record.callMs = ms * 200
        record.noisy = noisy.contains(turn)
        return record.jsonLine
    }
}

@Suite struct SpeedSummaryLongWritingTests {
    private let written = Array(Int32(3)..<203)

    @Test func theLongWritingsAreGivenAsWritingIs() throws {
        let text = summary(writes() + longWrites(label: "write 2000", part: .write2000, written: [7])
            + longWrites(label: "write 6000", part: .write6000, written: [9]))
        #expect(try line("write 6000, median, scores on the host", text).contains("ours 111.00 ms"))
        #expect(try line("write 2000, mean, to the picked token", text).contains("ratio"))
        #expect(try line("write 2000, paired", text).contains("over 4 pairs"))
        // Each length's text is compared with itself only.
        #expect(!text.contains("DIFFERENT TOKENS"))
        #expect(try line("write 6000: every turn", text).contains("same 1 tokens"))
        #expect(try line("write 6000 ours, by position", text)
            .contains("first 50 median 100.00 ms, last 50 median 110.00 ms"))
    }

    @Test func theWeightsReadAreThoseOfTheShortWriting() throws {
        let text = summary(["## weights 1000000000"] + writes(ours: [100, 100], llama: [100, 100])
            + longWrites(label: "write 6000", part: .write6000, written: [9]))
        #expect(try line("weights read", text).contains("ours 10.0 GB/s"), "\(text)")
    }

    @Test func theSessionIsPutBesideTheModelsOwnLoop() throws {
        let text = summary(longWrites(label: "write 6000", part: .write6000, written: written) + sessions())
        let times = try line("session 6000, ms a token", text)
        #expect(times.contains("from writeSeconds 121.00") && times.contains("clock around the call 121.00"), "\(text)")
        // 121 ms against the loop's 110: the three first tokens of the session, its warm-up, are left out.
        let against = try line("session 6000 / write 6000", text)
        #expect(against.contains("median 1.100 (1.100 to 1.100) over 4 pairs"), "\(text)")
        #expect(try line("session 6000 ours, by position", text).contains("first 50 median 121.00 ms"))
        #expect(try line("session 6000: ", text).contains("same text as write 6000"), "\(text)")
    }

    @Test func aSessionThatWritesOtherTokensIsSaid() throws {
        var other = written
        other[10] = 1
        let text = summary(longWrites(label: "write 6000", part: .write6000, written: other) + sessions())
        #expect(try line("session 6000: ", text).contains("parts from write 6000 at written token 10"), "\(text)")
    }

    @Test func aNoisySessionTurnIsLeftOutOfThePairs() throws {
        let text = summary(longWrites(label: "write 6000", part: .write6000, written: written) + sessions(noisy: [4]))
        #expect(try line("session 6000 / write 6000", text).contains("over 3 pairs, 1 noisy pair left out"), "\(text)")
    }
}
