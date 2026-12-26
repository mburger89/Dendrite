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

/// ABBA: ours in turns 1 and 4, llama.cpp's in 2 and 3.
private func writes(ours: [Double] = [99, 101], llama: [Double] = [110, 110], noisy: Bool = false,
                    llamaWrote: [Int32] = [1, 2]) -> [String] {
    [set("ours", 1, .write, "write", wall: [ours[0]], extra: 1, written: [1, 2], noisy: noisy),
     set("llama", 2, .write, "write", wall: [llama[0]], extra: 2, written: llamaWrote),
     set("llama", 3, .write, "write", wall: [llama[1]], extra: 2, written: llamaWrote),
     set("ours", 4, .write, "write", wall: [ours[1]], extra: 1, written: [1, 2])]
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

    @Test func turnsFarApartAreMarked() throws {
        let row = try line("write, median, to the picked token", summary(writes(ours: [95, 105])))
        #expect(row.contains("10.0 %") && row.contains("NOISY"))
    }

    @Test func aNoisySetMarksItsCase() throws {
        #expect(try line("write, mean, to the picked token", summary(writes(noisy: true))).contains("NOISY"))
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
        let raw = (["## part write hold a x"] + all[0..<2] + ["## part write hold b x"] + all[2...]).joined(separator: "\n")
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

    @Test func sameTokensIsOnlySaidOfAllFourTurns() {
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
        let records = load("ours", 1, seconds: 9) + load("llama", 2, seconds: 7) + load("llama", 3, seconds: 2)
            + load("ours", 4, seconds: 1)
        let text = summary(records)
        #expect(try line("load, llama.cpp's time / ours (above 1: ours loads sooner)", text).hasSuffix("2.000"))
        #expect(text.contains("first loads, not in the ratio: ours 9.00 s, llama.cpp 7.00 s"))
        #expect(try line("Metal allocated after the cases, ours / llama.cpp's (above 1: ours holds more)", text).contains("1.100"))
        #expect(try line("footprint after load, ours / llama.cpp's (above 1: ours holds more)", text).contains("0.500"))
        #expect(try line("load, llama.cpp's time / ours", summary(Array(records.dropLast(2)))).hasSuffix("-"))
    }

    private func pause(_ engine: String, _ turn: Int, _ label: String, wall: Double, extra: Double) -> String {
        var record = SpeedRecord(engine: engine, part: .pause, turn: turn, kind: .pause, label: label)
        record.wallMs = [wall, wall, wall]
        record.extraMs = [extra, extra, extra]
        return record.jsonLine
    }

    @Test func thePauseShowsWhatIdleCostsEachEngine() throws {
        let lines = [("ours", 1, 0.1), ("llama", 2, 1.0), ("llama", 3, 1.0), ("ours", 4, 0.1)].flatMap {
            engine, turn, extra in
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
