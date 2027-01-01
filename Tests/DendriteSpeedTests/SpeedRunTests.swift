import Testing
@testable import DendriteSpeed

/// Plays an engine: notes what it is asked and answers with made-up times.
private final class FakeEngine: SpeedEngine {
    var position = 0
    var calls: [String] = []
    /// The wall time of the next step, by the count of steps so far.
    var time: (Int) -> Double = { _ in 10 }
    var steps = 0
    var read: [Int32] = []
    /// The wall time of the next step of 512 tokens, by the count of those so far. Unless set, as `time`.
    var readTime: ((Int) -> Double)?
    var reads = 0

    func step(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep {
        calls.append("step \(tokens.count)\(allScored ? " all" : "") at \(position)")
        read += tokens
        position += tokens.count
        steps += 1
        var wall = time(steps)
        if tokens.count == 512, let readTime {
            reads += 1
            wall = readTime(reads)
        }
        return SpeedStep(wallMs: wall, gpuMs: nil, extraMs: 1, picks: [Int32(steps)])
    }
    func keep(_ kept: Int, of rows: Int) throws {
        calls.append("keep \(kept) of \(rows)")
        position -= rows - kept
    }
    func reset() throws {
        calls.append("reset")
        position = 0
    }
}

private func records(_ part: SpeedPart, _ engine: FakeEngine, quick: Bool = false) throws -> [SpeedRecord] {
    var records: [SpeedRecord] = []
    try SpeedRun(engine: engine, name: "ours", turn: 1, plan: SpeedPlan(quick: quick), rest: 15,
                 pause: { engine.calls.append("rest \($0)") }) { records.append($0) }.run(part)
    return records
}

/// Plays a session: notes what it was asked and gives made-up times.
private final class FakeSession: SpeedSession {
    var asked: [(prompt: Int, limit: Int)] = []
    /// The time of the next token, by the count of the runs so far.
    var time: (Int) -> Double = { _ in 10 }

    func write(after prompt: [Int32], limit: Int) throws -> SessionWrite {
        asked.append((prompt.count, limit))
        return SessionWrite(written: (0..<Int32(limit)).map { $0 }, stepMs: (0..<limit - 1).map { _ in time(asked.count) },
                            writeSeconds: 2, callMs: 2100)
    }
}

@Suite struct SpeedPlanTests {
    @Test func readsGoInStepsOf512() {
        #expect(SpeedPlan().readSteps(2000) == [512, 512, 512, 464])
        #expect(SpeedPlan().readSteps(512) == [512])
        #expect(SpeedPlan().readSteps(8000).reduce(0, +) == 8000)
    }

    @Test func tokensAreTheSameEveryTimeAndOrdinary() {
        let tokens = SpeedPlan().tokens()
        #expect(tokens == SpeedPlan().tokens())
        #expect(tokens.count == 8192)
        #expect(tokens.allSatisfy { (1000..<90_000).contains($0) })
        #expect(Set(tokens).count > 7000)
    }
}

@Suite struct SpeedTurnTests {
    @Test func writingAndCheckingAreOneOrderReadingBoth() {
        // Four pairs of turns for everything compared, ours first in two of them: a balanced order.
        for part in [SpeedPart.write, .write2000, .write6000, .check, .read512, .read2000, .read8000, .pause] {
            #expect(part.turns("ours") == [1, 4, 6, 7] && part.turns("llama") == [2, 3, 5, 8])
        }
        // llama.cpp has no session: its turns are ours alone.
        #expect(SpeedPart.session6000.turns("ours") == [1, 4, 6, 7] && SpeedPart.session6000.turns("llama") == [])
    }
}

@Suite struct SpeedRunTests {
    /// The same rule as for a reply: what a warm machine timed is run again.
    @Test func aWarmMachineMakesTimingsNoisy() throws {
        for state in [0, 1] {
            let engine = FakeEngine()
            var all: [SpeedRecord] = []
            let run = SpeedRun(engine: engine, name: "ours", turn: 1, plan: SpeedPlan(), pause: { _ in },
                               thermal: { engine.steps > 0 ? state : 0 }) { all.append($0) }
            try run.run(.write)
            try run.run(.read512)
            #expect(all.map(\.noisy) == [state == 1, state == 1], "thermal state \(state)")
        }
    }

    @Test func writingFeedsThePickAndTimes200AfterTheWarmUp() throws {
        let engine = FakeEngine()
        let all = try records(.write, engine)
        let write = try #require(all.first)
        #expect(all.count == 1 && write.kind == .write && !write.noisy && write.attempts == 1)
        #expect(write.wallMs.count == 200 && write.extraMs.count == 200 && write.written.count == 200)
        #expect(Array(engine.calls.prefix(3)) == ["reset", "step 512 at 0", "step 1 at 512"])
        #expect(engine.steps == 1 + 3 + 200)
        // The prompt's pick is read first, then each step's own.
        #expect(Array(engine.read[512..<516]) == [1, 2, 3, 4])
        #expect(write.written.first == 4)
    }

    /// The same writing after a longer prompt, which is read in steps of 512 and not timed.
    @Test(arguments: [(SpeedPart.write2000, 2000, "write 2000", [512, 512, 512, 464]),
                      (.write6000, 6000, "write 6000", Array(repeating: 512, count: 11) + [368])])
    func longWritingReadsItsPromptInStepsAndThenWritesAsWritingDoes(part: SpeedPart, prompt: Int, label: String,
                                                                    steps: [Int]) throws {
        let engine = FakeEngine()
        let write = try #require(try records(part, engine).first)
        #expect(write.kind == .write && write.part == part && write.label == label)
        #expect(write.wallMs.count == 200 && write.written.count == 200)
        var position = 0
        let reading = steps.map { count in
            defer { position += count }
            return "step \(count) at \(position)"
        }
        #expect(Array(engine.calls.prefix(steps.count + 2)) == ["reset"] + reading + ["step 1 at \(prompt)"])
        #expect(engine.steps == steps.count + 3 + 200)
        #expect(Array(engine.read[0..<prompt]) == Array(SpeedPlan().tokens()[0..<prompt]))
    }

    /// The session is asked for the prompt and tokens of `write-6000`, and every run of it is recorded.
    @Test func theSessionPartRecordsTheTimesOfEveryToken() throws {
        let session = FakeSession()
        var all: [SpeedRecord] = []
        try SpeedRun(engine: FakeEngine(), name: "ours", turn: 4, plan: SpeedPlan(), pause: { _ in },
                     thermal: { 0 }) { all.append($0) }.run(session)
        let record = try #require(all.first)
        #expect(all.count == 1 && record.part == .session6000 && record.kind == .session && record.turn == 4)
        #expect(record.label == "session 6000" && record.wallMs.count == 199 && record.written.count == 200)
        #expect(record.seconds == 2 && record.callMs == 2100 && record.attempts == 1 && !record.noisy)
        #expect(session.asked.map(\.prompt) == [6000] && session.asked.map(\.limit) == [200])
    }

    @Test func aSessionThatDriftsIsRunAgain() throws {
        let session = FakeSession()
        var steps = 0
        session.time = { _ in
            steps += 1
            return steps % 199 > 100 ? 12 : 10
        }
        var all: [SpeedRecord] = []
        try SpeedRun(engine: FakeEngine(), name: "ours", turn: 1, plan: SpeedPlan(), pause: { _ in },
                     thermal: { 0 }) { all.append($0) }.run(session)
        #expect(session.asked.count == 2 && all.first?.noisy == true && all.first?.attempts == 2)
    }

    /// The session part has no engine to drive, so it cannot be run as the others.
    @Test func theSessionPartIsNotRunAsAnEnginePart() {
        #expect(throws: SpeedError.self) { _ = try records(.session6000, FakeEngine()) }
    }

    @Test func oneSlowTokenDoesNotMakeWritingNoisyButASlowStretchDoes() throws {
        let hiccup = FakeEngine()
        hiccup.time = { $0 == 50 ? 16 : 10 }
        #expect(try records(.write, hiccup)[0].noisy == false)
        let drift = FakeEngine()
        drift.time = { ($0 % 204) > 100 ? 12 : 10 }
        let write = try records(.write, drift)[0]
        #expect(write.noisy && write.attempts == 2)
    }

    @Test func checksTakeTurnsWithAnUntimedStepBeforeEachTimedOne() throws {
        let engine = FakeEngine()
        let checks = try records(.check, engine)
        #expect(checks.map(\.label) == ["check 5, 1 kept", "check 5, all kept", "check 8, 1 kept", "check 8, all kept"])
        #expect(checks.allSatisfy { $0.wallMs.count == 9 && $0.keepMs.count == 9 && $0.kind == .check })
        #expect(Array(engine.calls.prefix(12)) == [
            "reset", "step 512 at 0",
            "step 5 all at 512", "keep 1 of 5", "step 5 all at 513", "keep 1 of 5",
            "step 5 all at 514", "keep 5 of 5", "step 5 all at 519", "keep 5 of 5",
            "step 8 all at 524", "keep 1 of 8",
        ])
    }

    /// The depth a check runs at must not depend on how often a set had to be timed again.
    @Test func aCheckTimedAgainStartsFromTheSamePrompt() throws {
        let engine = FakeEngine()
        engine.time = { $0 % 7 == 0 ? 20 : 10 }
        _ = try records(.check, engine)
        let starts = engine.calls.indices.filter { engine.calls[$0] == "reset" }
        #expect(starts.count == 2)
        #expect(starts.map { engine.calls[$0 + 2] } == Array(repeating: "step 5 all at 512", count: 2))
    }

    @Test func readingSumsItsStepsAndRestsBeforeEveryTimedRun() throws {
        let engine = FakeEngine()
        let read = try #require(try records(.read2000, engine).first)
        #expect(read.label == "read 2000" && read.tokens == 2000 && read.rest == 15 && read.attempts == 1)
        #expect(read.wallMs == [40, 40, 40] && read.stepWallMs.count == 12 && read.thermals.count == 3)
        // The warm-up has no rest. Every timed run rests, wakes the GPU with a token it throws away, and starts empty.
        #expect(Array(engine.calls.prefix(7)) == ["reset", "step 512 at 0", "reset", "rest 15.0", "step 1 at 0", "reset",
                                                  "step 512 at 0"])
        #expect(engine.calls.filter { $0 == "rest 15.0" }.count == 3)
        #expect(engine.calls.filter { $0 == "step 1 at 0" }.count == 3)
        #expect(try records(.read512, FakeEngine())[0].wallMs.count == 3)
        #expect(try records(.read8000, FakeEngine())[0].wallMs.count == 2)
    }

    @Test func aNoisyReadIsRunOnceMoreAndEveryRunStays() throws {
        let engine = FakeEngine()
        engine.readTime = { $0 == 3 ? 20 : 10 }
        let read = try records(.read512, engine)[0]
        #expect(read.attempts == 2 && read.wallMs.count == 6 && read.wallMs.contains(20) && read.noisy)
        let never = FakeEngine()
        never.readTime = { $0 % 2 == 0 ? 20 : 10 }
        let still = try records(.read512, never)[0]
        #expect(still.attempts == 2 && still.wallMs.count == 6)
        // A long read is too long to be run again within its hold.
        let long = FakeEngine()
        long.time = { $0 == 20 ? 90 : 10 }
        #expect(try records(.read8000, long)[0].attempts == 1)
    }

    @Test func thePauseIsMeasuredOnOneTokenAtPosition512() throws {
        let engine = FakeEngine()
        let sets = try records(.pause, engine)
        #expect(sets.map(\.label) == ["straight", "after idle"])
        #expect(sets.allSatisfy { $0.kind == .pause && $0.wallMs.count == 5 })
        #expect(sets[0].rest == 0 && sets[1].rest == 15)
        // A warm-up, then the two in turns.
        #expect(Array(engine.calls.prefix(10)) == ["reset", "step 512 at 0", "step 1 at 512",
                                                   "reset", "step 512 at 0", "step 1 at 512",
                                                   "reset", "step 512 at 0", "rest 15.0", "step 1 at 512"])
        #expect(engine.calls.filter { $0 == "rest 15.0" }.count == 5)
        #expect(engine.calls.filter { $0 == "step 1 at 512" }.count == 11)
    }

    @Test func theDiagnosisReadsTwentyTimesAtOnceAndTenTimesRested() throws {
        let engine = FakeEngine()
        let runs = try records(.steady, engine)
        #expect(runs.map(\.label) == Array(repeating: "back to back", count: 20) + Array(repeating: "rested", count: 10))
        #expect(runs.allSatisfy { $0.wallMs == [10] && $0.tokens == 512 })
        #expect(engine.calls.filter { $0.hasPrefix("rest ") }.count == 10)
        #expect(engine.steps == 40)
    }
}
