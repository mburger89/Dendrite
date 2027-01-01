import Foundation
import Testing
@testable import dendrite_proof

/// The judging of `dendrite-proof compare`, on made-up rows: no GPU and no model.

/// A list as the reference files hold it, best first.
private func list(_ entries: (Int, Float)...) -> [ScoredToken] { entries.map { ScoredToken(id: $0.0, score: $0.1) } }

/// A row of ours: its five best, and its scores of the tokens the readings list.
private func row(_ top: [ScoredToken], also: [ScoredToken] = [], gpuPick: Int? = nil) -> PositionRow {
    var scores: [Int: Float] = [:]
    for scored in also + top { scores[scored.id] = scored.score }
    return PositionRow(top: top, scores: scores, gpuPick: gpuPick ?? top[0].id)
}

private func scores<T>(_ values: [Float], _ body: (UnsafeBufferPointer<Float>) throws -> T) rethrows -> T {
    try values.withUnsafeBufferPointer(body)
}

/// A text of `positions` equal rows, for ours and both readings.
private func agreeing(_ name: String, positions: Int) -> TextCase {
    let top = list((7, 20), (3, 10))
    let logs = [Double](repeating: -1, count: positions - 1)
    let reading = ReferenceReading(top: Array(repeating: top, count: positions), logProbabilities: logs)
    return TextCase(name: name, ours: OurReading(rows: Array(repeating: row(top), count: positions), logProbabilities: logs),
                    batched: reading, single: reading)
}

private func replacing(_ text: TextCase, _ positions: [Int], with new: PositionRow) -> TextCase {
    var rows = text.ours.rows
    for position in positions { rows[position] = new }
    return TextCase(name: text.name, ours: OurReading(rows: rows, logProbabilities: text.ours.logProbabilities),
                    batched: text.batched, single: text.single)
}

@Suite struct CompareJudgingTests {
    @Test func theLastPartOfAReadingKeepsTheLogProbabilitiesThatBelongToIt() {
        let lists = (0..<5).map { list(($0, 1)) }
        let last = ReferenceReading(top: lists, logProbabilities: [-1, -2, -3, -4]).from(3)
        #expect(last.top.map { $0.map(\.id) } == [[3], [4]])
        #expect(last.logProbabilities == [-4])
    }

    @Test func bestFiveAreOrderedAndTheLowerIdWinsATie() throws {
        let measured = try scores([1, 5, 3, 5, 2, 0, 4]) { try PositionRow(scores: $0, wanted: [5, 0], gpuPick: 1) }
        #expect(measured.top.map(\.id) == [1, 3, 6, 2, 4])
        #expect(measured.scores[5] == 0)
        #expect(measured.scores[0] == 1)
    }

    @Test func scoresThatAreNotNumbersAreAnError() {
        for bad in [Float.nan, .infinity, -.infinity] {
            #expect(throws: (any Error).self) { try scores([1, 2, bad, 3, 4, 5]) { try PositionRow(scores: $0, wanted: [], gpuPick: 0) } }
        }
        #expect(throws: (any Error).self) { try scores([1, 2, 3, 4, 5]) { try PositionRow(scores: $0, wanted: [9], gpuPick: 4) } }
        #expect(throws: (any Error).self) { try scores([1, 2, 3, 4, 5]) { try PositionRow(scores: $0, wanted: [], gpuPick: 5) } }
    }

    @Test func logProbabilityIsOfTheSoftmaxOfAllScores() throws {
        let value = try scores([0, 0, 0, 0]) { try logProbability($0, of: 2) }
        #expect(abs(value - log(0.25)) < 1e-12)
        let large = try scores([1000, 999]) { try logProbability($0, of: 0) }
        #expect(abs(large - (-log(1 + exp(-1.0)))) < 1e-12)
        #expect(throws: (any Error).self) { try scores([0, 1]) { try logProbability($0, of: 2) } }
    }

    @Test func equalRowsPass() throws {
        let judged = try judgeStep([agreeing("code", positions: 100)])
        #expect(judged.failures.isEmpty)
        #expect(judged.equalShares == [1, 1])
        #expect(judged.differences.isEmpty)
        #expect(judged.positions == 100)
    }

    @Test func aPickOfEitherReadingIsAccepted() throws {
        var text = agreeing("code", positions: 100)
        var single = text.single.top
        single[4] = list((3, 20), (7, 10))
        text = TextCase(name: "code", ours: text.ours, batched: text.batched,
                        single: ReferenceReading(top: single, logProbabilities: text.single.logProbabilities))
        let judged = try judgeStep([text])
        #expect(judged.failures.isEmpty)
        #expect(judged.equalShares == [1, 0.99])
        let difference = try #require(judged.differences.first)
        #expect(difference.position == 4)
        #expect(difference.accepted)
        #expect(difference.picks == [7, 3])
        #expect(difference.gaps == [0, 0.5])
    }

    @Test func aNearTieInOneReadingIsAccepted() throws {
        let top = list((7, 20), (3, 19.99))
        let ours = row(list((3, 20.001), (7, 20)))
        let text = TextCase(name: "code", ours: OurReading(rows: [ours], logProbabilities: []),
                            batched: ReferenceReading(top: [top], logProbabilities: []),
                            single: ReferenceReading(top: [list((7, 20), (3, 10))], logProbabilities: []))
        let difference = try #require(try pickDifference("code", 0, ours, [text.batched.top[0], text.single.top[0]]))
        #expect(difference.accepted)
        #expect(abs((difference.gaps[0] ?? 1) - 5e-4) < 1e-6)
        #expect(difference.ourScores == [20.001, 20, 20])
        #expect(difference.theirScoresOfOurs == [19.99, 10])
    }

    @Test func aWideGapOrAnUnlistedTokenIsNotAccepted() throws {
        let top = list((7, 20), (3, 19.9))
        let wide = try #require(try pickDifference("code", 0, row(list((3, 21), (7, 20))), [top, top]))
        #expect(!wide.accepted)
        // Token 9 is in neither list, so how far behind it is there is not known, however small our own gap is.
        let unlisted = try #require(try pickDifference("code", 0, row(list((9, 20.0001), (7, 20))), [top, top]))
        #expect(!unlisted.accepted)
        #expect(unlisted.gaps == [nil, nil])

        let text = replacing(agreeing("code", positions: 200), [8], with: row(list((3, 21), (7, 20))))
        let judged = try judgeStep([text])
        #expect(judged.failures.count == 1)
        #expect(judged.equalShares == [0.995, 0.995])
    }

    @Test func tooFewEqualPicksFailEvenWhenEachIsANearTie() throws {
        let near = list((7, 20), (3, 19.999))
        let reading = ReferenceReading(top: Array(repeating: near, count: 100), logProbabilities: Array(repeating: -1, count: 99))
        let ours = OurReading(rows: (0..<100).map { row($0 < 2 ? list((3, 20), (7, 19.999)) : near) },
                              logProbabilities: reading.logProbabilities)
        let judged = try judgeStep([TextCase(name: "code", ours: ours, batched: reading, single: reading)])
        #expect(judged.differences.allSatisfy { $0.accepted })
        #expect(judged.failures.count == 2)  // One for each reading.
    }

    @Test func theMeanLogProbabilityOfAllTextsIsHeldAgainstTheSingleReading() throws {
        func text(_ ourLog: Double, batchedLog: Double, singleLog: Double) -> TextCase {
            let same = agreeing("code", positions: 3)
            return TextCase(name: "code", ours: OurReading(rows: same.ours.rows, logProbabilities: [ourLog, ourLog]),
                            batched: ReferenceReading(top: same.batched.top, logProbabilities: [batchedLog, batchedLog]),
                            single: ReferenceReading(top: same.single.top, logProbabilities: [singleLog, singleLog]))
        }
        // Far from the batched reading, near the single one: only the single one counts.
        #expect(try judgeStep([text(-1.0009, batchedLog: -2, singleLog: -1)]).failures.isEmpty)
        #expect(try judgeStep([text(-1.0011, batchedLog: -1.0011, singleLog: -1)]).failures.count == 1)
        // Each text alone is out, together they are level.
        #expect(try judgeStep([text(-1.1, batchedLog: -1, singleLog: -1), text(-0.9, batchedLog: -1, singleLog: -1)]).failures.isEmpty)
    }

    @Test func scoreDifferencesAreOfAllTheReadingsTokensOverTheBestScore() throws {
        // Token 3 is not among our own five best; its score of ours counts all the same.
        let text = TextCase(name: "code",
                            ours: OurReading(rows: [row(list((7, 20.02), (8, 1)), also: list((3, 10.1)))], logProbabilities: []),
                            batched: ReferenceReading(top: [list((7, 20), (3, 10))], logProbabilities: []),
                            single: ReferenceReading(top: [list((7, 20.04), (3, 10))], logProbabilities: []))
        let judged = try judgeStep([text])
        let all = try #require(judged.scoreDifferences.last)
        #expect(abs(all.batched.largest - 5e-3) < 1e-6)
        #expect(abs(all.single.largest - 0.1 / 20.04) < 1e-6)
        #expect(abs(all.llama.largest - 2e-3) < 1e-6)
        let missing = TextCase(name: "code", ours: OurReading(rows: [row(list((7, 20.02), (8, 1)))], logProbabilities: []),
                               batched: text.batched, single: text.single)
        #expect(throws: (any Error).self) { try judgeStep([missing]) }
    }

    @Test func aWrongTopPickOfTheGPUFails() throws {
        let top = list((7, 20), (3, 10))
        let measured = try scores([1, 5, 5, 2, 0]) { try PositionRow(scores: $0, wanted: [], gpuPick: 2) }
        #expect(measured.gpuPick == 2)
        #expect(measured.top[0].id == 1)  // The lower id wins the tie, so 2 is wrong.

        let wrong = row(top, gpuPick: 3)
        let judged = try judgeStep([replacing(agreeing("code", positions: 100), [5], with: wrong)])
        #expect(judged.failures.count == 1)

        let reference = GreedyReference(written: [7, 7], top: [top, top], replayedTop: [top, top])
        #expect(try judgeGreedy("story", [row(top), wrong], reference).failures.count == 1)
        // Written freely, the wrong pick is also the token that was written.
        let free = try judgeFree("story", [row(top), wrong], reference, endOfText: [3])
        #expect(free.failures.count == 2)
        #expect(free.first?.ourToken == 3)
    }

    @Test func writingFreelyNamesTheFirstDifferenceOnly() throws {
        let top = list((7, 20), (3, 10))
        let reference = GreedyReference(written: Array(repeating: 7, count: 300), top: Array(repeating: top, count: 300),
                                        replayedTop: Array(repeating: top, count: 300))
        var rows = Array(repeating: row(top), count: 300)
        let same = try judgeFree("story", rows, reference, endOfText: [99])
        #expect(same.first == nil)
        #expect(same.failures.isEmpty)
        #expect(same.written == reference.written)

        // Far from llama.cpp at 2; what comes after is another text, which is not judged.
        rows[2] = row(list((3, 21), (7, 20)))
        rows[4] = row(list((3, 21), (7, 10)))
        let off = try judgeFree("story", rows, reference, endOfText: [99])
        #expect(off.first?.position == 2)
        #expect(off.first?.accepted == false)
        #expect(off.first?.gaps.count == 2)
        #expect(off.failures.count == 1)

        rows[2] = row(list((3, 20.001), (7, 20)))
        var near = reference.top
        near[2] = list((7, 20), (3, 19.999))
        let accepted = try judgeFree("story", rows, GreedyReference(written: reference.written, top: near,
                                                                    replayedTop: reference.replayedTop), endOfText: [99])
        #expect(accepted.first?.accepted == true)
        #expect(accepted.failures.isEmpty)
    }

    @Test func writingFreelyStopsOnlyAtTheEndOfText() throws {
        let top = list((7, 20), (3, 10))
        let reference = GreedyReference(written: [7, 7, 7], top: [top, top, top], replayedTop: [top, top, top])
        // Ended where llama.cpp went on: a difference at that token.
        let ended = try judgeFree("story", [row(top), row(list((3, 30), (7, 20)))], reference, endOfText: [3])
        #expect(ended.first?.position == 1)
        #expect(ended.failures.count == 1)
        #expect(throws: (any Error).self) { try judgeFree("story", [row(top)], reference, endOfText: [3]) }
        #expect(throws: (any Error).self) { try judgeFree("story", [], reference, endOfText: [3]) }
    }

    @Test func theMarkdownRowPutsEachReadingsOwnPickFirst() throws {
        let ours = row(list((927, 18.5), (5, 1)), also: list((2738, 18.25)))
        let readings = [list((2738, 19), (927, 18)), list((927, 17), (2738, 16))]
        let difference = try #require(try pickDifference("data", 258, ours, readings))
        let rows = differenceRows([difference], step: "8") { "\($0)" }
        #expect(rows == ["| 8 | data 258 | 927 | 2738 / 927 | 18.5 / 18.25 / 18.5 "
                         + "| 19.0 / 18.0, 5.26e-02 | 17.0 / 17.0, 0.00e+00 | accepted |"])
        let unlisted = try #require(try pickDifference("code", 0, row(list((9, 3)), also: list((2, 1))), [list((2, 4)), list((2, 4))]))
        #expect(differenceRows([unlisted], step: "fed") { "\($0)" }
                == ["| fed | code 0 | 9 | 2 / 2 | 3.0 / 1.0 / 1.0 | 4.0 / not listed, unknown | 4.0 / not listed, unknown | NOT ACCEPTED |"])
        #expect(tokenCell(5, Array("a|`b\n".utf8)) == "5 ``\"a\\|`b\\n\"``")
    }

    @Test func missingRowsAreErrors() {
        let whole = agreeing("code", positions: 10)
        let short = TextCase(name: "code", ours: OurReading(rows: Array(whole.ours.rows.dropLast()), logProbabilities: whole.ours.logProbabilities),
                             batched: whole.batched, single: whole.single)
        let noLogs = TextCase(name: "code", ours: OurReading(rows: whole.ours.rows, logProbabilities: []),
                              batched: whole.batched, single: whole.single)
        let notANumber = TextCase(name: "code", ours: OurReading(rows: whole.ours.rows, logProbabilities: whole.ours.logProbabilities.map { _ in .nan }),
                                  batched: whole.batched, single: whole.single)
        for bad in [short, noLogs, notANumber] {
            #expect(throws: (any Error).self) { try judgeStep([bad]) }
        }
        #expect(throws: (any Error).self) { try judgeStep([]) }
    }

    @Test func aReferenceFileWithAShortListIsAnError() throws {
        #expect(throws: (any Error).self) { try tokenList([7, 20, 3]) }
        #expect(throws: (any Error).self) { try tokenList([]) }
        #expect(try tokenList([7, 20, 3, 10]) == list((7, 20), (3, 10)))
    }

    @Test func greedyNamesTheFirstDifferenceAndJudgesEveryOne() throws {
        let top = list((7, 20), (3, 10))
        let near = list((7, 20), (3, 19.999))
        var rows = Array(repeating: row(top), count: 5)
        let replay = Array(repeating: top, count: 5)
        var theirs = replay
        var reference = GreedyReference(written: [7, 7, 7, 7, 7], top: theirs, replayedTop: replay)
        #expect(try judgeGreedy("story", rows, reference).differences.isEmpty)

        theirs[2] = near
        reference = GreedyReference(written: [7, 7, 7, 7, 7], top: theirs, replayedTop: replay)
        rows[2] = row(list((3, 20), (7, 19.999)))
        rows[4] = row(list((3, 20), (7, 10)))
        let judged = try judgeGreedy("story", rows, reference)
        #expect(judged.differences.map(\.position) == [2, 4])
        #expect(judged.differences.map(\.accepted) == [true, false])
        #expect(judged.failures.count == 1)

        #expect(throws: (any Error).self) { try judgeGreedy("story", Array(rows.dropLast()), reference) }
    }

    @Test func theOtherMarkdownRowsKeepTheirColumns() throws {
        let text = TextCase(name: "code",
                            ours: OurReading(rows: [row(list((7, 20.02), (3, 10))), row(list((7, 20), (3, 10)))], logProbabilities: [-1.5]),
                            batched: ReferenceReading(top: [list((7, 20), (3, 10)), list((3, 20), (7, 10))], logProbabilities: [-2]),
                            single: ReferenceReading(top: [list((7, 20.04), (3, 10)), list((7, 20), (3, 10))], logProbabilities: [-1.5]))
        let judged = try judgeStep([text])
        #expect(picksRow(8, judged) == "| 8 | 50.00 % | 100.00 % | 1 | 0 | 0.000 % |")
        #expect(meanRows(8, judged).first == "| 8 | code | -1.500000 | -2.000000 | -1.500000 |")
        let spreads = spreadRows([(8, judged)])
        #expect(spreads.first == "| code | ours, 8 to a step, against .512 | 5.0e-01 | 5.0e-01 | 5.0e-01 | 2 |")
        #expect(spreads.contains { $0.hasPrefix("| code | llama.cpp against itself |") })
        #expect(spreads.count == 6)  // Two of ours and llama.cpp's, for the text and for all.
        let top = list((7, 20), (3, 10))
        let reference = GreedyReference(written: [7, 7], top: [top, top], replayedTop: [top, top])
        let free = try judgeFree("story", [row(top), row(list((3, 30), (7, 20)))], reference, endOfText: [99])
        let fed = try judgeGreedy("story", [row(top), row(top)], reference)
        #expect(greedyRows("story", free: free, fed: fed, positions: 2)
                == ["| story | written freely by Dendrite | 2 | at position 1 | 1 (the first difference) | 1 |",
                    "| story | fed llama.cpp's written tokens | 2 | none | 0 | 0 |"])
    }

    @Test func namesAreNotRepeatedAndTheGreedyTextsAreThePrompts() throws {
        try requireNoRepeats(["code", "data"], in: "--texts")
        try requireNoRepeats([512, 8, 1], in: "--steps")
        #expect(throws: (any Error).self) { try requireNoRepeats(["code", "code"], in: "--texts") }
        #expect(throws: (any Error).self) { try requireNoRepeats([8, 1, 8], in: "--steps") }
        try requireGreedyNames(["story", "code"], prompts: ["code", "story"])
        for names in [["code"], ["code", "code"], ["code", "story", "story"], ["code", "other"]] {
            #expect(throws: (any Error).self) { try requireGreedyNames(names, prompts: ["code", "story"]) }
        }
    }

    @Test func aTextHasExactlyFiveHundredTokens() throws {
        #expect(CompareLimits.textTokens == 500)
        try requireTextLength(500, of: "code")
        for count in [0, 499, 501] { #expect(throws: (any Error).self) { try requireTextLength(count, of: "code") } }
    }

    @Test func aRunThatLeavesSomethingOutCannotPass() {
        #expect(partialRun(steps: [512, 8, 1], texts: ["code", "english", "german", "data"]) == nil)
        #expect(partialRun(steps: [512, 8], texts: ["code", "english", "german", "data"]) != nil)
        #expect(partialRun(steps: [512, 8, 1], texts: ["data"]) != nil)
    }
}

/// For the files whose kernels are not those of the plan's first model: the exact reading decides alone, and the long
/// text's later positions are judged on their own.
@Suite struct ComparePlainModelTests {
    private let seven = list((7, 20), (3, 10)), three = list((3, 20), (7, 10))

    /// 100 positions on which ours agrees with the single reading and the batched one differs at 5.
    private func splitText() -> TextCase {
        let same = agreeing("code", positions: 100)
        var batched = same.batched.top
        for position in 0..<5 { batched[position] = three }
        return TextCase(name: "code", ours: same.ours,
                        batched: ReferenceReading(top: batched, logProbabilities: same.batched.logProbabilities),
                        single: same.single)
    }

    @Test func theArchitectureSaysWhichReadingDecides() {
        #expect(Deciding(architecture: "qwen35") == Deciding(texts: [0, 1], greedy: [0, 1]))
        for architecture in ["llama", "mistral3", "qwen2", "qwen3"] {
            #expect(Deciding(architecture: architecture) == Deciding(texts: [1], greedy: [0]))
        }
    }

    @Test func theBatchedReadingIsOnlyReportedWhereTheSingleOneDecides() throws {
        #expect(try judgeStep([splitText()]).failures.count == 1)  // 95 % equal against the batched one.
        let judged = try judgeStep([splitText()], deciding: [1])
        #expect(judged.failures.isEmpty)
        #expect(judged.equalShares == [0.95, 1])
        #expect(judged.differences.count == 5)
        #expect(judged.differences.allSatisfy { $0.accepted })
    }

    @Test func aPickOfTheBatchedReadingAloneIsNotAccepted() throws {
        // Ours is the batched reading's pick, far from the single one's.
        let ours = row(three, also: seven)
        let difference = try #require(try pickDifference("code", 0, ours, [three, seven], deciding: [1]))
        #expect(!difference.accepted)
        #expect(try #require(try pickDifference("code", 0, ours, [three, seven])).accepted)
    }

    @Test func aGreedyTextIsDecidedByWhatLlamaCppWrote() throws {
        let reference = GreedyReference(written: [7, 7], top: [seven, seven], replayedTop: [seven, three])
        let rows = [row(seven), row(three, also: seven)]
        #expect(try judgeGreedy("story", rows, reference).failures.isEmpty)
        #expect(try judgeGreedy("story", rows, reference, deciding: [0]).failures.count == 1)
        #expect(try judgeFree("story", rows, reference, endOfText: [3], deciding: [0]).first?.accepted == false)
    }

    @Test func theLongTextsReadingsStartWhereTheyAreJudged() throws {
        let plain = try longReadings(count: 9000, judgeFrom: nil, firstStep: nil)
        #expect(plain == [LongReading(step: 512, firstStep: nil, from: 0), LongReading(step: 8, firstStep: nil, from: 0),
                          LongReading(step: 1, firstStep: nil, from: 8800)])
        let asked = try longReadings(count: 9000, judgeFrom: 8192, firstStep: 256)
        #expect(asked.last == LongReading(step: 512, firstStep: 256, from: 0))
        #expect(asked[2] == LongReading(step: 1, firstStep: nil, from: 8192))
        // After a first step of 256, one step of 512 covers the positions on both sides of 8,192.
        let ranges = stepRanges(count: 9000, from: 0, step: 512, firstStep: 256)
        #expect(ranges.first == 0..<256)
        #expect(ranges.contains(7936..<8448))
        #expect(ranges.last?.upperBound == 9000)
        #expect(stepRanges(count: 10, from: 4, step: 4, firstStep: nil) == [4..<8, 8..<10])
        for bad in [(0, nil), (9000, nil), (nil, 0), (nil, 513)] as [(Int?, Int?)] {
            #expect(throws: (any Error).self) { try longReadings(count: 9000, judgeFrom: bad.0, firstStep: bad.1) }
        }
    }

    @Test func theLaterPositionsAreJudgedByThemselves() throws {
        // Two wrong picks among 1,000 positions pass; among the last 100 they do not.
        let text = replacing(agreeing("long", positions: 1000), [950, 951], with: row(list((3, 20.001), (7, 20)), also: seven))
        #expect(try judgeStep([text], deciding: [1]).equalShares == [0.998, 0.998])
        let later = text.from(900)
        #expect(later.ours.rows.count == 100)
        #expect(later.ours.logProbabilities.count == 99)
        #expect(try judgeStep([later], deciding: [1]).equalShares == [0.98, 0.98])
        #expect(!(try judgeStep([later], deciding: [1]).failures.isEmpty))
    }

    @Test func theLongTextsOptionsAreOnlyForIt() {
        for option in ["--judge-from", "--first-step"] {
            #expect { try Compare.run([option, "1", "--dir", "/nonexistent", "--model", "/nonexistent"]) } throws: {
                "\($0)".contains("--long")
            }
        }
    }

    @Test func aStartTokenIsThereExactlyOnceWhereTheVocabularyWantsOne() throws {
        try requireStart([1, 5, 6], 1, of: "code")
        try requireStart([5, 6], nil, of: "code")
        for bad in [[5, 6], [1, 1, 5], [1, 5, 1], []] as [[Int32]] {
            #expect(throws: (any Error).self) { try requireStart(bad, 1, of: "code") }
        }
    }

    @Test func theFolderReferenceIsNotTakenForAnotherArchitectureOrVocabulary() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "dendrite-input-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let own = root.appending(path: "reference-x")
        try FileManager.default.createDirectory(at: own, withIntermediateDirectories: true)
        try requireOwnInputs(["tokens.json"], in: own, architecture: "qwen35", vocabulary: 248_320)
        for (architecture, vocabulary) in [("llama", 248_320), ("qwen3", 151_936), ("qwen35", 151_936)] {
            #expect { try requireOwnInputs(["tokens.json"], in: own, architecture: architecture, vocabulary: vocabulary) }
                throws: { "\($0)".contains("tokens.json") }
        }
        try Data().write(to: own.appending(path: "tokens.json"))
        try requireOwnInputs(["tokens.json"], in: own, architecture: "llama", vocabulary: 128_256)
    }

    /// Devstral's prompts are 583 to 596 tokens long, longer than one step.
    @Test func aPromptLongerThanAStepIsReadInStepsAndTheContextHoldsIt() throws {
        let prompt = [Int32](0..<596)
        var steps: [(ids: [Int32], last: Bool)] = []
        let answer = try readPrompt(prompt, maxRows: 512) { ids, last in
            steps.append((ids, last))
            return ids.count
        }
        #expect(steps.map(\.ids.count) == [512, 84])
        #expect(steps.flatMap(\.ids) == prompt)
        #expect(steps.map(\.last) == [false, true])
        #expect(answer == 84)
        #expect(compareContext(prompts: [583, 596], texts: [500, 500]) == 896)
        // What fits in the context there was before keeps it.
        #expect(compareContext(prompts: [40, 290], texts: [500]) == 600)
    }

    @Test func judgingCannotStartSoLateThatTooFewPositionsAreRead() throws {
        #expect(try longReadings(count: 9000, judgeFrom: 8800, firstStep: nil)[2].from == 8800)
        for late in [8801, 8999] {
            #expect { try longReadings(count: 9000, judgeFrom: late, firstStep: nil) } throws: { "\($0)".contains("8800") }
        }
    }

    @Test func aPlainFilesDecidingReadingMustBeOfOneTokenAtATime() throws {
        try requireOneTokenReading(1, in: "code.1.json", architecture: "llama")
        for wrong: Int? in [512, nil] {
            #expect { try requireOneTokenReading(wrong, in: "code.1.json", architecture: "llama") } throws: {
                "\($0)".contains("code.1.json")
            }
        }
        try requireOneTokenReading(nil, in: "code.1.json", architecture: "qwen35")
    }
}
