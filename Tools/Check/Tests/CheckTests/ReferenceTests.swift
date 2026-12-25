import Foundation
import Testing
@testable import dendrite_check

@Suite struct ReferenceTests {
    @Test func bestTokensComeInOrderAndTheLowerIdWinsATie() throws {
        let scores: [Float] = [1, 5, 3, 5, -2, 4]
        let top = try scores.withUnsafeBufferPointer { try bestTokens($0, count: 4) }
        #expect(top.map(\.id) == [1, 3, 5, 2])
        #expect(top.map(\.score) == [5, 5, 4, 3])
    }

    @Test func logProbabilityIsOfTheNamedToken() {
        // Two equal scores far above the third: each has half.
        let scores: [Float] = [100, 100, -100]
        let value = scores.withUnsafeBufferPointer { logProbability($0, of: 1) }
        #expect(abs(value - log(0.5)) < 1e-6)
    }

    @Test func aDifferenceIsMeasuredInBothReadings() throws {
        let first = Reading(top: [[.init(id: 7, score: 10), .init(id: 8, score: 9.995)], [.init(id: 1, score: 20), .init(id: 2, score: 10)]],
                            logProbabilities: [-1, -2])
        let second = Reading(top: [[.init(id: 8, score: 10), .init(id: 7, score: 9.999)], [.init(id: 1, score: 20.002), .init(id: 2, score: 10)]],
                             logProbabilities: [-1, -2.5])
        let result = try compareReadings(first, second)
        #expect(result.positions == 2)
        #expect(result.differences.map(\.position) == [0])
        // 10 - 9.995 over 10.
        #expect(abs((result.differences[0].gap ?? -1) - 0.0005) < 1e-6)
        // In the second reading: 10 - 9.999 over 10.
        #expect(abs((result.differences[0].otherGap ?? -1) - 0.0001) < 1e-6)
        #expect(isNearTie(result.differences[0].gap))
        // Token 8 at the first position: 10 - 9.995 over 10.
        #expect(abs(result.largestScoreDifference - 0.0005) < 1e-6)
        #expect(abs(result.meanLogProbability - -1.5) < 1e-9)
        #expect(abs(result.otherMeanLogProbability - -1.75) < 1e-9)
    }

    @Test func logProbabilityOfUnequalScores() {
        // softmax of ln 1, ln 2, ln 5 is 1/8, 2/8, 5/8.
        let scores: [Float] = [0, Float(log(2.0)), Float(log(5.0))]
        let values = scores.withUnsafeBufferPointer { buffer in (0..<3).map { logProbability(buffer, of: $0) } }
        for (value, share) in zip(values, [0.125, 0.25, 0.625]) { #expect(abs(value - log(share)) < 1e-6) }
    }

    @Test func aPickTheOtherReadingDoesNotListHasAnUnknownGapAndIsNoNearTie() throws {
        // Token 9 is not listed by the first reading, though its last listed score is within 1e-3 of its best.
        let first = Reading(top: [[.init(id: 7, score: 10), .init(id: 8, score: 9.9999)]], logProbabilities: [])
        let second = Reading(top: [[.init(id: 9, score: 10), .init(id: 7, score: 9)]], logProbabilities: [])
        let difference = try #require(try compareReadings(first, second).differences.first)
        #expect(difference.gap == nil)
        #expect(!isNearTie(difference.gap))
        #expect(abs((difference.otherGap ?? -1) - 0.1) < 1e-6)
        #expect(!isNearTie(difference.otherGap))
    }

    @Test func readingsOfDifferentLengthsAreRefused() {
        let row = [Scored(id: 1, score: 1)]
        let two = Reading(top: [row, row], logProbabilities: [-1])
        #expect(throws: CheckError.self) { try compareReadings(two, Reading(top: [row], logProbabilities: [-1])) }
        #expect(throws: CheckError.self) { try compareReadings(two, Reading(top: [row, row], logProbabilities: [])) }
        #expect(throws: CheckError.self) { try compareReadings(two, Reading(top: [row, []], logProbabilities: [-1])) }
    }

    @Test func theLogProbabilityAfterAPositionIsOfTheNextToken() throws {
        var rows = ReadingRows(tokens: [0, 2, 1])
        for (position, scores) in [[Float(0), 1, 3], [0, 4, 1], [9, 0, 0]].enumerated() {
            try scores.withUnsafeBufferPointer { try rows.add(position, $0) }
        }
        #expect(rows.top.count == 3)
        #expect(rows.top[0] == [2, 3, 1, 1, 0, 0])
        let expected = [3 - log(exp(0.0) + exp(1) + exp(3)), 4 - log(exp(0.0) + exp(4) + exp(1))]
        #expect(rows.logProbabilities.count == 2)
        for (value, wanted) in zip(rows.logProbabilities, expected) { #expect(abs(Double(value) - wanted) < 1e-6) }
    }

    @Test func aScoreThatIsNotANumberIsRefused() {
        let scores: [Float] = [1, .nan, 2]
        #expect(throws: CheckError.self) { try scores.withUnsafeBufferPointer { try bestTokens($0, count: 2) } }
        // Also behind the last listed score, where the search for the best skips.
        let late: [Float] = [5, 4, .nan]
        #expect(throws: CheckError.self) { try late.withUnsafeBufferPointer { try bestTokens($0, count: 2) } }
        var rows = ReadingRows(tokens: [0, 1])
        #expect(throws: CheckError.self) { try scores.withUnsafeBufferPointer { try rows.add(0, $0) } }
    }

    @Test func partsAreCheckedBeforeAnythingIsLoaded() throws {
        #expect(try parseParts(["512", "1", "greedy"]) == [.text(perDecode: 512), .text(perDecode: 1), .greedy])
        for bad in [["0"], ["-8"], ["512", "0"], ["all"], []] {
            #expect(throws: CheckError.self) { try parseParts(bad) }
        }
        #expect(try parseTexts(nil) == textNames)
        #expect(try parseTexts("data,code") == ["data", "code"])
        #expect(try parseTexts("long") == ["long"])
        #expect(throws: CheckError.self) { try parseTexts("poem") }
    }

    @Test func aCutThatDoesNotReadBackIsRefused() throws {
        // One token to a letter, except that a final "b" reads as two.
        func tokenize(_ text: String) -> [Int32] {
            text.utf8.map(Int32.init) + (text.hasSuffix("b") ? [0] : [])
        }
        func piece(_ token: Int32) -> [UInt8] { [UInt8(token)] }
        let kept = try cutText("t", "aaaa", to: 4, tokenize: tokenize, piece: piece)
        #expect(kept.text == nil)
        #expect(kept.tokens.count == 4)
        let cut = try cutText("t", "aaaaaa", to: 4, tokenize: tokenize, piece: piece)
        #expect(cut.text == "aaaa")
        #expect(cut.tokens.count == 4)
        #expect(throws: CheckError.self) { try cutText("t", "aaabaa", to: 4, tokenize: tokenize, piece: piece) }
        #expect(throws: CheckError.self) { try cutText("t", "aa", to: 4, tokenize: tokenize, piece: piece) }
    }

    @Test func theSummaryRefusesFilesThatDoNotBelongTogether() throws {
        let fixtures = URL(fileURLWithPath: #filePath).appendingPathComponent("../../../../../Tests/Fixtures/reference").standardizedFileURL
        /// The summary of a copy of the committed files, with one of them changed.
        func summary(changing name: String, _ change: (inout ReadingFile) -> Void) throws {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent("reference-\(UUID().uuidString)")
            try FileManager.default.copyItem(at: fixtures, to: directory)
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent(name)
            var file = try JSONDecoder().decode(ReadingFile.self, from: Data(contentsOf: url))
            change(&file)
            try JSONEncoder().encode(file).write(to: url)
            try referenceSummary(directory: directory)
        }
        try summary(changing: "data.1.json") { _ in }
        #expect(throws: CheckError.self) { try summary(changing: "data.1.json") { _ = $0.logProbabilities.removeLast() } }
        #expect(throws: CheckError.self) { try summary(changing: "data.1.json") { _ = $0.top.removeLast() } }
        // Both readings of one text cut alike must not pass either.
        #expect(throws: CheckError.self) { try summary(changing: "code.512.json") { _ = $0.top.removeLast() } }
        #expect(throws: CheckError.self) { try summary(changing: "data.1.json") { $0.how.microBatch = 256 } }
        #expect(throws: CheckError.self) { try summary(changing: "data.1.json") { $0.how.tokensPerDecode = 8 } }
        #expect(throws: CheckError.self) {
            try summary(changing: "data.1.json") { $0.how.model = ModelInfo(bytes: 1, fileType: "0") }
        }
    }
}
