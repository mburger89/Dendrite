import Foundation
import Testing
@testable import dendrite_check

/// Input that would give a NaN, a trap or a made-up figure is refused.
@Suite struct AcceptanceTests {
    private func file(_ text: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-check-test-\(UUID().uuidString)")
        try text.write(to: url, atomically: true, encoding: .utf8)
        return url
    }

    private func line(_ right: [Int], lists: [String: [Int]] = [:]) throws -> String {
        let result = Acceptance(kind: "code", promptTokens: 1, written: right.count, ended: true, depth: 8, right: right, lists: lists)
        return String(decoding: try JSONEncoder().encode(result), as: UTF8.self)
    }

    private func summarize(_ lines: [String], sizes: [String: Int] = [:], costs: Costs? = nil) throws {
        let url = try file(lines.joined(separator: "\n"))
        defer { try? FileManager.default.removeItem(at: url) }
        try summarizeAcceptance(url, sizes: sizes, costs: costs)
    }

    @Test func aListMissingFromSomeResultsIsAnError() throws {
        let lines = [try line([1, 0], lists: ["order-4": [1, 0]]), try line([1, 0])]
        #expect(throws: CheckError.self) { try summarize(lines) }
    }

    @Test func anEmptyListFileIsAnError() throws {
        let empty = try file("\n"), two = try file("3\n5\n")
        defer { for url in [empty, two] { try? FileManager.default.removeItem(at: url) } }
        #expect(throws: CheckError.self) { try tokenList("corpus", empty) }
        #expect(try tokenList("corpus", two) == [3, 5])
    }

    @Test func aTextShorterThanTheDepthIsAnError() throws {
        // A prompt of 10 tokens and 8 written: one position, the prompt's last token.
        #expect(try draftPositions("code", promptTokens: 10, tokens: 18, depth: 8) == 9..<10)
        #expect(throws: CheckError.self) { try draftPositions("code", promptTokens: 10, tokens: 17, depth: 8) }
        #expect(throws: CheckError.self) { try draftPositions("code", promptTokens: 10, tokens: 12, depth: 8) }
    }

    @Test func aTextWithNoPositionsIsAnError() throws {
        let lines = [try line([1, 0]), try line([])]
        #expect(throws: CheckError.self) { try summarize(lines) }
    }

    /// Costs need the size of a list's table; guessing the whole vocabulary would pass for a measurement.
    @Test func aListWithoutAUsableSizeIsAnErrorForCosts() throws {
        let costs = Costs(checks: [100, 130], guess: 9, output: 7, vocabulary: 100)
        for name in ["corpus", "order-0", "order-200"] {
            let lines = [try line([1, 0], lists: [name: [1, 0]])]
            #expect(throws: CheckError.self) { try summarize(lines, costs: costs) }
            try summarize(lines)
        }
        let lines = [try line([1, 0], lists: ["corpus": [1, 0]])]
        try summarize(lines, sizes: ["corpus": 25], costs: costs)
    }
}
