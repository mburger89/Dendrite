import DendriteMetal
import DendriteSpeed
import DendriteTestSupport
import Foundation
import Testing
@testable import dendrite_proof

/// The judging of `chat-check`, without a model.
struct ChatCheckTests {
    /// Scores of five tokens: 1 is the best, 2 a near tie with it, 3 not.
    private let scores: [Float] = [1, 10, 9.995, 9, -.infinity]

    @Test func equalTextsPartNowhereAndNoRowIsAskedFor() throws {
        var asked = 0
        let found = try judgeReplies(own: [4, 5, 6], reference: [4, 5, 6]) { _ in
            asked += 1
            return scores
        }
        #expect(found.isEmpty)
        #expect(asked == 0)
    }

    @Test func aNearTieIsOneAndJudgingGoesOn() throws {
        var rows: [Int] = []
        let found = try judgeReplies(own: [7, 2, 8, 1], reference: [7, 1, 8, 2]) {
            rows.append($0)
            return scores
        }
        #expect(rows == [1, 3])
        #expect(found.map(\.position) == [1, 3])
        let allTies = found.allSatisfy { $0.isNearTie }
        #expect(allTies)
        #expect(found.first?.own == 2 && found.first?.reference == 1)
        #expect(abs((found.first?.gap ?? 0) - 5e-4) < 1e-6)
    }

    @Test func aDifferenceThatIsNoTieEndsTheJudging() throws {
        let found = try judgeReplies(own: [3, 2], reference: [1, 1]) { _ in scores }
        #expect(found.map(\.position) == [0])
        #expect(found.first?.isNearTie == false)
        #expect(abs((found.first?.gap ?? 0) - 0.1) < 1e-6)
    }

    /// A tie is between two tokens near the best: two that are near each other but not near the best are not one.
    @Test func bothTokensHaveToBeNearTheBest() throws {
        let found = try judgeReplies(own: [2], reference: [3]) { _ in scores }
        #expect(found.first?.isNearTie == false)
    }

    @Test func theLimitItselfIsANearTie() {
        #expect(Parting(position: 0, own: 1, reference: 2, gap: 1e-3).isNearTie)
        #expect(!Parting(position: 0, own: 1, reference: 2, gap: 1.0001e-3).isNearTie)
    }

    @Test func aMaskedTokenIsNoTie() throws {
        let found = try judgeReplies(own: [4], reference: [1]) { _ in scores }
        #expect(found.first?.isNearTie == false)
    }

    @Test func textsOfDifferentLengthsPartWhereTheShorterEnds() throws {
        let shorter = try judgeReplies(own: [1, 2], reference: [1, 2, 3]) { _ in scores }
        #expect(shorter == [Parting(position: 2, own: nil, reference: 3, gap: .infinity)])
        let longer = try judgeReplies(own: [1, 2, 3], reference: [1, 2]) { _ in scores }
        #expect(longer == [Parting(position: 2, own: 3, reference: nil, gap: .infinity)])
        #expect(longer.first?.isNearTie == false)
    }

    @Test func aRowWithoutTheTokenOrWithoutABestIsAnError() {
        #expect(throws: ProofFailure.self) { try judgeReplies(own: [9], reference: [1]) { _ in scores } }
        #expect(throws: ProofFailure.self) { try judgeReplies(own: [1], reference: [2]) { _ in [] } }
        #expect(throws: ProofFailure.self) { try judgeReplies(own: [0], reference: [1]) { _ in [.nan, 1] } }
    }

    @Test func theFollowingFilterKeepsTheModelsPickAndWritesTheKnownOne() {
        let filter = FollowingFilter([1, 2])
        #expect(filter.isActive)
        // The model picks as the reference does, then another.
        #expect(filter.allows(1))
        filter.accept(1)
        #expect(!filter.allows(4))
        var row: [Float] = [0, 1, 2, 3, 4]
        row.withUnsafeMutableBufferPointer { filter.mask($0) }
        let masked: [Float] = [-.infinity, -.infinity, 2, -.infinity, -.infinity]
        #expect(row == masked)
        // Asked again at the same place, what it wanted first stays.
        #expect(filter.allows(2))
        filter.accept(2)
        #expect(filter.own == [1, 4])
    }

    @Test func theRowKeeperKeepsTheWholeRowOnce() {
        let keeper = RowKeeper()
        #expect(keeper.isActive)
        #expect(!keeper.allows(1))
        var row: [Float] = [3, 1, 2]
        row.withUnsafeMutableBufferPointer { keeper.mask($0) }
        #expect(keeper.scores == [3, 1, 2])
        #expect(row == [3, 1, 2])
        #expect(!keeper.isActive)
    }

    @Test func theEstimateHasToBeWithinATenthOfWhatIsHeld() {
        #expect(isWithin(0.10, 110, of: 100))
        #expect(isWithin(0.10, 90, of: 100))
        #expect(!isWithin(0.10, 111, of: 100))
        #expect(!isWithin(0.10, 89, of: 100))
        #expect(!isWithin(0.10, 0, of: 0))
    }

    @Test func theMedianOfFiveAndOfFour() {
        #expect(median([5, 1, 4, 2, 3]) == 3)
        #expect(median([4, 1, 2, 3]) == 2.5)
    }

    @Test func theControlZeroesOneLayersPartOfEveryRow() throws {
        var rows: [UInt8] = Array(repeating: 7, count: 12)
        try zeroFirstLayer(of: &rows, rowBytes: 6, layers: 3)
        #expect(rows == [0, 0, 7, 7, 7, 7, 0, 0, 7, 7, 7, 7])
        #expect(throws: ProofFailure.self) { try zeroFirstLayer(of: &rows, rowBytes: 6, layers: 4) }
        #expect(throws: ProofFailure.self) { try zeroFirstLayer(of: &rows, rowBytes: 6, layers: 0) }
    }

    @Test(arguments: ChatFormat.allCases)
    func theChatIsARequestAToolsResultAndAFurtherRequest(format: ChatFormat) {
        let notes = madeUpNotes(0..<3)
        let messages = chatMessages(format, notes: notes)
        #expect(messages.count == 3)
        guard messages.count == 3 else { return }
        #expect(messages[0].contains(notes))
        let end = switch format {
        case .qwen35, .qwen3, .qwen25: "<|im_end|>"
        case .llama31: "<|eot_id|>"
        case .mistral: "</s>"
        }
        #expect(messages[1].hasPrefix(end) && messages[2].hasPrefix(end))
        #expect(!messages[0].hasPrefix(end))
        let reply = switch format {
        case .qwen35, .qwen3: "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        case .qwen25: "<|im_start|>assistant\n"
        case .llama31: "<|start_header_id|>assistant<|end_header_id|>\n\n"
        case .mistral: "[/INST]"
        }
        #expect(messages[0].hasSuffix(reply) && messages[2].hasSuffix(reply))
        #expect(messages[1].contains("Larch"))
    }

    @Test func theNotesAreMadeUpLinesThatDiffer() {
        let lines = madeUpNotes(0..<20).split(separator: "\n")
        #expect(lines.count == 20)
        #expect(Set(lines).count == 20)
    }

    @Test func eachPartHasItsContextsAndItsChoices() throws {
        let same = try ChatCheckRequest(["--part", "same"])
        #expect(same.part == .same && same.contexts == [4096] && same.ways == [.one, .checkpoint, .saved])
        #expect(try ChatCheckRequest(["--part", "same", "--ways", "c,a"]).ways == [.saved, .one])
        #expect(try ChatCheckRequest(["--part", "same", "--control"]).ways == [.control])
        #expect(try ChatCheckRequest(["--part", "size"]).contexts == [2000, 16000])
        #expect(try ChatCheckRequest(["--part", "size", "--context", "3000"]).contexts == [3000])
        let time = try ChatCheckRequest(["--part", "time"])
        #expect(time.contexts == [16384] && time.runs == 5 && time.measures == ChatCheckRequest.Measure.allCases)
        let some = try ChatCheckRequest(["--part", "time", "--measure", "copy,check", "--runs", "3"])
        #expect(some.measures == [.copy, .check] && some.runs == 3)
    }

    @Test(arguments: [
        [], ["--part", "all"], ["--part", "same", "--context", "0"], ["--part", "same", "--context", "many"],
        ["--part", "same", "--ways", "d"], ["--part", "same", "--ways", ""], ["--part", "same", "--ways", "a,a"],
        ["--part", "same", "--ways", "control"], ["--part", "same", "--ways", "a", "--control"],
        ["--part", "size", "--control"], ["--part", "size", "--ways", "a"], ["--part", "same", "--measure", "copy"],
        ["--part", "time", "--measure", "all"], ["--part", "time", "--runs", "0"], ["--part", "size", "--runs", "2"],
    ])
    func aRequestThatMeansNothingIsRefused(arguments: [String]) {
        #expect(throws: ProofFailure.self) { try ChatCheckRequest(arguments) }
    }
}

private let chatRuns = (try? GPU())?.hasAccelerators == true

/// The command itself on the tiny models, whose weights are random: every token depends on all before it.
@Suite(.serialized, .enabled(if: chatRuns))
struct ChatCheckRunTests {
    enum Tiny: CaseIterable { case plain, running, guessing }

    private func file(_ kind: Tiny) throws -> URL {
        switch kind {
        case .plain: try TinyLlama(.qwen3).withVocabulary().write()
        case .running: try TinyModel(seed: 5, guessing: false).withVocabulary().write()
        case .guessing: try TinyModel(seed: 6, guessing: true).withVocabulary().write()
        }
    }

    private func run(_ kind: Tiny, _ arguments: [String]) throws {
        let url = try file(kind)
        defer { try? FileManager.default.removeItem(at: url) }
        try ChatCheck.run(arguments + ["--model", url.path])
    }

    @Test(arguments: Tiny.allCases)
    func everyWayOfWritingHoldsToAFreshRead(kind: Tiny) throws {
        try run(kind, ["--part", "same"])
    }

    @Test(arguments: Tiny.allCases)
    func theControlFails(kind: Tiny) throws {
        let failure = #expect(throws: ProofFailure.self) { try run(kind, ["--part", "same", "--control"]) }
        #expect(failure?.description.hasPrefix("FAILED") == true)
    }

    /// The times of a tiny model mean nothing: this is to see that every measurement runs.
    @Test(arguments: Tiny.allCases)
    func everyMeasurementRuns(kind: Tiny) throws {
        try run(kind, ["--part", "time", "--context", "4000", "--runs", "2"])
    }
}
