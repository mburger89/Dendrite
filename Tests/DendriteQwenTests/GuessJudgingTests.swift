import Foundation
import Testing
@testable import dendrite_proof

/// Judging our guesses against llama.cpp's, on made-up chains; the last test reads the committed file. No GPU, no model.
@Suite struct GuessJudgingTests {
    /// Two positions, four guesses each. The guesses are 10, 11, 12, 13 and 20, 21, 22, 23; every gap is wide.
    private static func reference(gap: Double = 5, first: Int = 10) -> GuessReference {
        let guesses = [[first, 11, 12, 13], [20, 21, 22, 23]]
        return GuessReference(depth: 4, texts: [GuessReferenceText(
            name: "code", positions: [0, 8], guesses: guesses, second: guesses.map { $0.map { $0 + 100 } },
            best: Array(repeating: Array(repeating: 20, count: 4), count: 2),
            gap: Array(repeating: Array(repeating: gap, count: 4), count: 2))])
    }

    private static func ours(_ first: [Int32], _ second: [Int32]) -> [OurGuess] {
        [OurGuess(text: "code", position: 0, guesses: first), OurGuess(text: "code", position: 8, guesses: second)]
    }

    @Test func equalGuessesPass() throws {
        let judged = try judgeGuesses(Self.ours([10, 11, 12, 13], [20, 21, 22, 23]), against: Self.reference())
        #expect(judged.all.compared == 8)
        #expect(judged.all.equal == 8)
        #expect(judged.all.differences.isEmpty)
        #expect(judged.passed)
    }

    @Test func anEmptyListDoesNotPass() throws {
        let judged = try judgeGuesses([], against: Self.reference())
        #expect(judged.all.compared == 0)
        #expect(judged.all.missing == [0, 8])
        #expect(!judged.passed)
    }

    @Test func aMissingPositionDoesNotPass() throws {
        let judged = try judgeGuesses([OurGuess(text: "code", position: 0, guesses: [10, 11, 12, 13])], against: Self.reference())
        #expect(judged.all.equal == 4)
        #expect(judged.all.missing == [8])
        #expect(!judged.passed)
    }

    @Test func aShorterChainIsComparedAsFarAsItGoesAndDoesNotPass() throws {
        let judged = try judgeGuesses(Self.ours([10, 11], [20, 21, 22, 23]), against: Self.reference())
        #expect(judged.all.compared == 6)
        #expect(judged.all.equal == 6)
        #expect(judged.all.short == [0])
        #expect(!judged.passed)
    }

    @Test func aDifferenceAtDepthOneEndsItsChain() throws {
        let judged = try judgeGuesses(Self.ours([99, 11, 12, 13], [20, 21, 22, 23]), against: Self.reference())
        // The differing guess and the four of the other chain; the three after it had other inputs.
        #expect(judged.all.compared == 5)
        #expect(judged.all.equal == 4)
        let difference = try #require(judged.all.differences.first)
        #expect(difference.position == 0)
        #expect(difference.depth == 1)
        #expect(difference.ours == 99)
        #expect(difference.theirs == 10)
        #expect(difference.second == 110)
        #expect(difference.gap == 5)
        #expect(difference.best == 20)
        #expect(!difference.isNearTie)
        #expect(!judged.passed)
    }

    @Test func aDifferenceAtDepthFourCountsAllBeforeIt() throws {
        let judged = try judgeGuesses(Self.ours([10, 11, 12, 13], [20, 21, 22, 99]), against: Self.reference())
        #expect(judged.all.compared == 8)
        #expect(judged.all.equal == 7)
        #expect(judged.all.differences.map(\.depth) == [4])
        #expect(judged.all.differences.map(\.position) == [8])
    }

    @Test func aNearTieIsUnderAThousandthOfTheBestScore() throws {
        // The best score is 20, so the limit is a gap of 0.02.
        let ours = Self.ours([110, 11, 12, 13], [20, 21, 22, 23])
        #expect(try judgeGuesses(ours, against: Self.reference(gap: 0.019)).all.differences.map(\.isNearTie) == [true])
        #expect(try judgeGuesses(ours, against: Self.reference(gap: 0.021)).all.differences.map(\.isNearTie) == [false])
    }

    /// The reference holds no score of a third token, so nothing shows that it was close.
    @Test func aThirdTokenAtANearTiePositionIsNoNearTie() throws {
        // One wrong guess in a hundred, so only the difference itself can fail the judging.
        let positions = Array(0..<100)
        let reference = GuessReference(depth: 1, texts: [GuessReferenceText(
            name: "code", positions: positions, guesses: Array(repeating: [1], count: 100),
            second: Array(repeating: [2], count: 100), best: Array(repeating: [20], count: 100),
            gap: Array(repeating: [0], count: 100))])
        let judged = try judgeGuesses(positions.map { OurGuess(text: "code", position: $0, guesses: [$0 == 0 ? 99 : 1]) },
                                      against: reference)
        #expect(judged.all.differences.map(\.isNearTie) == [false])
        #expect(!judged.passed)
    }

    @Test func nearTiesPassOnlyWithNinetyNineInAHundredEqual() throws {
        func judged(wrong: Int) throws -> GuessJudgement {
            let positions = Array(0..<100)
            let chains = Array(repeating: [1], count: 100)
            let reference = GuessReference(depth: 1, texts: [GuessReferenceText(
                name: "code", positions: positions, guesses: chains, second: Array(repeating: [2], count: 100),
                best: Array(repeating: [20], count: 100), gap: Array(repeating: [0], count: 100))])
            return try judgeGuesses(positions.map { OurGuess(text: "code", position: $0, guesses: [$0 < wrong ? 2 : 1]) },
                                    against: reference)
        }
        #expect(try judged(wrong: 1).passed)
        #expect(try !judged(wrong: 2).passed)
    }

    @Test func eachTextIsCountedAndAllOfThem() throws {
        let text = Self.reference().texts[0]
        var other = text
        other.name = "data"
        let ours = Self.ours([10, 11, 12, 13], [20, 21, 22, 23]) + [OurGuess(text: "data", position: 0, guesses: [99])]
        let judged = try judgeGuesses(ours, against: GuessReference(depth: 4, texts: [text, other]))
        #expect(judged.texts.map(\.compared) == [8, 1])
        #expect(judged.texts.map(\.equal) == [8, 0])
        #expect(judged.all.compared == 9)
        #expect(judged.lines.contains { $0.contains("data position 0, depth 1") })
    }

    @Test func guessesThatFitNothingInTheReferenceAreRefused() {
        let reference = Self.reference()
        #expect(throws: ProofFailure.self) { try judgeGuesses([OurGuess(text: "code", position: 1, guesses: [1])], against: reference) }
        #expect(throws: ProofFailure.self) { try judgeGuesses([OurGuess(text: "data", position: 0, guesses: [1])], against: reference) }
        #expect(throws: ProofFailure.self) {
            try judgeGuesses([OurGuess(text: "code", position: 0, guesses: [10]), OurGuess(text: "code", position: 0, guesses: [10])],
                             against: reference)
        }
        #expect(throws: ProofFailure.self) {
            try judgeGuesses([OurGuess(text: "code", position: 0, guesses: [10, 11, 12, 13, 14])], against: reference)
        }
    }

    @Test func aFileWithChainsOfTheWrongLengthIsRefused() {
        let json = #"{"depth":2,"texts":[{"name":"code","positions":[0],"guesses":[[1]],"second":[[2,3]],"best":[[1,1]],"gap":[[1,1]]}]}"#
        #expect(throws: ProofFailure.self) { try GuessReference.decode(Data(json.utf8)) }
    }

    /// As many lists in all as there should be, but one too many in one field and one too few in another.
    @Test func aFileWithUnevenListsIsRefused() {
        let json = #"{"depth":1,"texts":[{"name":"code","positions":[0,1],"guesses":[[1],[1],[1]],"second":[[2]],"best":[[1],[1]],"gap":[[1],[1]]}]}"#
        #expect(throws: ProofFailure.self) { try GuessReference.decode(Data(json.utf8)) }
    }

    @Test func theCommittedFileHoldsTheFourTextsAtEveryPosition() throws {
        let folder = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Fixtures/reference")
        let reference = try GuessReference.decode(Data(contentsOf: folder.appendingPathComponent("guesses.json")))
        #expect(reference.depth == 4)
        #expect(reference.texts.map(\.name) == ["code", "english", "german", "data"])
        // 500 tokens each: 0, 1, every 8th from 8, and the last.
        let positions = [0, 1] + stride(from: 8, to: 500, by: 8) + [499]
        for text in reference.texts { #expect(text.positions == positions) }
        // Its own guesses, handed back as ours, are all equal.
        let ours = reference.texts.flatMap { text in
            zip(text.positions, text.guesses).map { OurGuess(text: text.name, position: $0, guesses: $1.map(Int32.init)) }
        }
        let judged = try judgeGuesses(ours, against: reference)
        #expect(judged.all.compared == 4 * positions.count * 4)
        #expect(judged.passed)
    }

    private static let decides = "against guesses.1.json, llama.cpp reading one token at a time (this decides):"
    private static let reported = "against guesses.json, llama.cpp reading many tokens at once (reported only):"
    private static let right = ours([10, 11, 12, 13], [20, 21, 22, 23])

    private struct Unreadable: Error {}

    /// The file made one token at a time, whose first guess of the first chain is `first`.
    private static func single(first: Int = 10) -> GuessReference {
        var file = reference(first: first)
        file.rows = 1
        file.model = GuessModel(bytes: 1, fileType: "15")
        return file
    }

    private static func many(first: Int = 10) -> GuessReference {
        var file = reference(first: first)
        file.model = GuessModel(bytes: 1, fileType: "15")
        return file
    }

    /// Where a folder has llama.cpp's guesses made one token at a time, they are its exact reading and decide; the others
    /// are reported after them.
    @Test func theFileMadeOneTokenAtATimeDecides() throws {
        let files = try GuessFiles(many: .success(Self.many(first: 99)), single: .success(Self.single()))
        let judged = try files.judge(Self.right)
        #expect(judged.passed)
        #expect(judged.lines.first == Self.decides)
        #expect(judged.lines.contains(Self.reported))
        #expect(judged.lines.contains { $0.hasPrefix("FAILED: ") }, "the reported file's failures are still told")
        // And the other way round: what only guesses.json holds does not pass.
        #expect(try !files.judge(Self.ours([99, 11, 12, 13], [20, 21, 22, 23])).passed)
    }

    @Test func withoutASecondFileTheFirstDecidesAndTheLinesAreAsBefore() throws {
        let files = try GuessFiles(many: .success(Self.reference()), single: nil)
        let judged = try files.judge(Self.right)
        #expect(judged.passed)
        #expect(judged.lines == (try judgeGuesses(Self.right, against: Self.reference())).lines)
    }

    /// guesses.json decides nothing beside the other, so a bad one must not keep the judgement from being told.
    @Test func aBadReportedFileIsALine() throws {
        var short = Self.many()
        short = GuessReference(depth: 4, model: short.model, texts: [GuessReferenceText(
            name: "data", positions: [0], guesses: [[1, 2, 3, 4]], second: [[1, 2, 3, 4]], best: [[1, 1, 1, 1]],
            gap: [[1, 1, 1, 1]])])
        for bad: Result<GuessReference, any Error>? in [.failure(Unreadable()), .success(Self.single()), .success(short), nil] {
            let judged = try GuessFiles(many: bad, single: .success(Self.single())).judge(Self.right)
            #expect(judged.passed)
            #expect(judged.lines.first == Self.decides)
            #expect(judged.lines.contains("passed"))
            #expect(judged.lines.last?.hasPrefix("guesses.json not judged: ") == true)
        }
    }

    @Test func aBadDecidingFileIsAnError() {
        var otherModel = Self.single()
        otherModel.model = GuessModel(bytes: 2, fileType: "15")
        let text = Self.reference().texts[0]
        var oneDeep = GuessReference(depth: 1, texts: [GuessReferenceText(
            name: text.name, positions: [0], guesses: [[10]], second: [[110]], best: [[20]], gap: [[5]])])
        oneDeep.rows = 1
        oneDeep.model = Self.single().model
        for bad: Result<GuessReference, any Error> in [.failure(Unreadable()), .success(Self.many()),
                                                        .success(otherModel), .success(oneDeep)] {
            #expect(throws: (any Error).self) { try GuessFiles(many: .success(Self.many()), single: bad) }
        }
    }

    /// Alone, guesses.json is the file made as before: one made one token at a time under its name is not it.
    @Test func aFileMadeOneTokenAtATimeUnderTheOtherNameIsRefused() {
        #expect(throws: (any Error).self) { try GuessFiles(many: .success(Self.single()), single: nil) }
        #expect(throws: (any Error).self) { try GuessFiles(many: nil, single: nil) }
    }
}
