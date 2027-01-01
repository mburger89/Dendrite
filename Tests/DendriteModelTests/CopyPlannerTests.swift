import Testing
@testable import DendriteModel

/// A reply to one prompt as the writing loop drives the planner: the text grows, and each time it is asked for guesses.
private struct Reply {
    let planner: CopyPlanner
    private var text: [Int32]

    init(_ prompt: [Int32], planner: CopyPlanner = CopyPlanner()) {
        self.planner = planner
        text = prompt
        planner.begin(prompt)
    }

    /// The guesses after `added` has joined the text.
    mutating func ask(_ added: [Int32] = [], limit: Int = 63) -> [Int32] {
        text += added
        return planner.guesses(after: text, limit: limit)
    }

    /// Asks, and records that so many of the guesses were right.
    @discardableResult
    mutating func round(_ added: [Int32], kept: Int) -> [Int32] {
        let guesses = ask(added)
        planner.record(guessed: guesses.count, kept: kept)
        return guesses
    }
}

private func span(_ tokens: ClosedRange<Int32>) -> [Int32] { Array(tokens) }

/// 1 to 30, then a 99 that is nowhere else.
private let shortText = span(1...30) + [99]
/// 100 to 199, then a 1 that is nowhere else.
private let longText = span(100...199) + [1]
/// Three places where 1 2 goes on in three ways.
private let threeWays: [Int32] = [1, 2, 3, 90, 1, 2, 4, 91, 1, 2, 5, 92]

/// The rule with the numbers its reference gives: a search for the longest earlier match, a look near the last copy, and
/// credit for the guesses that were right.
struct CopyPlannerTests {
    @Test func oneRepeatedTokenIsNeededAndTheLimitHolds() {
        var reply = Reply([1, 2, 3])
        #expect(reply.ask() == [])
        #expect(reply.ask([1]) == [])
        let again = Array([[Int32]](repeating: [3, 1, 2], count: 5).joined())
        #expect(reply.ask([2]) == again)
        #expect(reply.ask(limit: 2) == [3, 1])
        #expect(reply.ask(limit: 0) == [])
    }

    @Test func theLongestMatchComesBeforeTheLatest() {
        var reply = Reply([1, 2, 3, 10, 20, 9, 2, 3, 30, 40, 8, 1, 2, 3])
        #expect(reply.ask(limit: 4) == [10, 20, 9, 2])
    }

    @Test func ofEqualMatchesTheLaterPlaceWins() {
        var reply = Reply([1, 2, 10, 11, 5, 1, 2, 20, 21, 6, 1, 2])
        #expect(reply.ask(limit: 3) == [20, 21, 6])
    }

    @Test func oneTokenRepeatedIsCopiedFromThreeOn() {
        var two = Reply([7, 7])
        #expect(two.ask() == [])
        for count in [3, 4] {
            var reply = Reply([Int32](repeating: 7, count: count))
            #expect(reply.ask() == [Int32](repeating: 7, count: 15))
        }
    }

    @Test func aCopyThatReachesTheEndGoesOnIntoItself() {
        var reply = Reply([1, 2, 3, 1, 2])
        #expect(reply.ask() == Array([[Int32]](repeating: [3, 1, 2], count: 5).joined()))
    }

    /// After a changed word the copy goes on near where the last one was right, from one token alone.
    @Test func aChangedWordIsPassedNearTheLastCopy() {
        var reply = Reply(shortText)
        #expect(reply.round([5, 6], kept: 3) == span(7...21))
        #expect(reply.planner.credit == 11 && reply.planner.home == 9)
        #expect(reply.ask([7, 8, 9, 50]) == [])
        #expect(reply.ask([11]) == span(12...26))
    }

    @Test func theLookNearTheLastCopyReachesSixteenTokens() {
        var reply = Reply(shortText)
        reply.round([5, 6], kept: 3)
        let expected: [Int32] = span(26...30) + [99, 5, 6, 7, 8, 9, 50, 25, 26, 27]
        #expect(reply.ask([7, 8, 9, 50, 25]) == expected)
        var beyond = Reply(shortText)
        beyond.round([5, 6], kept: 3)
        #expect(beyond.ask([7, 8, 9, 50, 26]) == [])
    }

    @Test func theFirstPlaceInTheWindowIsTaken() {
        var reply = Reply([1, 2, 3, 4, 5, 6, 7, 8, 5, 9, 99])
        #expect(reply.round([1, 2], kept: 2).count == 15)
        #expect(reply.planner.credit == 8 && reply.planner.home == 4)
        #expect(reply.ask([3, 4, 50, 5], limit: 3) == [6, 7, 8])
    }

    @Test func wrongRoundsUseUpTheCredit() {
        var reply = Reply(threeWays)
        for (added, credit) in [([1, 2], 2), ([6, 1, 2], 1), ([7, 1, 2], 0)] as [([Int32], Int)] {
            #expect(reply.round(added, kept: 0).count == 15)
            #expect(reply.planner.credit == credit)
        }
        #expect(reply.ask([8, 1, 2]) == [])
    }

    @Test func fourMatchedTokensStillCountWithoutCredit() {
        var reply = Reply(shortText)
        for added in [[5, 6], [60, 5, 6], [61, 5, 6]] as [[Int32]] { reply.round(added, kept: 0) }
        #expect(reply.planner.credit == 0)
        #expect(reply.ask([62, 5, 6]) == [])
        #expect(reply.ask([7]) == [])
        #expect(reply.round([8], kept: 1) == span(9...23))
        #expect(reply.planner.credit == 2 && reply.planner.home == 9)
        let guesses = reply.ask([9, 63, 5, 6])
        #expect(guesses.count == 15 && Array(guesses.prefix(7)) == [7, 8, 9, 63, 5, 6, 7])
    }

    @Test func aMatchOfThirtyTwoAsksForSixtyThree() {
        var reply = Reply(longText)
        #expect(reply.ask(span(100...130)) == span(131...145))
        #expect(reply.round([131], kept: 15) == span(132...194))
        #expect(reply.planner.credit == 12 && reply.planner.home == 47)
    }

    @Test func theCreditHasACap() {
        var reply = Reply(longText)
        #expect(reply.round([100, 101], kept: 15) == span(102...116))
        #expect(reply.planner.credit == 12 && reply.planner.home == 17)
    }

    @Test func wholeRepliesInDryRounds() throws {
        func rounds(_ prompt: [Int32], _ given: [Int32]) throws -> [[Int]] {
            try dryRounds(prompt: prompt, given: given, copies: CopyPlanner()).map { [$0.guesses, $0.kept] }
        }
        let changed: [Int32] = span(1...11) + [70] + span(13...19) + [71] + span(21...30)
        #expect(try rounds(shortText, changed) == [[0, 0], [15, 9], [0, 0], [15, 6], [0, 0], [8, 8]])
        #expect(try rounds([5, 6, 7], [Int32](repeating: 8, count: 40)) == [[0, 0], [0, 0], [15, 15], [15, 15], [4, 4]])
        #expect(try rounds(shortText, span(200...239)) == [[Int]](repeating: [0, 0], count: 39))
        #expect(try rounds(longText, span(100...199)) == [[0, 0], [15, 15], [15, 15], [63, 63], [1, 1]])
    }

    @Test func aNewReplyForgetsTheCreditAndThePlace() {
        var reply = Reply(threeWays)
        for added in [[1, 2], [6, 1, 2], [7, 1, 2]] as [[Int32]] { reply.round(added, kept: 0) }
        #expect(reply.ask([8, 1, 2]) == [])
        var next = Reply(threeWays, planner: reply.planner)
        #expect(next.ask([1, 2]).count == 15)
        #expect(next.planner.credit == 3 && next.planner.home == nil)
        // Where the first reply's last right copy ended, and its text, are the first reply's alone.
        var first = Reply(shortText)
        first.round([5, 6], kept: 3)
        #expect(first.planner.home == 9)
        var second = Reply([1, 2, 3], planner: first.planner)
        #expect(second.ask() == [])
        #expect(second.planner.home == nil)
    }

    /// The pair 0 1 is everywhere and every match is short: a search stops after 8 places of at most 32 tokens each, and
    /// the look near the last copy after 16, however long the text is. Counted, not timed, so that no busy machine matters.
    @Test func aPairThatIsEverywhereDoesNotMakeASearchLong() {
        let planner = CopyPlanner()
        planner.begin([])
        var text: [Int32] = []
        var most = 0
        for i in 0..<3_000 {
            text.append(i % 3 == 2 ? Int32(i) : Int32(i % 3))
            let count = planner.guesses(after: text, limit: 63).count
            most = max(most, planner.looks)
            // A right guess sets the place that is looked near.
            planner.record(guessed: count, kept: 1)
        }
        #expect(most > 16 && most <= 280, "\(most)")
    }
}

/// The parts of the rule that the speed measurements leave out or cut short.
struct CopyTrialTests {
    @Test func withoutTheLookNearTheLastCopyOneTokenIsNotEnough() throws {
        for (near, count) in [(16, 15), (0, 0)] {
            var reply = Reply(shortText, planner: try #require(CopyTrial(near: near, rows: 64).source() as? CopyPlanner))
            reply.round([5, 6], kept: 3)
            #expect(reply.ask([7, 8, 9, 50, 25]).count == count, "\(near)")
        }
    }

    @Test(arguments: [(16, 15), (64, 63)]) func aLongMatchFillsNoMoreRowsThanAsked(rows: Int, count: Int) throws {
        var reply = Reply(longText, planner: try #require(CopyTrial(near: 16, rows: rows).source() as? CopyPlanner))
        #expect(reply.ask(span(100...131)).count == count)
    }

    @Test(arguments: [(8, 64), (-1, 64), (32, 64), (16, 32), (16, 8), (16, 63), (16, 128)])
    func otherValuesAreRefusedByNamingTheAllowedOnes(near: Int, rows: Int) {
        let error = #expect(throws: ModelError.self) { _ = try CopyTrial(near: near, rows: rows) }
        let said = String(describing: error)
        #expect(said.contains("0 or 16") && said.contains("16 or 64"), "\(said)")
    }
}

struct CopyingSourceTests {
    @Test func offHasNoSourceAndEveryCallGivesANewOne() {
        #expect(Copying.off.source() == nil)
        #expect(Copying.planned.source() is CopyPlanner)
        let first = Copying.planned.source(), second = Copying.planned.source()
        #expect(first !== second)
    }

    /// The same match and number in every round, whatever was right.
    @Test func fixedValuesStay() throws {
        let source = try #require(Copying.fixed(match: 2, most: 40).source())
        let text: [Int32] = (0..<300).map { Int32($0 % 100) }
        source.begin(text)
        for kept in [0, 0, 0, 0, 0, 0, 40] {
            #expect(source.guesses(after: text, limit: 100).count == 40)
            source.record(guessed: 40, kept: kept)
        }
        #expect(source.guesses(after: text, limit: 7).count == 7)
    }

    @Test func whatWasAskedForGivesItsSource() throws {
        #expect(try Copying.planned.checkedSource() is CopyPlanner)
        #expect(try Copying.fixed(match: 6, most: 15).checkedSource() != nil)
        #expect(try Copying.off.checkedSource() == nil)
    }

    @Test(arguments: [(0, 15), (6, -1)]) func numbersThatMakeNoSenseAreRefused(match: Int, most: Int) {
        #expect(throws: ModelError.self) {
            _ = try Copying.fixed(match: match, most: most).checkedSource()
        }
    }
}
