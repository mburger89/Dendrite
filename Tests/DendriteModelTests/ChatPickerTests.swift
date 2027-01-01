import Testing
@testable import DendriteModel

/// Allows what `rule` says for the number of tokens written so far; nil is a filter that is not active.
private final class RuleFilter: RowFilter {
    private let rule: (Int) -> Set<Int32>?
    private(set) var accepted: [Int32] = []
    private(set) var asked = 0
    private(set) var masks = 0

    init(_ rule: @escaping (Int) -> Set<Int32>?) { self.rule = rule }

    var isActive: Bool { rule(accepted.count) != nil }

    func allows(_ token: Int32) -> Bool {
        asked += 1
        return rule(accepted.count)?.contains(token) ?? true
    }

    func mask(_ scores: UnsafeMutableBufferPointer<Float>) {
        masks += 1
        guard let allowed = rule(accepted.count) else { return }
        for token in scores.indices where !allowed.contains(Int32(token)) { scores[token] = -.infinity }
    }

    func accept(_ token: Int32) { accepted.append(token) }
}

/// A row with these scores, and nothing to pick beside them.
private func row(_ scores: [Int: Float]) -> [Float] {
    (0..<RowsModel.vocabulary).map { scores[$0] ?? -.infinity }
}

/// Where the reply begins in the text.
private let start = 5

/// One reply made by `ChatPicker`, on rows given by the number of the reply's token.
private struct Reply {
    var temperature: Float = 0
    var seed: UInt64 = 1
    var penalty: Float = 0
    var window = 64
    var ignoresEnd = false
    var limit = 1
    /// The text before the reply: `start` tokens.
    var sequence: [Int32] = [15, 15, 15, 15, 15]
    var endOfText: Set<Int32> = [0]
    /// What the model drafts from; else the reply's own text, as it would be without guesses.
    var draftedFrom: [Int32]?
    var row: (Int) -> [Float]

    /// The written tokens, how it ended and with which token. With `guesses` over 0 the model guesses, right by the
    /// chance `rate`, and has to have done so.
    func write(_ filter: RuleFilter? = nil, guesses: Int = 0, rate: Double = 1, seen: Seen? = nil)
        throws -> (tokens: [Int32], result: LoopResult, rowsAsked: Int, ender: Int32?) {
        let model = RowsModel { self.row($0 - start) }
        model.canGuess = guesses > 0
        model.rate = rate
        if guesses > 0 {
            var plain = self
            plain.limit = limit + 8
            // A reply that fails has no text to draft from; the run below fails the same way.
            model.truth = sequence + (draftedFrom ?? (try? plain.write(filter?.copy()).tokens) ?? [])
        }
        var picker = try ChatPicker(settings: SamplerSettings(temperature: temperature, seed: seed),
                                    presencePenalty: penalty, penaltyWindow: window, ignoresEnd: ignoresEnd,
                                    endOfText: endOfText, filter: filter, sequence: sequence)
        var tokens: [Int32] = []
        var ender: Int32?
        let result = try writeTokens(model, sequence: sequence, picker: &picker, endOfText: endOfText, limit: limit,
                                     planner: guesses > 0 ? GuessPlanner(fixed: guesses) : nil, copies: nil,
                                     scoresEveryStep: false, onStep: { _ in true },
                                     onToken: { tokens.append($0); return true }, onEnd: { ender = $0 },
                                     onRound: { seen?.rounds.append($0) })
        #expect(model.read == Array((sequence + tokens).prefix(model.position)))
        if guesses > 0 { #expect(result.guessed > 0) }
        return (tokens, result, model.rowsAsked, ender)
    }
}

extension RuleFilter {
    /// The same rule, with nothing accepted yet.
    func copy() -> RuleFilter { RuleFilter(rule) }
}

/// The rounds of a reply, also of one that fails.
private final class Seen {
    var rounds: [[Int32]] = []
}

/// The token that fills a reply up to the pick a case is about.
private let filler: Int32 = 4

/// How a case is run. The case is the pick after `lead` written tokens: the first pick without a lead, and with one a
/// later pick, which with guesses falls on a row within a guessed step.
private struct Way: Sendable {
    let temperature: Float
    let guesses, lead: Int

    var fillers: [Int32] { [Int32](repeating: filler, count: lead) }

    /// Rows that write the fillers, and then `scores` at every place.
    func rows(then scores: [Float]) -> (Int) -> [Float] {
        { [lead] place in place < lead ? row([Int(filler): 1]) : scores }
    }

    /// A filter that allows everything until the fillers are written, and then `allowed`.
    func filter(_ allowed: Set<Int32>) -> RuleFilter {
        RuleFilter { [lead] written in written < lead ? nil : allowed }
    }
}

private let everyCase: [Way] = [Float(0), 0.8].flatMap {
    [Way(temperature: $0, guesses: 0, lead: 0), Way(temperature: $0, guesses: 0, lead: 3),
     Way(temperature: $0, guesses: 3, lead: 3)]
}

/// Temperature 0 and 0.8, without guesses and with them.
private let everyWay: [(Float, Int)] = [(0, 0), (0, 3), (0.8, 0), (0.8, 3)]

/// Far enough apart that a temperature of 0.8 takes the best token too.
private func apart(_ temperature: Float) -> Float { temperature == 0 ? 1 : 100 }

struct ChatPickerTests {
    /// A = 10.5 is refused and not in the window, B = 10 is in it, C = 9.5: the penalty, worked in after the refusal,
    /// puts C before B.
    @Test(arguments: everyCase) private func thePenaltyIsWorkedInAfterARefusal(way: Way) throws {
        let scale = apart(way.temperature)
        var reply = Reply(row: way.rows(then: row([1: 10.5 * scale, 2: 10 * scale, 3: 9.5 * scale])))
        (reply.temperature, reply.penalty, reply.sequence) = (way.temperature, scale, [15, 15, 15, 15, 2])
        (reply.limit, reply.draftedFrom) = (way.lead + 1, way.fillers)
        let filter = way.filter([2, 3])
        #expect(try reply.write(filter, guesses: way.guesses).tokens == way.fillers + [3])
        #expect(filter.masks == 1)
    }

    /// A = 10 is in the window, B = 9.5 and C = 8.5 are not. The penalty puts B first, which is refused; of A and C
    /// then A still leads, which it would not if the penalty were taken from it again.
    @Test(arguments: everyCase) private func thePenaltyGoesIntoARowOnce(way: Way) throws {
        let scale = apart(way.temperature)
        var reply = Reply(row: way.rows(then: row([1: 10 * scale, 2: 9.5 * scale, 3: 8.5 * scale])))
        (reply.temperature, reply.penalty, reply.sequence) = (way.temperature, scale, [15, 15, 15, 15, 1])
        (reply.limit, reply.draftedFrom) = (way.lead + 1, way.fillers)
        let filter = way.filter([1, 3])
        #expect(try reply.write(filter, guesses: way.guesses).tokens == way.fillers + [1])
        #expect(filter.masks == 1)
    }

    /// Token 1 is best by less than the penalty. It is lowered when it is among the last `window` tokens of the text,
    /// written ones included: the last three of the sequence and the lead are in it.
    @Test(arguments: everyCase) private func theWindowIsTheTailOfTheText(way: Way) throws {
        let scale = apart(way.temperature)
        var reply = Reply(row: way.rows(then: row([1: 10 * scale, 2: 9.5 * scale])))
        (reply.temperature, reply.penalty, reply.window) = (way.temperature, scale, way.lead + 3)
        (reply.limit, reply.draftedFrom) = (way.lead + 1, way.fillers)
        reply.sequence = [15, 15, 1, 15, 15]
        #expect(try reply.write(guesses: way.guesses).tokens == way.fillers + [2])
        reply.sequence = [15, 1, 15, 15, 15]  // It has just left the window.
        #expect(try reply.write(guesses: way.guesses).tokens == way.fillers + [1])
        reply.sequence = [15, 15, 15, 15, 1]
        reply.window = 0
        #expect(try reply.write(guesses: way.guesses).tokens == way.fillers + [1])
    }

    @Test(arguments: everyCase) private func aTokenTwiceInTheWindowIsLoweredOnce(way: Way) throws {
        let scale = apart(way.temperature)
        var reply = Reply(row: way.rows(then: row([1: 10 * scale, 2: 8.5 * scale])))
        (reply.temperature, reply.penalty, reply.sequence) = (way.temperature, scale, [1, 15, 1, 15, 15])
        (reply.limit, reply.draftedFrom) = (way.lead + 1, way.fillers)
        #expect(try reply.write(guesses: way.guesses).tokens == way.fillers + [1])
    }

    /// With a window of one, the token written last is the one that is lowered.
    @Test(arguments: everyWay) func writtenTokensComeIntoTheWindowAndLeaveIt(temperature: Float, guesses: Int) throws {
        let scale = apart(temperature)
        var reply = Reply { _ in row([1: 10 * scale, 2: 9.5 * scale]) }
        (reply.temperature, reply.penalty, reply.window, reply.limit) = (temperature, scale, 1, 8)
        #expect(try reply.write(guesses: guesses).tokens == [1, 2, 1, 2, 1, 2, 1, 2])
    }

    @Test(arguments: [0, 3]) func nothingInTheWayLeavesTheScoresAlone(guesses: Int) throws {
        var reply = Reply { onlyRow(Int32($0 % 3 + 1)) }
        reply.limit = 10
        #expect(try reply.write(guesses: guesses).rowsAsked == 0)
        #expect(try reply.write(RuleFilter { _ in nil }, guesses: guesses).rowsAsked == 0)
        // A penalty or a ban that the best token is not touched by leaves them too.
        (reply.penalty, reply.window, reply.ignoresEnd) = (1, 2, true)
        #expect(try reply.write(guesses: guesses).rowsAsked == 0)
    }

    @Test(arguments: everyWay) func theFilterIsMaskedOnlyAfterARefusal(temperature: Float, guesses: Int) throws {
        var reply = Reply { onlyRow(Int32($0 % 3 + 1)) }
        (reply.temperature, reply.limit) = (temperature, 9)
        let willing = RuleFilter { _ in [1, 2, 3] }
        #expect(try reply.write(willing, guesses: guesses).tokens == [1, 2, 3, 1, 2, 3, 1, 2, 3])
        #expect(willing.masks == 0 && willing.asked > 0)
        let asleep = RuleFilter { _ in nil }
        let tokens = try reply.write(asleep, guesses: guesses).tokens
        #expect(asleep.asked == 0 && asleep.masks == 0 && asleep.accepted == tokens)
    }

    /// Guesses that are thrown away and the token that ends the reply are never accepted.
    @Test(arguments: [0, 3, 7], [0, 0.5, 1.0]) func eachWrittenTokenIsAcceptedOnce(guesses: Int, rate: Double) throws {
        for temperature: Float in [0, 0.8] {
            var reply = Reply { onlyRow($0 == 12 ? 0 : Int32($0 % 5 + 1)) }
            (reply.temperature, reply.limit) = (temperature, 30)
            let filter = RuleFilter { _ in [0, 1, 2, 3, 4, 5] }
            let written = try reply.write(filter, guesses: guesses, rate: rate)
            #expect(written.tokens == (0..<12).map { Int32($0 % 5 + 1) } && written.result.end == .endOfText)
            #expect(filter.accepted == written.tokens)
        }
    }

    /// The first token comes before the round; the round's guesses are tokens 1 to 5. The filter wakes when the third of
    /// them is accepted, and the fourth row has to obey it: three guesses of that round are kept, and one of the next.
    @Test(arguments: [Float(0), 0.8]) func aFilterThatWakesAmongGuessesBindsTheNextRow(temperature: Float) throws {
        var reply = Reply { row([$0 % 8 + 1: 1000, 12: 500]) }
        (reply.temperature, reply.limit) = (temperature, 7)
        // All five guesses are what would follow without the filter.
        reply.draftedFrom = [1, 2, 3, 4, 5, 6, 7]
        for guesses in [0, 5] {
            let filter = RuleFilter { $0 == 4 ? [12] : nil }
            let written = try reply.write(filter, guesses: guesses)
            #expect(written.tokens == [1, 2, 3, 4, 12, 6, 7])
            if guesses > 0 { #expect(written.result.guessed == 6 && written.result.kept == 4) }
        }
    }

    @Test(arguments: everyWay) func aBannedEndIsPassedOver(temperature: Float, guesses: Int) throws {
        var reply = Reply { _ in row([0: 1000, 1: 500]) }
        (reply.temperature, reply.ignoresEnd, reply.limit) = (temperature, true, 6)
        #expect(try reply.write(guesses: guesses).tokens == [1, 1, 1, 1, 1, 1])
    }

    /// Two ends are banned, 0 and 6, and 1 scores more than either.
    @Test(arguments: everyCase) private func aFilterThatAllowsOnlyTheEndEndsTheReply(way: Way) throws {
        var reply = Reply(row: way.rows(then: row([0: 500, 1: 1000, 6: 800])))
        (reply.temperature, reply.ignoresEnd, reply.endOfText) = (way.temperature, true, [0, 6])
        reply.limit = way.lead + 3
        // The filter allows one of the two ends: that one comes back, though the other scores more. Of two allowed ends
        // the better one comes back. The draft has the end too, so that it is also a right guess.
        for (allowed, end) in [([0], 0), ([0, 6], 6)] as [(Set<Int32>, Int32)] {
            reply.draftedFrom = way.fillers + [end]
            let written = try reply.write(way.filter(allowed), guesses: way.guesses)
            #expect(written.tokens == way.fillers && written.result.end == .endOfText && written.ender == end)
        }
        // With something beside the end the reply goes on.
        reply.draftedFrom = way.fillers
        let more = try reply.write(way.filter([0, 1]), guesses: way.guesses)
        #expect(more.tokens == way.fillers + [1, 1, 1] && more.result.end == .limit)
        let seen = Seen()
        #expect(throws: PickError.nothingLeft) {
            try reply.write(way.filter([9]), guesses: way.guesses, seen: seen)
        }
        // It failed in a step with three guesses.
        if way.guesses > 0 { #expect(seen.rounds.last?.count == 4) }
    }

    @Test(arguments: everyCase) private func theEndsComeBackWhereTheBanLeavesNothing(way: Way) throws {
        var reply = Reply(row: way.rows(then: row([0: 500])))
        (reply.temperature, reply.ignoresEnd) = (way.temperature, true)
        (reply.limit, reply.draftedFrom) = (way.lead + 3, way.fillers + [0])
        for filter in [nil, RuleFilter { _ in nil }] {
            let written = try reply.write(filter, guesses: way.guesses)
            #expect(written.tokens == way.fillers && written.result.end == .endOfText && written.ender == 0)
        }
    }

    /// A score that is no number is the model's fault, also where the ban or the mask would cover it.
    @Test(arguments: [Float(0), 0.8]) func aScoreThatIsNoNumberIsNeverNothingLeft(temperature: Float) throws {
        var banned = Reply { _ in row([0: .nan, 1: 5]) }
        (banned.temperature, banned.ignoresEnd, banned.penalty, banned.sequence) = (temperature, true, 1, [1, 1, 1, 1, 0])
        #expect(throws: SamplerError.badScores) { try banned.write(RuleFilter { _ in [9] }) }
        var masked = Reply { _ in row([1: 10, 2: .nan]) }
        masked.temperature = temperature
        #expect(throws: SamplerError.badScores) { try masked.write(RuleFilter { _ in [9] }) }
    }

    /// The same seed writes the same text whatever is guessed, with a penalty, a ban and a filter at work.
    @Test(arguments: [1, 3, 7], [0, 0.5, 1.0]) func aSeedWritesTheSameWithGuesses(guesses: Int, rate: Double) throws {
        for seed in 0..<8 as Range<UInt64> {
            var reply = Reply { place in
                (0..<RowsModel.vocabulary).map { Float((place * 31 + $0 * 17) % 23) / 8 }
            }
            (reply.temperature, reply.seed, reply.penalty, reply.window) = (0.8, seed, 0.7, 6)
            (reply.ignoresEnd, reply.limit) = (true, 40)
            let rule = { (count: Int) -> Set<Int32>? in count % 5 < 2 ? nil : [0, 1, 2, 3, 5, 8, 11, 13] }
            let plain = try reply.write(RuleFilter(rule)).tokens
            #expect(plain.count == 40)
            let guessed = try reply.write(RuleFilter(rule), guesses: guesses, rate: rate)
            #expect(guessed.tokens == plain, "seed \(seed)")
            if rate == 1 { #expect(guessed.result.kept > 0) }
        }
    }

    @Test(arguments: [-1, Float.nan, Float.infinity])
    func aPenaltyThatMakesNoSenseIsRefused(penalty: Float) {
        #expect(throws: PickError.badPenalty) {
            _ = try ChatPicker(settings: SamplerSettings(), presencePenalty: penalty, penaltyWindow: 4,
                               ignoresEnd: false, endOfText: [0], filter: nil, sequence: [1])
        }
    }

    @Test(arguments: [-1, Int.min, 0]) func aWindowUnderZeroCountsAsZero(window: Int) throws {
        _ = try ChatPicker(settings: SamplerSettings(), presencePenalty: 1, penaltyWindow: window,
                           ignoresEnd: false, endOfText: [0], filter: nil, sequence: [1])
    }
}
