import Testing
@testable import DendriteModel

/// A model whose scores are what a test says for each place of the text: `row(n)` scores the token that follows the first
/// `n`. Its guesses come from `truth`, the text a reply without guesses wrote, each one right by the chance `rate`.
final class RowsModel: SteppedModel {
    static let vocabulary = 16

    final class Step: ScoredStep {
        let topTokens: [Int32]
        private let table: UnsafeMutableBufferPointer<Float>
        private unowned let model: RowsModel

        init(model: RowsModel, rows: [[Float]]) {
            self.model = model
            table = .allocate(capacity: max(1, rows.count * RowsModel.vocabulary))
            _ = table.initialize(from: rows.flatMap { $0 })
            topTokens = rows.map { row in Int32(row.indices.max { row[$0] < row[$1] } ?? 0) }
        }

        deinit { table.deallocate() }

        func scores(row: Int) -> UnsafeBufferPointer<Float> {
            model.rowsAsked += 1
            let start = row * RowsModel.vocabulary
            return UnsafeBufferPointer(rebasing: table[start..<start + RowsModel.vocabulary])
        }
    }

    let maxRows: Int, contextTokens: Int, maxGuesses: Int
    var canGuess = false
    let row: (Int) -> [Float]
    /// The token at each place of the text, for the drafts.
    var truth: [Int32] = []
    var rate = 1.0
    private(set) var read: [Int32] = []
    var position: Int { read.count }
    /// Every step's tokens and which of its rows were scored.
    private(set) var steps: [(tokens: [Int32], scored: ScoredRows)] = []
    private(set) var resets = 0
    var rowsAsked = 0
    private var drafts = 0

    init(maxRows: Int = 8, contextTokens: Int = 200, maxGuesses: Int = 7, row: @escaping (Int) -> [Float]) {
        self.maxRows = maxRows
        self.contextTokens = contextTokens
        self.maxGuesses = maxGuesses
        self.row = row
    }

    func reset() {
        resets += 1
        read = []
    }

    func step(_ tokens: [Int32], scores: ScoredRows) throws -> Step {
        #expect(!tokens.isEmpty && tokens.count <= maxRows && position + tokens.count <= contextTokens)
        let first = position
        read += tokens
        steps.append((tokens, scores))
        let after: Range<Int> = switch scores {
        case .none: 0..<0
        case .last: position..<position + 1
        case .all: first + 1..<position + 1
        }
        return Step(model: self, rows: after.map(row))
    }

    func keep(_ accepted: Int) throws {
        let rows = try #require(steps.last?.tokens.count)
        #expect(accepted >= 1 && accepted <= rows)
        read.removeLast(rows - accepted)
    }

    func draft(after token: Int32, count: Int) throws -> [Int32] {
        drafts += 1
        return (0..<count).map { i in
            let at = position + 1 + i
            let right = at < truth.count ? truth[at] : 1
            // A different share of each draft is wrong, the same in every run.
            let lot = Double((drafts * 7919 + i * 104_729) % 1000) / 1000
            return lot < rate ? right : (right + 1) % Int32(Self.vocabulary)
        }
    }
}

/// A row on which `token` is far ahead.
func onlyRow(_ token: Int32) -> [Float] {
    (0..<RowsModel.vocabulary).map { $0 == Int(token) ? 100 : 0 }
}

/// Takes the model's best token and notes what it is told.
private struct NotingPicker: RowPicker {
    var picks = 0
    var accepted: [Int32] = []

    mutating func pick(_ step: some ScoredStep, row: Int) throws -> Int32 {
        picks += 1
        return step.topTokens[row]
    }

    mutating func accept(_ token: Int32) { accepted.append(token) }
}

/// Keeps what the loop hands it.
private final class NotingSource: CopySource {
    private(set) var begun: [[Int32]] = []
    private let inner = FixedCopies(match: 3, most: 5)

    func begin(_ prompt: [Int32]) {
        begun.append(prompt)
        inner.begin(prompt)
    }

    func guesses(after text: [Int32], limit: Int) -> [Int32] { inner.guesses(after: text, limit: limit) }
    func record(guessed: Int, kept: Int) {}
}

private let prompt: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

/// The token at each place: the prompt, then tokens that go round 1 to 15.
private func plainToken(_ place: Int) -> Int32 { Int32(place % 15 + 1) }

/// A model that writes `plainToken`, but `end` at that place, and has read the first `read` tokens of the prompt.
private func makeModel(read: Int = 0, end: Int? = nil, maxRows: Int = 4, contextTokens: Int = 200) throws -> RowsModel {
    let model = RowsModel(maxRows: maxRows, contextTokens: contextTokens) { onlyRow($0 == end ? 0 : plainToken($0)) }
    model.truth = (0..<200).map { $0 == end ? 0 : plainToken($0) }
    for token in prompt.prefix(read) { _ = try model.step([token], scores: .none) }
    return model
}

/// How a test's reply is guessed: not, by the model, or by copying.
enum Guesser: CaseIterable {
    case none, one, three, seven, copies
}

struct WritingLoopTests {
    @Test(arguments: [false, true]) func goingOnReadsOnlyWhatIsUnread(scoresEveryStep: Bool) throws {
        let model = try makeModel(read: 1)
        let before = model.steps.count
        var picker = NotingPicker()
        var told: [Int] = []
        let result = try writeTokens(model, sequence: prompt, picker: &picker, endOfText: [0], limit: 2, planner: nil,
                                     copies: nil, scoresEveryStep: scoresEveryStep,
                                     onStep: { told.append($0); return true }, onToken: { _ in true })
        #expect(model.resets == 0)
        let steps = model.steps.dropFirst(before)
        #expect(steps.map(\.tokens) == [[2, 3, 4, 5], [6, 7, 8, 9], [10], [11]])
        let early: ScoredRows = scoresEveryStep ? .last : .none
        #expect(steps.map(\.scored) == [early, early, .last, .last])
        #expect(told == [0, 4, 8])
        #expect(result.readTokens == 9 && result.written == 2 && result.end == .limit)
    }

    @Test(arguments: [false, true]) func aLimitOfZeroOnlyReads(scoresEveryStep: Bool) throws {
        let model = try makeModel()
        var picker = NotingPicker()
        var told: [Int] = []
        let result = try writeTokens(model, sequence: prompt, picker: &picker, endOfText: [0], limit: 0, planner: nil,
                                     copies: nil, scoresEveryStep: scoresEveryStep,
                                     onStep: { told.append($0); return true },
                                     onToken: { _ in Issue.record("nothing is written"); return true })
        #expect(picker.picks == 0)
        #expect(model.position == prompt.count && told == [0, 4, 8])
        let scored: ScoredRows = scoresEveryStep ? .last : .none
        #expect(model.steps.map(\.scored) == [scored, scored, scored])
        #expect(result.end == .limit && result.written == 0 && result.readTokens == 10 && result.writeSeconds == 0)
    }

    @Test(arguments: [(1, 0), (2, 4), (3, 8)]) func aStopBeforeAReadingStepSaysWhatWasRead(step: Int, read: Int) throws {
        let model = try makeModel()
        var picker = NotingPicker()
        var asked = 0
        let result = try writeTokens(model, sequence: prompt, picker: &picker, endOfText: [0], limit: 5, planner: nil,
                                     copies: nil, scoresEveryStep: false,
                                     onStep: { _ in asked += 1; return asked < step }, onToken: { _ in true })
        #expect(result.end == .stopped && result.readTokens == read && result.written == 0)
        #expect(model.position == read && picker.picks == 0)
    }

    /// A guess that was given out counts as kept, also the one the reply was stopped at.
    @Test(arguments: 1...14) func aStopAtARightGuessCountsIt(stop: Int) throws {
        let model = try makeModel()
        model.canGuess = true
        var picker = NotingPicker()
        var written = 0
        /// Of each round, its guesses and how many tokens were written before it.
        var rounds: [(guesses: Int, before: Int)] = []
        let result = try writeTokens(model, sequence: prompt, picker: &picker, endOfText: [0], limit: 40,
                                     planner: GuessPlanner(), copies: nil, scoresEveryStep: false,
                                     onStep: { _ in true },
                                     onToken: { _ in written += 1; return written < stop },
                                     onRound: { rounds.append(($0.count - 1, written)) })
        // Every guess is right, so that a round's guesses are the tokens given out after it began.
        let given = rounds.reduce(0) { $0 + min($1.guesses, written - $1.before) }
        #expect(result.end == .stopped && result.written == stop && result.kept == given)
        if stop == 2 { #expect(result.kept == 1) }
    }

    /// A phrase that stands only in the part read before is copied.
    @Test func aPhraseFromTheReadPartIsCopied() throws {
        let phrase: [Int32] = [7, 3, 11, 5, 13, 2, 9]
        let sequence: [Int32] = [1] + phrase + [4, 6, 8] + phrase.prefix(3)
        let text = sequence + phrase.dropFirst(3)
        let model = RowsModel { onlyRow($0 < text.count ? text[$0] : 0) }
        for token in sequence.dropLast() { _ = try model.step([token], scores: .none) }
        var picker = NotingPicker()
        let source = NotingSource()
        var rounds: [[Int32]] = [], written: [Int32] = []
        let result = try writeTokens(model, sequence: sequence, picker: &picker, endOfText: [0], limit: 20,
                                     planner: nil, copies: source, scoresEveryStep: false, onStep: { _ in true },
                                     onToken: { written.append($0); return true }, onRound: { rounds.append($0) })
        #expect(source.begun == [sequence])
        #expect(written == Array(phrase.dropFirst(3)) && result.end == .endOfText)
        #expect(result.kept > 0 && rounds.contains { $0.count > 1 })
    }

    /// Whatever ends a reply, and whether it began with nothing read or partway, the model has read all of the text, or
    /// all but the last written token, and the picker has been told of every written token.
    @Test(arguments: Guesser.allCases, [0, 0.6, 1.0])
    func theModelHasReadAllOrAllButTheLast(guesser: Guesser, rate: Double) throws {
        for read in [0, 6] {
            for size in 1..<20 {
                try check(guesser, rate: rate, end: .limit, size: size) { try makeModel(read: read) }
                try check(guesser, rate: rate, end: .stopped, size: size) { try makeModel(read: read) }
                try check(guesser, rate: rate, end: .endOfText, size: size) {
                    try makeModel(read: read, end: prompt.count + size)
                }
                // The context holds `size` tokens more than the prompt, and one more is picked from the last scores.
                try check(guesser, rate: rate, end: .contextFull, size: size) {
                    try makeModel(read: read, contextTokens: prompt.count + size)
                }
            }
        }
    }

    private func check(_ guesser: Guesser, rate: Double, end: WriteStatistics.End, size: Int,
                       model make: () throws -> RowsModel) throws {
        let model = try make()
        let readBefore = model.position
        model.rate = rate
        var planner: GuessPlanner?
        var copies: (any CopySource)?
        switch guesser {
        case .none: break
        case .one: planner = GuessPlanner(fixed: 1)
        case .three: planner = GuessPlanner(fixed: 3)
        case .seven: planner = GuessPlanner(fixed: 7)
        case .copies: copies = FixedCopies(match: 1, most: 7)
        }
        model.canGuess = planner != nil
        var picker = NotingPicker()
        var written: [Int32] = []
        let result = try writeTokens(model, sequence: prompt, picker: &picker, endOfText: [0],
                                     limit: end == .limit ? size : 100, planner: planner, copies: copies,
                                     scoresEveryStep: false, onStep: { _ in true },
                                     onToken: { written.append($0); return !(end == .stopped && written.count == size) })
        let count = end == .contextFull ? size + 1 : size
        let label: Comment = "\(guesser), rate \(rate), \(end), \(size), \(readBefore) read"
        #expect(result.readTokens == prompt.count - readBefore && model.resets == 0, label)
        // From these sizes on there is room for a round with a guess. A copy needs a token seen before as well, and
        // the sixth written token is the first.
        switch guesser {
        case .none: #expect(result.guessed == 0, label)
        case .one, .three, .seven: if size >= 3 { #expect(result.guessed > 0, label) }
        case .copies: if size >= 8 { #expect(result.guessed > 0, label) }
        }
        #expect(result.end == end && result.written == count, label)
        #expect(written == (0..<count).map { plainToken(prompt.count + $0) } && picker.accepted == written, label)
        #expect(result.kept <= result.guessed, label)
        // An end token is picked from the scores after the last written token, so that one has been read.
        #expect(model.position == prompt.count + count - (end == .endOfText ? 0 : 1), label)
        #expect(model.read == Array((prompt + written).prefix(model.position)), label)
    }

    /// The time the caller says it spent is no part of a round's cost.
    @Test func theCallersOwnTimeIsNotCountedIntoARound() throws {
        let model = try makeModel()
        model.canGuess = true
        var picker = NotingPicker()
        var time = SuspendingClock().now
        var waited = Duration.zero
        var costs: [Double] = []
        _ = try writeTokens(model, sequence: prompt, picker: &picker, endOfText: [0], limit: 12,
                            planner: GuessPlanner(fixed: 3), copies: nil, scoresEveryStep: false,
                            onStep: { _ in true },
                            onToken: { _ in
                                time += .seconds(1)
                                waited += .seconds(1)
                                return true
                            },
                            now: { time += .milliseconds(1); return time }, listened: { waited },
                            onTime: { costs.append($0.ms) })
        #expect(!costs.isEmpty && costs.allSatisfy { $0 < 10 })
    }
}
