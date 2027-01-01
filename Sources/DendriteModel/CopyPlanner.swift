/// Where a round's copies come from: `CopyPlanner` here, or llama.cpp's methods in the speed comparison.
public protocol CopySource: AnyObject {
    /// A new reply: forgets the last one's text.
    func begin(_ prompt: [Int32])
    /// Up to `limit` guesses for what follows `text`: the prompt and every token written, the last one included, which
    /// the model has not read. Within a reply the text only grows, though not at every call by one token.
    func guesses(after text: [Int32], limit: Int) -> [Int32]
    /// After a round with guesses: how many there were, and how many were right. Not called for a round that ended the
    /// reply at a right guess, which never tried the rest.
    func record(guessed: Int, kept: Int)
}

/// Whether a reply may guess that it repeats earlier text, of the prompt or of itself, for a model without a guessing
/// layer. A round then checks many tokens in one step. The text is the same either way, except where two tokens are
/// nearly tied, as with `Guessing`; but no time is measured, so a seed gives the same text from run to run.
public enum Copying: Sendable, Equatable {
    case off
    /// Where to copy from and how much follows the text and how right the copies have been (see `CopyPlanner`). What a
    /// model that copies by default does (`LanguageModel.copiesByDefault`).
    case planned
    /// The same match and at most the same number of guesses (not rows) in every round, for measuring.
    case fixed(match: Int, most: Int)

    /// A source for this kind of copying; nil for `off`.
    public func source() -> (any CopySource)? {
        switch self {
        case .off: nil
        case .planned: CopyPlanner()
        case .fixed(let match, let most): FixedCopies(match: match, most: most)
        }
    }

    /// `source`, for what a caller asked for: throws for numbers that make no sense.
    func checkedSource() throws -> (any CopySource)? {
        if case .fixed(let match, let most) = self, match < 1 || most < 0 {
            throw ModelError.badSettings("copying needs a match of 1 or more and 0 or more guesses, not \(match) and \(most)")
        }
        return source()
    }
}

/// Parts of `planned` copying left out or cut short, for the measurements that show what each one earns.
package struct CopyTrial: Sendable, Equatable {
    /// How far from the last copy's end a place is looked for: the planner's own 16, or 0 for not at all.
    package let near: Int
    /// The most rows of a round, which is the last token and the guesses after it: the planner's own 64, or 16, with
    /// which even a match of 32 asks for 15 guesses.
    package let rows: Int

    package init(near: Int, rows: Int) throws {
        guard [0, CopyPlanner.near].contains(near), [CopyPlanner.usual + 1, CopyPlanner.long + 1].contains(rows) else {
            throw ModelError.badSettings("a trial of copying looks 0 or \(CopyPlanner.near) tokens near the last copy, "
                + "with rounds of \(CopyPlanner.usual + 1) or \(CopyPlanner.long + 1) rows, not \(near) and \(rows)")
        }
        (self.near, self.rows) = (near, rows)
    }

    /// A planner of its own with these values.
    package func source() -> any CopySource { CopyPlanner(near: near, long: rows - 1) }
}

/// Decides where a round's copy starts and how long it is. The rounds depend on the text and on how many guesses were
/// right, never on time, so a seed repeats.
///
/// A round of 16 rows costs little more than one of one row, so a copy is tried early, from a match of two tokens. What
/// keeps the wrong ones few:
/// - **The longest match** among the latest places where the last two tokens stood comes first, the later of equals. A
///   match of 32 is a long unchanged stretch, which earns a round of 64 rows.
/// - **Near the last copy:** a reply that repeats a text with a word changed goes on a jump further, which follows from
///   where the last right copy ended: there the last token alone is enough, and beats a match of two elsewhere.
/// - **Credit:** every round with guesses costs one and every right guess pays three, as a wrong round of 16 rows costs
///   about a third of a token. Without credit only a match of four or more is tried: so a text that keeps matching and
///   going on otherwise, as a story may, stops paying for it.
///
/// The window, the doubtful match and the three credit numbers are not sharp: values some way off stay within about 2 %.
final class CopyPlanner: CopySource {
    /// The length of the runs the index is kept for.
    static let shortest = 2
    /// Without credit, the shortest match that is still copied.
    static let doubtful = 4
    /// How far a match is followed back; one of this length asks for a long round.
    static let compared = 32
    /// After the end of the last right copy, the places looked at for a match shorter than `nearBelow`.
    static let near = 16
    static let nearBelow = 3
    /// The guesses of a round: with the last token they fill 16 rows, or 64.
    static let usual = 15
    static let long = 63
    static let startCredit = 3
    static let mostCredit = 12
    /// What a right guess pays; a round with guesses costs one.
    static let worth = 3

    /// The values of a `CopyTrial`, else the constants above.
    private let near, long: Int
    private(set) var credit = startCredit
    /// The place just after the last right token that was copied; nil before the first.
    private(set) var home: Int?
    /// The place the last guesses were copied from.
    private var source = 0
    /// The places and tokens the last call of `guesses` looked at, which a test bounds.
    private(set) var looks = 0
    private var finder = CopyFinder(shortest: shortest)

    init(near: Int = CopyPlanner.near, long: Int = CopyPlanner.long) {
        self.near = near
        self.long = long
    }

    /// Also forgets what was learnt: a reply does not depend on the ones before it.
    func begin(_ prompt: [Int32]) {
        finder = CopyFinder(shortest: Self.shortest)
        for token in prompt { finder.append(token) }
        credit = Self.startCredit
        home = nil
        source = 0
    }

    func guesses(after text: [Int32], limit: Int) -> [Int32] {
        for token in text.dropFirst(finder.tokens.count) { finder.append(token) }
        let count = finder.tokens.count
        looks = 0
        guard count >= Self.shortest, limit > 0 else { return [] }
        var (length, end) = finder.longestMatch(atMost: Self.compared, looks: &looks) ?? (0, 0)
        if credit == 0, length < Self.doubtful { return [] }
        if length < Self.nearBelow, let home, let place = placeNear(home) { (length, end) = (1, place) }
        guard length > 0 else { return [] }
        source = end
        return finder.copy(from: end, limit: min(limit, length == Self.compared ? long : Self.usual))
    }

    /// The first place from `home` on, at most `near` tokens further, after a token like the text's last one. The last
    /// one itself is not looked at.
    private func placeNear(_ home: Int) -> Int? {
        let tokens = finder.tokens
        guard let last = tokens.last else { return nil }
        for index in stride(from: home, to: min(home + near, tokens.count - 1), by: 1) {
            looks += 1
            if tokens[index] == last { return index + 1 }
        }
        return nil
    }

    func record(guessed: Int, kept: Int) {
        guard guessed > 0 else { return }
        credit = min(Self.mostCredit, max(0, credit + Self.worth * kept - 1))
        // A wrong try does not lose the old place.
        if kept > 0 { home = source + kept }
    }
}

/// `Copying.fixed`: the latest place where the last `match` tokens stand, whatever was right before.
final class FixedCopies: CopySource {
    /// The index is kept for runs of this length, or of the match where that is shorter.
    private static let indexed = 3

    private let match, most: Int
    private var finder: CopyFinder

    init(match: Int, most: Int) {
        (self.match, self.most) = (match, most)
        finder = CopyFinder(shortest: min(Self.indexed, match))
    }

    func begin(_ prompt: [Int32]) {
        finder = CopyFinder(shortest: min(Self.indexed, match))
        for token in prompt { finder.append(token) }
    }

    func guesses(after text: [Int32], limit: Int) -> [Int32] {
        for token in text.dropFirst(finder.tokens.count) { finder.append(token) }
        return finder.guesses(match: match, limit: min(limit, most))
    }

    func record(guessed: Int, kept: Int) {}
}
