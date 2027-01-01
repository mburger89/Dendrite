/// Finds where the text's last tokens stood before, and so what followed them there.
///
/// For each run of `shortest` tokens the index keeps where it stood last, and for each place where the same run stood
/// before that. Appending costs the same however long the text is, and a search looks at a few places only.
struct CopyFinder {
    /// The most places one search looks at, the latest first: a run that is everywhere must not make a search slow.
    static let places = 8

    /// The length the index is kept for, and the shortest match that can be asked for.
    let shortest: Int
    private(set) var tokens: [Int32] = []
    /// By a run's key, the length of the text where it last ended.
    private var latest: [UInt64: Int] = [:]
    /// For the run that ends with each token, the length of the text where it ended before; 0 for nowhere.
    private var before: [Int] = []

    init(shortest: Int) {
        self.shortest = max(1, shortest)
    }

    mutating func append(_ token: Int32) {
        tokens.append(token)
        guard tokens.count >= shortest else {
            before.append(0)
            return
        }
        // Two runs may share a key, by rare chance: the search compares the tokens, and only loses a look.
        var key: UInt64 = 0
        var index = tokens.count - shortest
        while index < tokens.count {
            key = key &* 0x9E37_79B9_7F4A_7C15 &+ UInt64(UInt32(bitPattern: tokens[index]))
            index += 1
        }
        before.append(latest.updateValue(tokens.count, forKey: key) ?? 0)
    }

    /// The `limit` tokens that followed the latest earlier place where the last `match` tokens stand, or none for no
    /// such place.
    func guesses(match: Int, limit: Int) -> [Int32] {
        let count = tokens.count
        guard match >= shortest, match <= count, limit > 0 else { return [] }
        var end = before[count - 1]
        var looked = 0
        // Places only get earlier, so one too close to the start for the match ends the search.
        while end >= match, looked < Self.places {
            if stands(match, at: end) { return copy(from: end, limit: limit) }
            end = before[end - 1]
            looked += 1
        }
        return []
    }

    /// Of the latest earlier places where the last `shortest` tokens stand, the one that shares the most tokens with the
    /// text's end, counted up to `cap`; of equals the latest. A place is the length of the text where the match ends, so
    /// a copy from it starts with the token of that index. Nil for no place.
    /// `looks` grows by the places looked at and the tokens compared, for the test that bounds a search.
    func longestMatch(atMost cap: Int, looks: inout Int) -> (length: Int, end: Int)? {
        let count = tokens.count
        guard count >= shortest else { return nil }
        var best: (length: Int, end: Int)?
        var end = before[count - 1]
        var looked = 0
        while end >= shortest, looked < Self.places {
            var length = 0
            while length < cap, length < end, tokens[end - 1 - length] == tokens[count - 1 - length] { length += 1 }
            looks += 1 + length + (length < cap && length < end ? 1 : 0)
            // Under `shortest`, the two runs only share a key.
            if length >= shortest, length > best?.length ?? 0 { best = (length, end) }
            if length == cap { break }
            end = before[end - 1]
            looked += 1
        }
        return best
    }

    /// The `limit` tokens from the place `end` on, or none where the text has nothing there. A copy that reaches the end
    /// of the text goes on into itself.
    func copy(from end: Int, limit: Int) -> [Int32] {
        guard end >= 0, end < tokens.count, limit > 0 else { return [] }
        var copy = Array(tokens[end..<min(tokens.count, end + limit)])
        // Longer than what followed there: what is copied so far comes again, a whole number of times.
        while copy.count < limit { copy += copy.prefix(limit - copy.count) }
        return copy
    }

    /// Whether the text's last `match` tokens are also the ones that end at `end`.
    private func stands(_ match: Int, at end: Int) -> Bool {
        // From the last token back, where a wrong place most often differs. A plain loop: it is quick in a debug build too.
        var back = 1
        while back <= match {
            guard tokens[end - back] == tokens[tokens.count - back] else { return false }
            back += 1
        }
        return true
    }
}
