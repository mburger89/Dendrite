import Testing
@testable import DendriteModel

/// SplitMix64, so every run of a test is the same.
private struct Random {
    var state: UInt64

    mutating func below(_ bound: Int) -> Int {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return Int((z ^ (z >> 31)) % UInt64(bound))
    }
}

/// The same search without an index: the latest 8 earlier places of the last `shortest` tokens, and of those the first
/// where all of the last `match` stand. The copy goes on into itself where it reaches the end.
private func slowGuesses(_ tokens: [Int32], shortest: Int, match: Int, limit: Int) -> [Int32] {
    let count = tokens.count
    guard match >= shortest, match <= count else { return [] }
    let places = stride(from: count - 1, through: shortest, by: -1).lazy
        .filter { tokens[$0 - shortest..<$0].elementsEqual(tokens[(count - shortest)...]) }.prefix(8)
    guard let place = places.first(where: {
        $0 >= match && tokens[$0 - match..<$0].elementsEqual(tokens[(count - match)...])
    }) else { return [] }
    var text = tokens
    for _ in 0..<limit { text.append(text[text.count - (count - place)]) }
    return Array(text.dropFirst(count))
}

/// The longest of the matches at the latest 8 places of the last `shortest` tokens, counted up to `cap`, the first one
/// found from the back among equals.
private func slowLongest(_ tokens: [Int32], shortest: Int, cap: Int) -> (length: Int, end: Int)? {
    let count = tokens.count
    guard count >= shortest else { return nil }
    var best: (length: Int, end: Int)?
    let places = stride(from: count - 1, through: shortest, by: -1).lazy
        .filter { tokens[$0 - shortest..<$0].elementsEqual(tokens[(count - shortest)...]) }.prefix(8)
    for place in places {
        let length = (0...min(cap, place)).last { tokens[place - $0..<place].elementsEqual(tokens[(count - $0)...]) } ?? 0
        if length > best?.length ?? 0 { best = (length, place) }
    }
    return best
}

private func finder(_ tokens: [Int32], shortest: Int = 3) -> CopyFinder {
    var finder = CopyFinder(shortest: shortest)
    for token in tokens { finder.append(token) }
    return finder
}

struct CopyFinderTests {
    /// Few different tokens, so that runs come back often and more than 8 times.
    @Test(arguments: [1, 2, 3, 4], [2, 3, 5]) func findsWhatASlowSearchFinds(shortest: Int, different: Int) {
        var random = Random(state: UInt64(shortest * 100 + different))
        var found = 0, empty = 0
        for _ in 0..<20 {
            var finder = CopyFinder(shortest: shortest)
            var tokens: [Int32] = []
            for _ in 0..<150 {
                let token = Int32(random.below(different))
                tokens.append(token)
                finder.append(token)
                let match = 1 + random.below(12), limit = 1 + random.below(20)
                let expected = slowGuesses(tokens, shortest: shortest, match: match, limit: limit)
                #expect(finder.guesses(match: match, limit: limit) == expected, "\(tokens) \(match) \(limit)")
                if expected.isEmpty { empty += 1 } else { found += 1 }
            }
        }
        #expect(found > 20 && empty > 20)
    }

    @Test(arguments: [2, 3, 5]) func findsTheLongestMatchASlowSearchFinds(different: Int) {
        var random = Random(state: UInt64(different))
        var capped = 0, shorter = 0
        for _ in 0..<20 {
            var finder = CopyFinder(shortest: 2)
            var tokens: [Int32] = []
            for _ in 0..<150 {
                let token = Int32(random.below(different))
                tokens.append(token)
                finder.append(token)
                let cap = 2 + random.below(8)
                var looks = 0
                let found = finder.longestMatch(atMost: cap, looks: &looks), expected = slowLongest(tokens, shortest: 2, cap: cap)
                #expect(found?.length == expected?.length && found?.end == expected?.end, "\(tokens) \(cap)")
                if found?.length == cap { capped += 1 } else if found != nil { shorter += 1 }
            }
        }
        #expect(capped > 20 && shorter > 20)
    }

    @Test func aCopyFromAPlaceStartsThereAndGoesOnIntoItself() {
        #expect(finder([1, 2, 3, 4]).copy(from: 2, limit: 5) == [3, 4, 3, 4, 3])
        #expect(finder([1, 2, 3, 4]).copy(from: 1, limit: 2) == [2, 3])
        #expect(finder([1, 2]).copy(from: 2, limit: 3) == [])
    }

    /// Appending and asking must not cost more for a longer text. The fastest of three runs is judged: a busy machine
    /// slows a run down, but never speeds one up.
    @Test func oneTokenRepeatedTenThousandTimesTakesNoTime() {
        let copy = [Int32](repeating: 5, count: 63)
        var right = true
        let took = (0..<3).map { _ in
            ContinuousClock().measure {
                var finder = CopyFinder(shortest: 3)
                for i in 1...10_000 {
                    finder.append(5)
                    right = right && finder.guesses(match: 6, limit: 63) == (i > 6 ? copy : [])
                }
            }
        }
        #expect(right)
        #expect(took.contains { $0 < .milliseconds(100) }, "\(took)")
    }

    @Test func aMatchThatReachesIntoItsOwnCopyGoesOn() {
        // The last 4 of 1 2 1 2 1 2 stand two back, overlapping themselves.
        #expect(finder([9, 1, 2, 1, 2, 1, 2]).guesses(match: 4, limit: 5) == [1, 2, 1, 2, 1])
        // 7 8 9 4 stood at the front; after it the copy reaches the end of the text and goes on into itself.
        #expect(finder([7, 8, 9, 4, 5, 7, 8, 9, 4]).guesses(match: 4, limit: 12)
            == [5, 7, 8, 9, 4, 5, 7, 8, 9, 4, 5, 7])
    }

    @Test func aTextShorterThanTheMatchGuessesNothing() {
        #expect(CopyFinder(shortest: 3).guesses(match: 3, limit: 5) == [])
        #expect(finder([1, 1]).guesses(match: 3, limit: 5) == [])
        #expect(finder([1, 1, 1, 1]).guesses(match: 6, limit: 5) == [])
        #expect(finder([1, 1, 1, 1]).guesses(match: 3, limit: 0) == [])
    }

    /// Only the latest 8 places are looked at: the ninth back is not found.
    @Test func looksAtEightPlacesAndNoMore() {
        let wanted: [Int32] = [4, 1, 2, 3], other: [Int32] = [5, 1, 2, 3]
        for others in [7, 8] {
            let tokens = wanted + [6] + Array(Array(repeating: other, count: others).joined()) + wanted
            #expect(finder(tokens).guesses(match: 4, limit: 1) == (others == 7 ? [6] : []), "\(others)")
        }
    }
}
