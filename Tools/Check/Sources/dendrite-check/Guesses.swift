/// For each depth from 1: the share of positions where that many guesses in a row are all right.
func shares(_ right: [Int], depths: Int) -> [Double] {
    (1...depths).map { depth in Double(right.filter { $0 >= depth }.count) / Double(max(1, right.count)) }
}

/// Tokens written per round when rounds of `depth` guesses follow one another through each text, as the engine runs them:
/// the right guesses and the model's own next token. `texts[t][i]` is what a round starting at position i of text t would
/// get right. Several texts give all their tokens over all their rounds, because the time per token over them is all the
/// time over all the tokens.
func tokensPerRound(_ texts: [[Int]], depth: Int) -> Double {
    var tokens = 0
    var rounds = 0
    for right in texts {
        var position = 0
        while position < right.count {
            position += min(right[position], depth) + 1
            rounds += 1
        }
        tokens += position
    }
    return Double(tokens) / Double(max(1, rounds))
}

/// For each depth from 1: tokens per round taken as 1 + the sum of the shares. Several texts are pooled as above: each
/// takes its tokens over its own figure in rounds, and the result is all the tokens over all those rounds.
func expectedTokens(_ texts: [[Int]], depths: Int) -> [Double] {
    func own(_ right: [Int]) -> [Double] {
        var sum = 1.0
        return shares(right, depths: depths).map { sum += $0; return sum }
    }
    // One text is its own figure exactly, without the rounding of the way there and back below.
    if texts.count == 1 { return own(texts[0]) }
    var rounds = [Double](repeating: 0, count: depths)
    for right in texts {
        for (i, tokens) in own(right).enumerated() { rounds[i] += Double(right.count) / tokens }
    }
    let tokens = Double(texts.reduce(0) { $0 + $1.count })
    return rounds.map { tokens / $0 }
}
