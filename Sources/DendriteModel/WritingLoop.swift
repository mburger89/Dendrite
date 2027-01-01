/// Who picks the tokens of a reply.
package protocol RowPicker {
    /// The token that follows scored row `row` of a step. Asked once for each token that will be written, or that ends the
    /// reply, so that a seed gives the same text with and without guessing.
    mutating func pick(_ step: some ScoredStep, row: Int) throws -> Int32
    /// `token` is written; called before the next pick. Not for a token that ends the reply.
    mutating func accept(_ token: Int32)
}

/// How a run of the writing loop went.
package struct LoopResult {
    package var end: WriteStatistics.End
    /// Written tokens, and the unread tokens the model read before the first pick, or before it stopped.
    package var written, readTokens: Int
    package var readSeconds, writeSeconds: Double
    /// With guessing or copying: the rounds, the guesses made in them, and how many of those were written.
    package var rounds, guessed, kept: Int
}

/// Reads `sequence[model.position...]`, then writes at most `limit` tokens after it. Never resets the model. There must be
/// something unread; a `limit` of 0 only reads.
///
/// `sequence` is the whole text, so that copies find what was read before. `onStep` is asked before each reading step,
/// with how many of the unread tokens are read, and false stops. `onToken` gets each written token and returns false to
/// stop; `onEnd` gets the token that ended the reply, which is not written. With `scoresEveryStep` each reading step
/// scores its last row, so that a state gone wrong shows at once.
///
/// Afterwards the model has read the text and every written token, or all of them but the last.
///
/// `listened` is the time the caller has so far spent waiting inside `onToken`, which is no part of a round's cost.
/// `now` is of a clock that stands still while the Mac sleeps, so that no time counted here holds a sleep.
package func writeTokens(_ model: some SteppedModel, sequence: [Int32], picker: inout some RowPicker, endOfText: Set<Int32>,
                         limit: Int, planner: GuessPlanner?, copies: (any CopySource)?, scoresEveryStep: Bool,
                         onStep: (Int) -> Bool, onToken: (Int32) -> Bool, onEnd: (Int32) -> Void = { _ in },
                         now: () -> SuspendingClock.Instant = { SuspendingClock().now },
                         listened: () -> Duration = { .zero }, onRound: ([Int32]) -> Void = { _ in },
                         onTime: (RoundTime) -> Void = { _ in }) throws -> LoopResult {
    let begin = model.position
    precondition(begin < sequence.count, "there is nothing unread")
    // A round either has the model's own guesses or copies. It drops wrong ones with `keep`, so a model that has no
    // room for a guess, or can drop none, has no copies.
    let guessing = model.canGuess ? planner : nil
    let copies = guessing == nil && min(model.maxGuesses, model.maxRows - 1) > 0 ? copies : nil

    let started = now()
    func seconds(_ duration: Duration) -> Double { duration / .seconds(1) }
    /// The result of a run that ends before it picks.
    func unwritten(_ end: WriteStatistics.End, read: Int) -> LoopResult {
        LoopResult(end: end, written: 0, readTokens: read, readSeconds: seconds(now() - started), writeSeconds: 0,
                   rounds: 0, guessed: 0, kept: 0)
    }
    copies?.begin(sequence)
    /// The text and every token written, for the copies.
    var history = copies == nil ? [] : sequence
    var first = begin
    while true {
        if !onStep(first - begin) { return unwritten(.stopped, read: first - begin) }
        if sequence.count - first <= model.maxRows { break }
        _ = try model.step(Array(sequence[first..<first + model.maxRows]), scores: scoresEveryStep ? .last : .none)
        try model.settle()
        first += model.maxRows
    }
    let unread = sequence.count - begin
    if limit <= 0 {
        _ = try model.step(Array(sequence[first...]), scores: scoresEveryStep ? .last : .none)
        try model.settle()
        return unwritten(.limit, read: unread)
    }
    /// Reads tokens and picks the one that follows.
    func next(after tokens: [Int32]) throws -> Int32 {
        let token = try picker.pick(model.step(tokens, scores: .last), row: 0)
        try model.settle()
        return token
    }
    var token = try next(after: Array(sequence[first...]))
    let read = now()

    /// The tokens of the whole text so far: what was given and what is written.
    var length = sequence.count, written = 0
    /// Hands out a picked token. Returns why the reply ends with it, or nil if the model is to read it.
    func give(_ token: Int32) -> WriteStatistics.End? {
        if endOfText.contains(token) {
            onEnd(token)
            return .endOfText
        }
        written += 1
        picker.accept(token)
        if copies != nil { history.append(token) }
        if !onToken(token) { return .stopped }
        if written == limit { return .limit }
        if length == model.contextTokens { return .contextFull }
        length += 1
        return nil
    }

    var rounds = 0, guessesMade = 0, guessesKept = 0
    /// One step over `token` and the guesses for what follows it. Hands out the guesses that the picker picks too,
    /// and leaves in `token` the last pick: the first that was not guessed, to be handed out next, unless the reply
    /// ended at a right guess.
    func round() throws -> WriteStatistics.End? {
        let start = now(), listenedBefore = listened()
        // A step's rows are the token and its guesses, and each row's pick must fit within the limit.
        let most = max(0, min(limit - written - 1, model.contextTokens - model.position - 1,
                              model.maxGuesses, model.maxRows - 1))
        var guesses: [Int32] = []
        if let guessing {
            let count = min(guessing.next, most)
            if count > 0 { guesses = try model.draft(after: token, count: count) }
        } else if let copies, most > 0 {
            guesses = Array(copies.guesses(after: history, limit: most).prefix(most))
        }
        let drafted = now()
        // Without a copy the round is a plain step of one token.
        let step = try model.step([token] + guesses, scores: guessing == nil && guesses.isEmpty ? .last : .all)
        let checked = now()
        onRound([token] + guesses)
        var row = 0
        var end: WriteStatistics.End?
        // The step's scores must be read before the next step, and are: all picks are made here.
        try withExtendedLifetime(step) {
            while true {
                token = try picker.pick(step, row: row)
                guard row < guesses.count, token == guesses[row] else { break }
                end = give(token)
                if end != nil { break }
                row += 1
            }
        }
        // The rows up to the one of the last pick hold written tokens; the guesses after them are forgotten.
        if row < guesses.count { try model.keep(row + 1) }
        try model.settle()
        rounds += 1
        guessesMade += guesses.count
        // A right guess that the caller stopped at is given out, though `row` has not moved past it.
        let kept = end == .stopped && row < guesses.count && token == guesses[row] ? row + 1 : row
        guessesKept += kept
        let cost = (now() - start - (listened() - listenedBefore)) / .milliseconds(1)
        onTime(RoundTime(guesses: guesses.count, kept: kept, draftMs: (drafted - start) / .milliseconds(1),
                         checkMs: (checked - drafted) / .milliseconds(1), ms: cost))
        // A round that ended the reply at a right guess never tried the next one: learnt from, it would count as wrong.
        if end == nil {
            guessing?.record(count: guesses.count, tokens: row + 1, milliseconds: cost)
            if !guesses.isEmpty { copies?.record(guessed: guesses.count, kept: row) }
        }
        return end
    }

    func writeOn() throws -> WriteStatistics.End {
        if let end = give(token) { return end }
        while true {
            if guessing != nil || copies != nil {
                // An end at a right guess, which is handed out already.
                if let end = try round() { return end }
            } else {
                token = try next(after: [token])
            }
            if let end = give(token) { return end }
        }
    }
    let end = try writeOn()
    return LoopResult(end: end, written: written, readTokens: unread, readSeconds: seconds(read - started),
                      writeSeconds: seconds(now() - read), rounds: rounds, guessed: guessesMade, kept: guessesKept)
}
