# The interface between Bismuth and Dendrite

Version 1, reviewed by both sides. The first version of the code was type-checked; the final one is compiled from this document as two modules,
the first block as `DendriteInterface` and the second as `DendriteFake`, so the order of the blocks stays.

Bismuth's helper `bismuth-engine-dendrite` calls Dendrite through one protocol, `DendriteSession`, opened by a `DendriteEngine`.
Nothing else of Dendrite is used: no model families, no GPU types, no tensors.

**Where it lives.** A target `DendriteInterface` with one source file, exactly the block below, and no dependencies but Foundation.

- Dendrite's package has the target and a product of that name. Its product `Dendrite` implements it as
  `public struct MetalEngine: DendriteEngine { public init() }`.
- Until that is tagged, Bismuth keeps a local target of the same name with the same file. Swapping it for the package's product
  changes `Package.swift` and no source. The two are never in one build.

## The source file

```swift
import Foundation

/// Goes up when an implementation or a caller has to change. See "Versions".
public let dendriteInterfaceVersion = 1

/// Why Dendrite does not do something. `reason` is one plain sentence for the person using the app: no path, no text of a chat.
public struct DendriteProblem: Error, Sendable, Equatable, CustomStringConvertible {
    public enum Kind: String, Sendable {
        /// This Mac or its macOS cannot run Dendrite.
        case mac
        /// Dendrite cannot run this file: its kind of model, a number format, a damaged or split file.
        case file
        /// More memory than this Mac's GPU may hold, or than there is, for this file with these options.
        case memory
        /// More tokens than the context holds, or a longer context than the model was trained for.
        case context
        /// The GPU failed or gave scores that are no numbers. Close the session and open a new one.
        case gpu
        /// `onProgress` of `open` returned false.
        case stopped
        /// The caller broke a rule of this file, or gave a state that does not fit. A bug, not the person's doing.
        case misuse
    }
    public let kind: Kind
    public let reason: String
    public init(_ kind: Kind, _ reason: String) { (self.kind, self.reason) = (kind, reason) }
    public var description: String { reason }
}

/// Fixed for as long as a session is open.
public struct DendriteOptions: Sendable, Equatable {
    /// How many tokens one chat can hold.
    public var contextTokens: Int
    /// Check several tokens in one step, guessed by the file's own layer or copied from earlier text, where the model can.
    public var guesses: Bool
    /// How many checkpoints there is room for, allocated when the session opens. Costs nothing for a model that rewinds freely; for a
    /// 27B model with running state each takes some 160 to 185 MB.
    public var checkpointSlots: Int
    public init(contextTokens: Int, guesses: Bool = true, checkpointSlots: Int = 2) {
        (self.contextTokens, self.guesses, self.checkpointSlots) = (contextTokens, guesses, checkpointSlots)
    }
}

public enum DendriteCheck: Sendable, Equatable {
    /// `memoryBytes`: an estimate of `DendriteSession.memoryBytes` after `open` with these options.
    /// `canGuess`: whether `guesses` would have an effect.
    case runs(memoryBytes: Int64, canGuess: Bool)
    case refused(DendriteProblem)
}

public protocol DendriteEngine: Sendable {
    /// Dendrite's own version, such as "0.1.0".
    var version: String { get }

    /// Compiles the kernels and runs a small operation on the GPU. Loads no model file. `mac` means that this Mac can't run Dendrite; any
    /// other error that something is broken, such as kernels that are not found.
    func selfTest() throws(DendriteProblem)

    /// Looks at the header, the settings, the shapes, the kind of tokenizer and this Mac. Reads no weights, doesn't build the tokenizer
    /// (a damaged vocabulary may only show in `open`) and allocates nothing on the GPU. From any thread, on any Mac that the package
    /// builds for. More than this Mac's GPU may hold is refused as `memory`, a context longer than the model was trained for as
    /// `context`. Says nothing about how much memory is free now.
    func check(_ file: URL, _ options: DendriteOptions) -> DendriteCheck

    /// Blocks until the model can write. `onProgress` gets 0 to 1, rising, in a few coarse stages, at least a first and a last call. It
    /// returns false to give up, which takes effect between two stages. After a throw nothing of the model is held.
    func open(_ file: URL, _ options: DendriteOptions,
              onProgress: (Double) -> Bool) throws(DendriteProblem) -> any DendriteSession
}

/// The file's tokens. A value apart from the session: usable from any thread, also after `close`.
public protocol DendriteVocabulary: Sendable {
    var count: Int { get }
    /// The tokens a chat template names `bos_token` and `eos_token`.
    var bosToken: Int32? { get }
    var eosToken: Int32? { get }
    /// Whether the file asks for `bosToken` in front of every text. `encode` never adds it.
    var wantsStart: Bool { get }
    /// With `readsControl`, the text of control tokens is read as those tokens; without, it stays ordinary text. The text of user-defined
    /// tokens, such as `<think>`, is read as those tokens either way, as in llama.cpp. Adds nothing.
    func encode(_ text: String, readsControl: Bool) -> [Int32]
    /// The bytes the token stands for, a control token's own text included. They can end inside a character.
    func appendBytes(of token: Int32, to bytes: inout [UInt8])
    /// Control or unknown tokens; user-defined ones are not among them.
    func isControl(_ token: Int32) -> Bool
    func isUserDefined(_ token: Int32) -> Bool
    /// Whether the token ends a reply.
    func ends(_ token: Int32) -> Bool
}

public struct WriteSettings: Sendable, Equatable {
    /// 0 takes the best token and ignores the four values after it.
    public var temperature: Float
    /// Off: 0, 1 and 0.
    public var topK: Int
    public var topP: Float
    public var minP: Float
    public var seed: UInt64
    /// Taken once from the score of every token among the last `penaltyWindow` tokens, the prompt's included. 0 is off. Finite and
    /// not negative, else `misuse`; so is a temperature that isn't, and a `topP` or `minP` that is no number.
    public var presencePenalty: Float
    public var penaltyWindow: Int
    /// The most tokens to write. With 0 `write` only reads, like `read`.
    public var limit: Int
    /// Never pick a token that ends a reply, unless the filter allows nothing else: then the reply ends. For measuring.
    public var ignoresEnd: Bool
    public init(temperature: Float, topK: Int, topP: Float, minP: Float, seed: UInt64, presencePenalty: Float = 0,
                penaltyWindow: Int = 64, limit: Int = .max, ignoresEnd: Bool = false) {
        (self.temperature, self.topK, self.topP, self.minP, self.seed) = (temperature, topK, topP, minP, seed)
        (self.presencePenalty, self.penaltyWindow, self.limit, self.ignoresEnd) = (presencePenalty, penaltyWindow, limit, ignoresEnd)
    }
}

/// What may be written next. Called on the session's thread, during `write` only.
public protocol DendriteTokenFilter: AnyObject {
    /// False while everything is allowed: then only `accept` is called.
    var isActive: Bool { get }
    /// Whether `token` may follow what was accepted so far. Changes nothing.
    func allows(_ token: Int32) -> Bool
    /// Sets the score of every token that may not follow to minus infinity, in place. Changes nothing else. At least one token is
    /// left, one that ends the reply if nothing else: a row with nothing left is `misuse`.
    func mask(_ scores: UnsafeMutableBufferPointer<Float>)
    /// `token` is written and stays. Once for each written token, in order, before the next one is picked.
    func accept(_ token: Int32)
}

public struct WriteResult: Sendable, Equatable {
    public enum End: Sendable {
        /// The model ended its reply. The token that did it is not in `tokens`.
        case ended
        case limit
        /// `onStep` or `onToken` returned false.
        case stopped
        case contextFull
    }
    public var end: End
    /// Tokens the model read before it could pick the first one, and the time up to that pick.
    public var readTokens: Int
    public var readSeconds: Double
    /// Tokens given to `onToken`, and the time from the first pick to the end.
    public var writtenTokens: Int
    public var writeSeconds: Double
    /// Guessed or copied tokens, and how many of them were written.
    public var guessed: Int
    public var kept: Int
    public init(end: End, readTokens: Int, readSeconds: Double, writtenTokens: Int, writeSeconds: Double, guessed: Int, kept: Int) {
        (self.end, self.readTokens, self.readSeconds) = (end, readTokens, readSeconds)
        (self.writtenTokens, self.writeSeconds, self.guessed, self.kept) = (writtenTokens, writeSeconds, guessed, kept)
    }
}

/// One model with one sequence of tokens. Not Sendable: every call but those of `vocabulary` comes from one thread at a time, and
/// every closure is called on that thread before the call returns.
public protocol DendriteSession: AnyObject {
    var vocabulary: any DendriteVocabulary { get }
    var contextTokens: Int { get }
    /// What the session holds now: its own buffers, checkpoints among them, and the part of the mapped file that the GPU holds. Not
    /// the word table, which the CPU reads from the file.
    var memoryBytes: Int64 { get }

    // MARK: The sequence

    /// Every token of the sequence: read, written, and the last written one even though the model has not read it yet. Don't hold on to
    /// it during `write`: it would be copied when the next token is added.
    var tokens: [Int32] { get }
    /// How many of `tokens` the model has read: all, or all but the last.
    var readCount: Int { get }
    /// Whether `rewind` reaches every point.
    var rewindsFreely: Bool { get }

    /// Forgets the tokens from `count` on, and more where the model cannot go back to there. Returns how many are left.
    @discardableResult func rewind(to count: Int) -> Int

    /// Remembers this point, `readCount`, in a slot from 0 to `checkpointSlots - 1`, in place of what was there. Does nothing for a
    /// model that rewinds freely.
    func setCheckpoint(_ slot: Int) throws(DendriteProblem)

    // MARK: Reading and writing

    /// Reads `new` after `tokens`, without picking anything. `onStep` is called before each step, at most 512 tokens, with how many
    /// of `new` are read, and returns false to stop: then what was read stays, and the result is false.
    func read(_ new: [Int32], onStep: (Int) -> Bool) throws(DendriteProblem) -> Bool

    /// Reads `new` after `tokens`, then writes. `new` may be empty when the last token has not been read. `onToken` gets each
    /// written token once it is in `tokens`, and returns false to stop.
    func write(after new: [Int32], _ settings: WriteSettings, filter: (any DendriteTokenFilter)?,
               onStep: (Int) -> Bool, onToken: (Int32) -> Bool) throws(DendriteProblem) -> WriteResult

    // MARK: State, to keep a chat outside the session

    /// Names the layout of the bytes below. States move between sessions with the same file and the same `stateFormat`.
    var stateFormat: String { get }
    /// The bytes that belong to one token. Rows lie token by token, token `i` of a run at `i * rowBytes`, so a run can be cut at any token.
    var rowBytes: Int { get }
    /// The bytes that belong to the point `position` as a whole, 0 if there are none. Can be large: running state, or the whole ring of
    /// layers that only keep a window of recent tokens. Nil where no state can be taken: anywhere but
    /// `readCount` and the checkpoints, for a model that does not rewind freely.
    func fixedBytes(at position: Int) -> Int?
    /// `positions` within what the model has read; `bytes` is `positions.count * rowBytes` long.
    func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer) throws(DendriteProblem)
    /// `bytes` is `fixedBytes(at: position)` long.
    func copyFixed(at position: Int, to bytes: UnsafeMutableRawBufferPointer) throws(DendriteProblem)
    /// Replaces the sequence: `tokens` are read, `rows` are their rows in runs that follow each other, `fixed` is the part of their
    /// end. No checkpoint is left. Everything is copied before it returns.
    func restore(_ tokens: [Int32], rows: [UnsafeRawBufferPointer], fixed: UnsafeRawBufferPointer) throws(DendriteProblem)

    /// Frees everything before it returns, and unmaps the file: what Metal counts for the process is what it was before `open`, within the
    /// compiled kernels. macOS may show the memory as free a moment later. Every later call but `close` throws `misuse` or gives an empty
    /// value. Letting go of the session does the same.
    func close()
}
```

## The rules behind it

**Going back.** `rewind(to: n)` leaves exactly `n` when the model rewinds freely, or when `n` is `tokens.count`, `readCount` or a
checkpoint. Otherwise it leaves the last checkpoint before `n`, or 0. The caller reads the rest again; it never has to know why.
Checkpoints past what is left are gone; one at exactly that point stays. A negative `n` counts as 0, one past the end as the end.

**The unread token.** After a reply the last written token is in `tokens` but not read. The next `read`, `write` or `setCheckpoint` deals
with it: the first two read it before `new`, a checkpoint covers `readCount` and leaves it out. A caller passes only tokens that are
not in `tokens` yet. `write(after: [])` with nothing unread throws `misuse`, as there are no scores to pick from. That is also so after a `write` with limit 0.

**Encoding.** A rendered prompt is read with `readsControl: true`, because the template's own control tokens are real. Text from outside inside it
is made plain by Bismuth's control-token guard, which cuts it before the call. `readsControl: false` is for a text that is typed or
from outside as a whole. It does not replace the cutting: user-defined tokens such as `<tool_call>` are read as tokens either way.

**How Bismuth continues a chat.**

1. `common` = how many leading tokens `tokens` and the new prompt share, at most `prompt.count - 1`.
2. `left = rewind(to: common)`, or restore a saved state that reaches further.
3. For a model that doesn't rewind freely: `read` up to where a checkpoint belongs, `setCheckpoint(slot)`.
4. `write(after:)` with the rest. Reading and the first pick are one step, so splitting costs nothing when there is no checkpoint.

**Picking.** The order is: filter, end ban, presence penalty, top-k, top-p, min-p, temperature, draw. This is the order of Bismuth's
llama.cpp helper. The filter is applied by trying: pick without it, ask `allows`, and only for a refused pick call `mask` on the row and
pick again. So a reply without a tool call never costs a pass over a row, and inside one most tokens don't either. Where the end ban would leave nothing of what the filter allows, the end is allowed and the reply ends: so it is
after a finished tool call.

**Guessed tokens obey the filter.** Rows of a step are looked at in order. Row *i* is picked only after the guess before it was picked,
allowed and accepted. A guess that is thrown away is never passed to `accept`, so a filter never has to undo anything. It keeps the
tokens so far itself, from `accept`; they are not passed again with each row.

**A seed** gives the same tokens for the same file, options, prompt, settings and filter, except at near ties: with guesses the size of a
step can change from run to run and with it the last digit of a score. The same holds for how a prompt is split into steps: a chat read
in two parts, or gone on with after a checkpoint, can differ at a near tie from the same chat read at once. The text differs from llama.cpp's at the same seed.

**Context.** `tokens` never holds more than `contextTokens`. `read` and `write` throw `context` before reading anything when `new` does
not fit. A `write` that fills it ends as `contextFull`.

**Errors.** `context` and `misuse` change nothing, except a `misuse` found while writing (a filter that leaves no token), which counts as
one of the others. After any other error of `read`, `write` or `restore` the sequence is empty and the
session can be used again, except after `gpu` or `file` (the model file changed under it): close it. Until then `tokens` is [] and `readCount` 0, while `memoryBytes`,
`contextTokens` and `rewindsFreely` keep their values. Numbers of a problem's `reason` are written for people ("needs about 17 GB").

**What blocks.** `check`: under 100 ms is a goal, not a promise. `open`, `selfTest`: seconds. `read` and `write`:
as long as they take, up to one step after a closure returned false. `rewind`, `setCheckpoint`: a memory copy; tens of milliseconds
for a large model with running state, nothing for one that rewinds freely. `restore`, `copyRows`: many small copies, as the rows lie by layer
and head in memory. `close`: until the GPU is done. No call starts work that goes on after it, except keeping the
memory ready for the next step, which gives way to memory pressure.

**Cost per token.** No copy of a row of scores. `mask` works on the model's own memory. At temperature 0 without a refused or penalised pick
the row is not read by the CPU at all.

**Size of a saved state.** Rows per token, as the Dendrite side counts them: 131 KB for Llama 3.1 8B, 164 KB for Devstral, 66 KB for Qwen3.8 27B (70 KB
with guesses). So 8,000 tokens are about 1.0, 1.3 and 0.5 GB. A checkpoint: 27B about 161 MB, 189 MB with guesses (calculated); Qwen3.5 9B about 64 MB. The
caller limits what it keeps.

**Settings.** A `penaltyWindow` under 0 counts as 0. A `presencePenalty` under 0 or not finite is `misuse`.

**Free memory.** `open` refuses only what is over this Mac's GPU limit, checkpoints that together go beyond its physical memory, or an
allocation that fails, each as `memory`; `check` refuses the first two as well. Whether enough memory is free right now, and that only
one engine holds a model, is the caller's business.

**After `close`.** All buffers and the file mapping are gone when it returns. What Metal counts (`currentAllocatedSize`) can stay some MB
above the start when other work runs at the same time (up to 16.5 MB seen in 60 rounds, not growing with them), and can count freed
buffers a moment longer. A test allows for that and looks for growth over rounds, not for equal bytes.

**Not promised:** that a guess is made, how many, when `memoryBytes` falls short of the estimate, that a state of one version of
Dendrite fits the next (`stateFormat` says so), and any speed.

**Left out on purpose:** pictures, two sequences, a system of callbacks for text (Bismuth joins bytes into characters itself), repeat and
frequency penalties (Bismuth has none), a choice of cache precision, chat templates (Bismuth reads them from the file), the MTP layer in
a file of its own, a time limit.

## Versions

- `dendriteInterfaceVersion` goes up for any change to the block above that can stop either side from compiling or changes a rule.
- Dendrite tags releases `0.x.y`, and Bismuth pins one exact tag. Tagging is publishing and needs the owner's yes; until then Bismuth builds
  from a local path. `stateFormat` changes whenever the bytes or their meaning do, guesses on or
  off included if that changes them.
- This document is changed first, then both sides.

## The fake

For Bismuth's tests: a target `DendriteFake`, never in a shipped product. It writes what it is told, obeys the rules above, and counts what
it was asked to read. Tokens 0 to 255 are bytes; the special ones follow.

```swift
import DendriteInterface
import Foundation

public struct FakeVocabulary: DendriteVocabulary {
    /// The first ends a reply.
    public var control = ["<|im_end|>", "<|im_start|>"]
    public var userDefined = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    public var wantsStart = false
    public init() {}

    private var special: [String] { control + userDefined }
    public var count: Int { 256 + special.count }
    public var bosToken: Int32? { 257 }
    public var eosToken: Int32? { 256 }

    public func encode(_ text: String, readsControl: Bool) -> [Int32] {
        let bytes = Array(text.utf8), special = special.map { Array($0.utf8) }, first = readsControl ? 0 : control.count
        var out: [Int32] = [], at = 0
        while at < bytes.count {
            if let hit = special.indices.first(where: { $0 >= first && bytes[at...].starts(with: special[$0]) }) {
                out.append(Int32(256 + hit))
                at += special[hit].count
            } else {
                out.append(Int32(bytes[at]))
                at += 1
            }
        }
        return out
    }

    public func appendBytes(of token: Int32, to bytes: inout [UInt8]) {
        guard token >= 0, token < count else { return }
        if token < 256 { bytes.append(UInt8(token)) } else { bytes += special[Int(token) - 256].utf8 }
    }

    public func isControl(_ token: Int32) -> Bool { token >= 256 && Int(token) < 256 + control.count }
    public func isUserDefined(_ token: Int32) -> Bool { Int(token) >= 256 + control.count && Int(token) < count }
    public func ends(_ token: Int32) -> Bool { token == 256 }
}

/// Set it up before use; the test and the helper's queue do not touch it at the same time.
public final class FakeDendrite: DendriteEngine, @unchecked Sendable {
    public var answer = DendriteCheck.runs(memoryBytes: 1_000_000_000, canGuess: true)
    public var version = "fake"
    /// Thrown by the next `open`.
    public var openProblem: DendriteProblem?
    /// Thrown by every `selfTest`.
    public var selfTestProblem: DendriteProblem?
    public var rewindsFreely = true
    /// What the model wants to write, one text for each `write`. An empty list writes nothing and ends.
    public var replies: [String] = []
    public private(set) var sessions: [FakeSession] = []
    public init() {}

    public func selfTest() throws(DendriteProblem) {
        if let selfTestProblem { throw selfTestProblem }
    }

    public func check(_ file: URL, _ options: DendriteOptions) -> DendriteCheck { answer }

    public func open(_ file: URL, _ options: DendriteOptions,
                     onProgress: (Double) -> Bool) throws(DendriteProblem) -> any DendriteSession {
        if let problem = openProblem { openProblem = nil; throw problem }
        if case .refused(let problem) = answer { throw problem }
        guard onProgress(0), onProgress(1) else { throw DendriteProblem(.stopped, "Loading was stopped.") }
        let session = FakeSession(options, rewindsFreely: rewindsFreely, replies: replies)
        sessions.append(session)
        return session
    }
}

public final class FakeSession: DendriteSession {
    public static let step = 512
    public let vocabulary: any DendriteVocabulary = FakeVocabulary()
    public let options: DendriteOptions
    public let rewindsFreely: Bool
    public var replies: [String]
    /// Thrown by the next `read` or `write`.
    public var problem: DendriteProblem?
    /// Every token the model read, over the whole life of the session: what a test of reuse looks at.
    public private(set) var totalRead = 0
    public private(set) var isClosed = false
    public private(set) var tokens: [Int32] = []
    public private(set) var readCount = 0
    public private(set) var checkpoints: [Int?]

    init(_ options: DendriteOptions, rewindsFreely: Bool, replies: [String]) {
        (self.options, self.rewindsFreely, self.replies) = (options, rewindsFreely, replies)
        checkpoints = Array(repeating: nil, count: options.checkpointSlots)
    }

    public var contextTokens: Int { options.contextTokens }
    public var memoryBytes: Int64 { isClosed ? 0 : 1_000_000_000 }

    @discardableResult public func rewind(to count: Int) -> Int {
        var left = min(max(0, count), tokens.count)
        if !rewindsFreely, left != tokens.count, left != readCount {
            left = checkpoints.compactMap { $0 }.filter { $0 <= left }.max() ?? 0
        }
        tokens.removeSubrange(left...)
        readCount = min(readCount, left)
        checkpoints = checkpoints.map { $0.flatMap { $0 <= left ? $0 : nil } }
        return left
    }

    public func setCheckpoint(_ slot: Int) throws(DendriteProblem) {
        try usable()
        guard checkpoints.indices.contains(slot) else { throw DendriteProblem(.misuse, "There is no checkpoint \(slot).") }
        if !rewindsFreely { checkpoints[slot] = readCount }
    }

    public func read(_ new: [Int32], onStep: (Int) -> Bool) throws(DendriteProblem) -> Bool {
        try begin(new)
        return advance(new, onStep)
    }

    public func write(after new: [Int32], _ settings: WriteSettings, filter: (any DendriteTokenFilter)?,
                      onStep: (Int) -> Bool, onToken: (Int32) -> Bool) throws(DendriteProblem) -> WriteResult {
        guard !new.isEmpty || readCount < tokens.count else { throw DendriteProblem(.misuse, "There is nothing to read.") }
        guard settings.presencePenalty.isFinite, settings.presencePenalty >= 0, settings.temperature.isFinite, settings.temperature >= 0,
              !settings.topP.isNaN, !settings.minP.isNaN else { throw DendriteProblem(.misuse, "These settings can't be used.") }
        try begin(new)
        let before = totalRead
        var read = 0, written = 0
        func result(_ end: WriteResult.End) -> WriteResult {
            let kept = options.guesses ? written / 2 : 0
            return WriteResult(end: end, readTokens: read, readSeconds: 0.5, writtenTokens: written, writeSeconds: 0.5,
                               guessed: kept, kept: kept)
        }
        let finished = advance(new, onStep)
        read = totalRead - before
        guard finished else { return result(.stopped) }
        if settings.limit <= 0 { return result(.limit) }
        if tokens.count >= contextTokens { return result(.contextFull) }
        var wanted = vocabulary.encode(replies.isEmpty ? "" : replies.removeFirst(), readsControl: true)[...]
        while true {
            // The token before is read to pick the next one.
            totalRead += tokens.count - readCount
            readCount = tokens.count
            // Past its text it wants to end, or, where it must not, writes dots.
            let choice = wanted.popFirst() ?? (settings.ignoresEnd ? Int32(UInt8(ascii: ".")) : 256)
            let token = try pick(choice, filter, ignoresEnd: settings.ignoresEnd)
            if vocabulary.ends(token) { return result(.ended) }
            tokens.append(token)
            written += 1
            filter?.accept(token)
            if !onToken(token) { return result(.stopped) }
            if written == settings.limit { return result(.limit) }
            if tokens.count >= contextTokens { return result(.contextFull) }
        }
    }

    // A row is the token itself and the fixed part the number of tokens, so a state put together wrongly is noticed.
    public var stateFormat: String { "fake-1" }
    public var rowBytes: Int { 4 }

    public func fixedBytes(at position: Int) -> Int? {
        guard !isClosed, (0...readCount).contains(position) else { return nil }
        if rewindsFreely { return 0 }
        return position == readCount || checkpoints.contains(position) ? 8 : nil
    }

    public func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer) throws(DendriteProblem) {
        try usable()
        guard positions.lowerBound >= 0, positions.upperBound <= readCount, bytes.count == positions.count * rowBytes else {
            throw DendriteProblem(.misuse, "These rows can't be copied.")
        }
        for (index, position) in positions.enumerated() {
            bytes.storeBytes(of: tokens[position], toByteOffset: 4 * index, as: Int32.self)
        }
    }

    public func copyFixed(at position: Int, to bytes: UnsafeMutableRawBufferPointer) throws(DendriteProblem) {
        try usable()
        guard let size = fixedBytes(at: position), bytes.count == size else {
            throw DendriteProblem(.misuse, "There is no state at this point.")
        }
        if size == 8 { bytes.storeBytes(of: Int64(position), as: Int64.self) }
    }

    public func restore(_ tokens: [Int32], rows: [UnsafeRawBufferPointer],
                        fixed: UnsafeRawBufferPointer) throws(DendriteProblem) {
        try usable()
        var found: [Int32] = []
        for run in rows {
            for at in stride(from: 0, to: run.count / 4 * 4, by: 4) { found.append(run.loadUnaligned(fromByteOffset: at, as: Int32.self)) }
        }
        let fits = rewindsFreely ? fixed.isEmpty : fixed.count == 8 && fixed.loadUnaligned(as: Int64.self) == Int64(tokens.count)
        guard found == tokens, fits, tokens.count <= contextTokens else {
            throw DendriteProblem(.misuse, "The saved state doesn't fit.")
        }
        (self.tokens, readCount) = (tokens, tokens.count)
        checkpoints = checkpoints.map { _ in nil }
    }

    public func close() {
        isClosed = true
        empty()
    }

    private func usable() throws(DendriteProblem) {
        if isClosed { throw DendriteProblem(.misuse, "The model is closed.") }
    }

    private func begin(_ new: [Int32]) throws(DendriteProblem) {
        try usable()
        guard tokens.count + new.count <= contextTokens else {
            throw DendriteProblem(.context, "The chat is longer than its context of \(contextTokens) tokens.")
        }
        guard let problem else { return }
        self.problem = nil
        // `context` and `misuse` change nothing.
        if problem.kind != .context, problem.kind != .misuse { empty() }
        throw problem
    }

    private func empty() {
        (tokens, readCount) = ([], 0)
        checkpoints = checkpoints.map { _ in nil }
    }

    private func advance(_ new: [Int32], _ onStep: (Int) -> Bool) -> Bool {
        var done = 0
        while readCount < tokens.count || done < new.count {
            guard onStep(done) else { return false }
            let unread = tokens.count - readCount
            let end = min(new.count, done + Self.step - unread)
            tokens += new[done..<end]
            totalRead += tokens.count - readCount
            readCount = tokens.count
            done = end
        }
        return true
    }

    private func pick(_ choice: Int32, _ filter: (any DendriteTokenFilter)?,
                      ignoresEnd: Bool) throws(DendriteProblem) -> Int32 {
        guard let filter, filter.isActive, !filter.allows(choice) else { return choice }
        // The one it wants scores highest, then the lower number.
        var scores = (0..<vocabulary.count).map { -Float($0) }
        scores[Int(choice)] = 1
        scores.withUnsafeMutableBufferPointer { filter.mask($0) }
        // The end ban, unless it would leave nothing.
        if ignoresEnd, scores.indices.contains(where: { $0 != 256 && scores[$0] > -.infinity }) { scores[256] = -.infinity }
        var best = 256
        for (token, score) in scores.enumerated() where score > scores[best] { best = token }
        guard scores[best] > -.infinity else {
            empty()
            throw DendriteProblem(.misuse, "The filter left no token.")
        }
        return Int32(best)
    }
}
```

## What both sides test

The same list, by Bismuth against the fake and by Dendrite against its tiny models, for a model that rewinds freely and one that doesn't.

1. Continue: a chat written in two calls gives the tokens of the same chat read in one, except at near ties.
2. `rewind(to:)` at the end, at `readCount`, at a checkpoint, between two, before the first; then writing gives what a fresh read gives,
   except at near ties.
3. The unread token: `write(after: [])` after a limit; a checkpoint set after a reply; `rewind(to: readCount)`.
4. A filter that allows one token at a time, with and without guesses: only allowed tokens are written, `accept` is called once for each
   written token and for nothing else, `mask` only after a refusal. A filter that leaves nothing: `misuse`. With `ignoresEnd`, a filter
   that allows only the end: the reply ends as `ended`; one that allows the end and more: it goes on.
5. A filter that wakes in the middle of a run of right guesses binds the next row of the same step.
6. Presence penalty with and without guesses: the same tokens; a token of the prompt's tail counts. Negative or not a
   number: `misuse`, and nothing is read.
7. Stopping in `onStep` and in `onToken`: `tokens` holds what was read and given out, and the chat can go on.
8. The context: full while writing, `new` too long, exactly full.
9. State: taken at a checkpoint and at the end, put back in a new session, in one run of rows and in several, cut at any token; a wrong length is
   `misuse`.
10. `close`, then what Metal counts for the process is what it was before `open`, within the compiled kernels and the margin under
    "After `close`", and doesn't grow over rounds; opening again works.
11. `check` refuses each unsupported file with a reason, too much memory as `memory`, too long a context as `context`; its estimate is within 10 % of `memoryBytes` after `open`.
12. Encoding: with and without `readsControl`, the text of a control and of a user-defined token.
13. An injected GPU error: `gpu`, an empty sequence, and a new session works.

## The four points of the Dendrite side

| Point | Where |
|---|---|
| Going back may only reach a checkpoint | `rewind` returns what is left |
| The last written token is not read yet | hidden; `readCount` says so to whoever saves |
| The hook covers guesses and has no side effects until a token is accepted | `DendriteTokenFilter`; the tokens so far come from `accept`, not with every row |
| One model, one sequence, one thread, fixed context; other chats from saved states | `DendriteSession`, `DendriteOptions`, `restore` |
