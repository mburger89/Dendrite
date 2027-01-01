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
