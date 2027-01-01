# Chats in an app

A *session* is one open model with one chat in it. You give it the tokens that are new, and it reads them and writes a
reply. What it has read it keeps, so the next message costs only its own tokens. You can go back in the chat, keep it
outside the session and put it back later, and limit what may be written.

An app uses a session through `DendriteInterface`: one small file with no dependency but Foundation. **It is meant to
stay stable while Dendrite's other libraries change.** This page shows how to use it.
[The interface](dendrite-interface.md) has every rule, and is what counts where this page says less.

## What you need

- The product `Dendrite`, which has `MetalEngine` and passes `DendriteInterface` on.
- To run a model: an M5 or newer, macOS 26, and one of the files in the [README](../README.md#what-it-needs).
- With current versions of Swift, a program may need `libswiftCompatibilitySpan.dylib` beside it on systems before
  macOS 26, which SwiftPM does not add. An app that uses Dendrite reported this; we have not tested it on such a system.
  Dendrite needs macOS 26 to run a model, so there this matters only for `check` and `selfTest`.
- The model's chat format. Dendrite takes tokens and does not read the chat template in the file.

## An example

It checks a file, opens it, writes two replies, saves the chat, closes, and goes on with it in a new session. `run`
shows how to handle a problem.

```swift
import Dendrite
import Foundation

/// A chat that was put away. The bytes fit only the model file they came from.
struct SavedChat: Codable {
    var model, format: String
    var tokens: [Int32]
    var rows, fixed: Data
}

/// A token can end inside a character, so its bytes wait here until the character is whole.
struct Joiner {
    var bytes: [UInt8] = []

    mutating func take() -> String {
        var end = bytes.count
        if let start = bytes.lastIndex(where: { $0 & 0xC0 != 0x80 }) {
            let first = bytes[start]
            let length = first >= 0xF0 ? 4 : first >= 0xE0 ? 3 : first >= 0xC0 ? 2 : 1
            if bytes.count - start < length { end = start }
        }
        defer { bytes.removeFirst(end) }
        return String(decoding: bytes[..<end], as: UTF8.self)
    }
}

/// Adds the person's message and writes the reply. Only what the session does not hold yet is passed.
func reply(to message: String, in session: any DendriteSession) throws {
    let words = session.vocabulary
    // These markers are Qwen's. Each model has its own chat format, which is yours to render.
    var new: [Int32] = []
    if session.tokens.isEmpty {
        if words.wantsStart, let start = words.bosToken { new.append(start) }
    } else {
        // The token that ended the last reply is not in the sequence.
        new += words.encode("<|im_end|>\n", readsControl: true)
    }
    new += words.encode("<|im_start|>user\n", readsControl: true)
    // What a person typed must not turn into control tokens.
    new += words.encode(message, readsControl: false)
    new += words.encode("<|im_end|>\n<|im_start|>assistant\n", readsControl: true)

    let settings = WriteSettings(temperature: 0.7, topK: 40, topP: 0.95, minP: 0.05,
                                 seed: .random(in: 0 ... .max), limit: 500)
    var joiner = Joiner()
    let result = try session.write(after: new, settings, filter: nil, onStep: { _ in true }, onToken: { token in
        words.appendBytes(of: token, to: &joiner.bytes)
        print(joiner.take(), terminator: "")
        return true  // false stops the reply
    })
    // Bytes of a character that the reply never finished show as a replacement character.
    print(String(decoding: joiner.bytes, as: UTF8.self))
    if result.end == .contextFull { print("The chat is full.") }
}

func save(_ session: any DendriteSession, of model: URL, to file: URL) throws {
    // The last token of a reply has not been read yet. Reading nothing new reads it.
    _ = try session.read([]) { _ in true }
    let count = session.readCount
    guard let fixedCount = session.fixedBytes(at: count) else { return }
    var rows = Data(count: count * session.rowBytes), fixed = Data(count: fixedCount)
    try rows.withUnsafeMutableBytes { try session.copyRows(0..<count, to: $0) }
    try fixed.withUnsafeMutableBytes { try session.copyFixed(at: count, to: $0) }
    let chat = SavedChat(model: model.lastPathComponent, format: session.stateFormat, tokens: session.tokens,
                         rows: rows, fixed: fixed)
    try PropertyListEncoder().encode(chat).write(to: file)
}

/// False where the saved chat is of another model, or of a version of Dendrite that laid it out differently.
func restore(_ session: any DendriteSession, of model: URL, from file: URL) throws -> Bool {
    let chat = try PropertyListDecoder().decode(SavedChat.self, from: Data(contentsOf: file))
    guard chat.model == model.lastPathComponent, chat.format == session.stateFormat else { return false }
    try chat.rows.withUnsafeBytes { rows in
        try chat.fixed.withUnsafeBytes { fixed in
            try session.restore(chat.tokens, rows: [rows], fixed: fixed)
        }
    }
    return true
}

func chat(model: URL, contextTokens: Int, saved: URL) throws {
    let engine = MetalEngine()
    let options = DendriteOptions(contextTokens: contextTokens)

    // From the file's header alone: whether it runs here, and what it takes.
    switch engine.check(model, options) {
    case .refused(let problem): throw problem
    case .runs(let memoryBytes, _): print("Needs about \(memoryBytes / 1_000_000) MB.")
    }

    let progress = { (part: Double) -> Bool in
        print("Loading, \(Int(part * 100)) %")
        return true  // false gives up
    }
    let first = try engine.open(model, options, onProgress: progress)
    defer { first.close() }
    try reply(to: "Why is the sky blue?", in: first)
    // The first message and its reply are not read again.
    try reply(to: "And why is it red in the evening?", in: first)
    try save(first, of: model, to: saved)
    first.close()

    let second = try engine.open(model, options, onProgress: progress)
    defer { second.close() }
    guard try restore(second, of: model, from: saved) else { return }
    try reply(to: "Say that in one sentence.", in: second)
}

func run(model: URL, saved: URL) {
    do {
        try chat(model: model, contextTokens: 8192, saved: saved)
    } catch let problem as DendriteProblem {
        // `reason` is a sentence for the person using the app.
        switch problem.kind {
        case .mac, .file, .memory, .context: print(problem.reason)
        case .gpu: print(problem.reason, "Close the session and open a new one.")
        case .stopped: break
        case .misuse: assertionFailure(problem.reason)  // a bug in the app
        }
    } catch {
        print("The saved chat could not be written or read.")
    }
}
```

`write` returns a `WriteResult`: why the reply ended, and how many tokens were read and written, in what time.

## Going back

`rewind(to: n)` forgets the tokens from `n` on, to write a reply again or to change an earlier message. It returns how
many tokens are left. Read on from there; you never have to know why it is that number.

The two kinds of model differ here:

- **Devstral, Llama, Qwen3 8B and Qwen2.5 Coder** remember one row of keys and values for each token. They can forget
  rows from the end, so `rewind` reaches every point, at next to no cost.
- **Qwen3.5 and Qwen3.8** also keep a running state: a summary of all the tokens so far, which is updated in place and
  cannot be wound back. `rewind` reaches only the end, `readCount` and your checkpoints. For any other point it goes to
  the last checkpoint before it, or to 0, and you read the rest again.

A *checkpoint* is a copy of the running state at `readCount`, in memory. Set one where you may want to go back to, for
example before the person's latest message: `read` up to there, call `setCheckpoint`, then `write` the rest.
`checkpointSlots` in the options says how many there are (2 unless you say otherwise); their memory is taken when the
session opens. `rewindsFreely` tells the two kinds apart. Where it is true, `setCheckpoint` does nothing and costs
nothing.

## Filters

A `DendriteTokenFilter` passed to `write` says which tokens may come next, for example to keep a tool call well formed.
It binds guessed tokens too, and it is told of each token that is written and stays, never of a guess that is thrown
away.

## What state costs

A saved chat is one *row* for each token and, for Qwen3.5 and Qwen3.8, a *fixed part*, which is what a checkpoint
holds. Dendrite does not compress or store them; how many chats to keep is up to you.

| model | each saved token | rows of 8,000 tokens | one checkpoint |
| --- | --: | --: | --: |
| Qwen3.8 27B (IQ4_XS or Q4_K_M) | 69.6 KB (65.5) | 0.56 GB | 189 MB (161) |
| Qwen3.5 9B with its guessing layer | 36.9 KB (32.8) | 0.29 GB | 65 MB (54) |
| Qwen3.5 4B | 32.8 KB | 0.26 GB | 54 MB |
| Devstral Small 2 24B | 164 KB | 1.31 GB | none |
| Llama 3.1 8B | 131 KB | 1.05 GB | none |
| Qwen3 8B | 147 KB | 1.18 GB | none |
| Qwen2.5 Coder 7B | 57 KB | 0.46 GB | none |

In brackets: with guesses off. 1 KB is 1,000 bytes.

Measured on the files: the rows of Llama and of the 27B Q4_K_M with guesses, and the checkpoints of the 27B Q4_K_M, 9B
and 4B with guesses (the difference between `check`'s estimate with two checkpoints and with none, halved). The other
figures are calculated from the shapes of the layers.

## Times

On an M6, with a context of 16,384 tokens and the file read into memory beforehand. Medians of five.

| | Llama 3.1 8B | Qwen3.8 27B Q4_K_M |
| --- | --: | --: |
| `check` | 1.5 ms | 2.6 ms |
| `open` | 0.26 s | 1.1 to 3.2 s (see below) |
| set a checkpoint at 8,000 tokens | nothing to do | 16 ms |
| go back to a checkpoint | no checkpoint needed | 17 ms |
| copy the state of 8,000 tokens out | 34 ms (1.05 GB) | 22 ms (0.75 GB) |
| restore it | 28 ms | 29 ms |
| a second message after 8,000 tokens, to the first token of the reply | 93 ms (30 new tokens) | 290 ms (34 new tokens) |

The copies go to and from memory that was in use before; writing a state to a drive is not in these times.

**Opening the 27B** can take far longer than the table says. With the file in memory, four of five opens took 1.1 to
3.2 s. The first took 70 s, and `onProgress` made no call for 29 s after 0.9; we do not know why. A cold open, with the
file on an external drive and none of it in memory, took 43 s (one run). Show progress, and do not count on a short
wait. A cold open of Llama was not measured.

Reading and writing speeds are in the [README](../README.md#speed).

## What has been checked on real files

With Llama 3.1 8B, Qwen3.5 9B with its guessing layer and Qwen3.8 27B, one chat of three messages was written in three
ways: going on in one session; going back to a checkpoint in the middle of a message, after writing something else; and saving,
closing, opening and restoring before each reply. Each reply of 120 tokens, at temperature 0, was compared token by
token with a reply written after reading the whole chat afresh. A difference would pass only as a near tie, where two
tokens score within 0.001 of the best score. All picks were the same. A control with a damaged saved state failed, as it
should.

This check has not been run on the other files. The tests run these paths on small made-up models.

## What is not promised

- **Bit for bit the same text.** A chat read in pieces, gone on with after a checkpoint or written with guesses can
  differ from the same chat read at once, at a near tie. The same goes for a seed.
- **Saved states across versions.** `stateFormat` changes when the bytes or their meaning do. `restore` is not told
  which format the bytes have, so keep it with the state and compare it yourself before you restore, as the example
  does. Keep which model file the state is of too, and the tokens: they can always be read again.
- That a guess is made, or how many; any speed; that `memoryBytes` is as low as the estimate or lower.
- That there is enough free memory. `check` and `open` refuse what this Mac's GPU may never hold; what else is running
  is for the app to watch.

## Opening, and the model file

`open` calls `onProgress` while it reads the file into memory, up to 0.9, and returning false there gives up. The last
stage, from 0.9 to 1, can neither be shown nor stopped.

The model file must stay where it is, unchanged, for as long as it is being checked or opened or a session has it
open: Dendrite maps it into memory. If the file is cut short during a chat, a call throws `file`, or `gpu` where only
the GPU notices, or goes on while the GPU still holds the weights; close the session and open the model again. While
the file is being checked or opened, the process can still end, with no `DendriteProblem` to catch. We tested this
with files cut short, not by unplugging a drive.

## Threads and closing

A session is not `Sendable`: call it from one thread at a time. Only its `vocabulary` may be used from any thread, also
after `close`. `open`, `read` and `write` block for as long as they take, so keep them off the main thread. Their
closures run on the calling thread. To stop a reply from elsewhere, set something that `onStep` or `onToken` reads, and
return false.

`close` frees the model's memory and lets go of the file before it returns; letting go of the session does the same.
After that, every other call throws `misuse` or gives an empty value. After a `gpu` problem, close the session and open
a new one.
