@testable import Dendrite
import DendriteMetal
import DendriteTestSupport
import Foundation
import Testing

/// A chat's state as a caller keeps it.
private struct Chat: Equatable {
    var tokens: [Int32]
    var rows: [UInt8]
    var fixed: [UInt8]
}

extension MetalSession {
    /// The state at `position`, or at what has been read.
    fileprivate func save(at position: Int? = nil) throws -> Chat {
        let position = position ?? readCount
        var rows = [UInt8](repeating: 0xAA, count: position * rowBytes)
        try rows.withUnsafeMutableBytes { try copyRows(0..<position, to: $0) }
        var fixed = [UInt8](repeating: 0xAA, count: try #require(fixedBytes(at: position)))
        try fixed.withUnsafeMutableBytes { try copyFixed(at: position, to: $0) }
        return Chat(tokens: Array(tokens.prefix(position)), rows: rows, fixed: fixed)
    }

    /// Restores with the rows in runs that are cut before each token of `cuts`. Every run is a block of its own that
    /// begins at an odd address, and a run without a byte has no address at all, as a caller's runs may.
    fileprivate func restore(_ chat: Chat, cuts: [Int] = []) throws {
        let row = chat.rows.count / max(chat.tokens.count, 1)
        let edges = [0] + cuts + [chat.tokens.count]
        var blocks: [UnsafeMutableRawBufferPointer] = []
        defer { for block in blocks { block.deallocate() } }
        let runs = zip(edges, edges.dropFirst()).map { from, to in
            guard from < to else { return UnsafeRawBufferPointer(start: nil, count: 0) }
            let block = UnsafeMutableRawBufferPointer.allocate(byteCount: (to - from) * row + 1, alignment: 8)
            blocks.append(block)
            UnsafeMutableRawBufferPointer(rebasing: block[1...]).copyBytes(from: chat.rows[from * row..<to * row])
            return UnsafeRawBufferPointer(rebasing: block[1...])
        }
        try withOddAddress(chat.fixed) { try restore(chat.tokens, rows: runs, fixed: $0) }
    }
}

private func withOddAddress(_ bytes: [UInt8], _ body: (UnsafeRawBufferPointer) throws -> Void) rethrows {
    let block = UnsafeMutableRawBufferPointer.allocate(byteCount: bytes.count + 1, alignment: 8)
    defer { block.deallocate() }
    UnsafeMutableRawBufferPointer(rebasing: block[1...]).copyBytes(from: bytes)
    try body(UnsafeRawBufferPointer(rebasing: block[1...]))
}

/// The interface's point 9, saved states, and its other rules about state.
@Suite(.enabled(if: sessionsRun))
struct SavedStateTests {
    /// Writes after what `session` holds as a fresh read of `prompt` does, except at near ties.
    private func expectFresh(_ session: MetalSession, _ prompt: [Int32], of model: ModelFileOnDisk,
                             sourceLocation: SourceLocation = #_sourceLocation) throws {
        #expect(session.tokens == prompt && session.readCount == prompt.count, sourceLocation: sourceLocation)
        let next = madeUp(3, from: 300)
        let written = try session.reply(after: next, greedy(8)).tokens
        let fresh = try model.open().reply(after: prompt + next, greedy(8)).tokens
        #expect(written.count == 8, sourceLocation: sourceLocation)
        #expect(try samePicks(written, fresh, after: prompt + next, of: model), "\(written) \(fresh)",
                sourceLocation: sourceLocation)
    }

    @Test(arguments: Kind.allCases)
    func point9_aStateTakenAtTheEndGoesOnInANewSession(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(40))
        let chat = try session.save()
        #expect(chat.tokens == madeUp(40) && chat.rows.count == 40 * session.rowBytes)
        #expect(kind.rewindsFreely == chat.fixed.isEmpty)
        let new = try model.open()
        try new.restore(chat)
        #expect(try new.save() == chat)
        // Nothing is left to read.
        #expect(thrown { try new.reply(after: [], greedy(1)) }?.kind == .misuse)
        try expectFresh(new, madeUp(40), of: model)
        // Taking it changed nothing.
        try expectFresh(session, madeUp(40), of: model)
    }

    @Test(arguments: Kind.allCases)
    func point9_aStateTakenAtACheckpointIsTheStateOfThatPoint(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(10))
        let ten = try session.save()
        try session.setCheckpoint(0)
        try session.readAll(madeUp(30, from: 10))
        #expect(try session.save(at: 10) == ten)
        #expect(session.tokens == madeUp(40))
        let new = try model.open()
        try new.restore(session.save(at: 10))
        try expectFresh(new, madeUp(10), of: model)
    }

    @Test(arguments: Kind.allCases)
    func point9_aStateTakenAfterAReplyLeavesTheUnreadTokenOut(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        let (written, _) = try session.reply(after: madeUp(20), greedy(5))
        let chat = try session.save()
        #expect(chat.tokens == madeUp(20) + written.dropLast())
        let new = try model.open()
        try new.restore(chat)
        let gone = try new.reply(after: [try #require(written.last)], greedy(6)).tokens
        let fresh = try model.open().reply(after: madeUp(20) + written, greedy(6)).tokens
        #expect(try samePicks(gone, fresh, after: madeUp(20) + written, of: model))
    }

    @Test(arguments: Kind.allCases)
    func point9_aStateMovesIntoALongerAndAShorterContext(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open(context: 200)
        try session.readAll(madeUp(40))
        let chat = try session.save()
        for context in [40, 64, 1000] {
            let new = try model.open(context: context)
            #expect(new.stateFormat == session.stateFormat && new.rowBytes == session.rowBytes)
            try new.restore(chat)
            #expect(try new.save() == chat, "context \(context)")
            if context > 51 { try expectFresh(new, madeUp(40), of: model) }
        }
        // One token too few.
        let short = try model.open(context: 39)
        #expect(thrown { try short.restore(chat) }?.kind == .misuse)
        #expect(short.tokens.isEmpty)
    }

    @Test(arguments: Kind.allCases)
    func point9_rowsMayBeCutAtAnyToken(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(30))
        let chat = try session.save()
        for cuts in [[], [1], [17], [29], [0, 0, 13, 13, 30], Array(1..<30)] {
            let new = try model.open()
            try new.restore(chat, cuts: cuts)
            #expect(try new.save() == chat, "cut before \(cuts)")
            try expectFresh(new, madeUp(30), of: model)
        }
    }

    @Test(arguments: Kind.allCases)
    func point9_anEmptyChatIsRestoredOverAnother(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let empty = try model.open().save()
        #expect(empty.tokens.isEmpty && empty.rows.isEmpty && empty.fixed.isEmpty == kind.rewindsFreely)
        let session = try model.open()
        try session.reply(after: madeUp(20), greedy(4))
        if !kind.rewindsFreely {
            #expect(thrown { try session.restore([], rows: [], fixed: UnsafeRawBufferPointer(start: nil, count: 0)) }?
                .kind == .misuse)
            #expect(session.tokens.count == 24)
        }
        try session.restore(empty)
        #expect(session.tokens.isEmpty && session.readCount == 0)
        #expect(thrown { try session.reply(after: [], greedy(1)) }?.kind == .misuse)
        try expectFresh(session, [], of: model)
    }

    @Test(arguments: Kind.allCases)
    func point9_noCheckpointIsLeftAfterRestore(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(10))
        try session.setCheckpoint(0)
        try session.readAll(madeUp(20, from: 10))
        try session.setCheckpoint(1)
        try session.restore(session.save())
        try session.readAll(madeUp(5, from: 30))
        #expect((session.fixedBytes(at: 10) == nil) == !kind.rewindsFreely)
        #expect((session.fixedBytes(at: 30) == nil) == !kind.rewindsFreely)
        #expect(session.rewind(to: 32) == (kind.rewindsFreely ? 32 : 0))
    }

    /// What the planner has learnt is of the text that is gone.
    @Test(arguments: Kind.allCases)
    func point9_whatWasLearntForGuessingGoesWithTheOldText(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open()
        try session.reply(after: letters("xa"), greedy(30))
        let chat = try model.open().save()
        let learnt = session.planner
        #expect((learnt != nil) == (kind == .guessing))
        try session.restore(chat)
        #expect(kind == .guessing ? session.planner != nil && session.planner !== learnt : session.planner == nil)
        #expect(try session.reply(after: letters("xa"), greedy(12)).tokens == letters("bcdabcdabcda"))
    }

    /// Review Focus 3, and every other refusal: nothing is changed, so the chat goes on as one that was never asked.
    @Test(arguments: Kind.allCases)
    func point9_aRefusedRestoreChangesNothing(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        func chatting() throws -> MetalSession {
            let session = try model.open(context: 60)
            try session.readAll(madeUp(10))
            try session.setCheckpoint(0)
            try session.reply(after: madeUp(10, from: 10), greedy(4))
            return session
        }
        let session = try chatting(), twin = try chatting()
        let before = try session.save(), atTen = try session.save(at: 10), tokens = session.tokens

        let other = try model.open(context: 100)
        try other.readAll(madeUp(30, from: 500))
        let good = try other.save()
        try other.readAll(madeUp(40, from: 530))
        let long = try other.save()
        let row = session.rowBytes
        try #require(row > 0 && good.rows.count == 30 * row)

        var bad: [(String, Chat)] = []
        func add(_ name: String, _ change: (inout Chat) -> Void) {
            var chat = good
            change(&chat)
            bad.append((name, chat))
        }
        add("a byte too few") { $0.rows.removeLast() }
        add("a byte too many") { $0.rows.append(0) }
        add("a row too few") { $0.rows.removeLast(row) }
        add("a row too many") { $0.rows += [UInt8](repeating: 0, count: row) }
        add("a token too many") { $0.tokens.append(1) }
        add("a token too few") { $0.tokens.removeLast() }
        add("no rows") { $0.rows = [] }
        add("a fixed part too long") { $0.fixed.append(0) }
        for token: Int32 in [-1, 9000, .max, .min] { add("token \(token)") { $0.tokens[29] = token } }
        bad.append(("longer than the context", long))
        if kind.rewindsFreely {
            add("a fixed part where there is none") { $0.fixed = [0] }
        } else {
            add("a fixed part too short") { $0.fixed.removeLast() }
            add("no fixed part") { $0.fixed = [] }
            add("the fixed part of another point") { $0.fixed = atTen.fixed }
            add("a fixed part of noise") { $0.fixed = [UInt8](repeating: 0xFF, count: $0.fixed.count) }
            for carried: Int64 in [-1, 31, .max, .min] {
                add("\(carried) carried rows") { chat in
                    withUnsafeBytes(of: carried) { chat.fixed.replaceSubrange(8..<16, with: $0) }
                }
            }
        }
        for (name, chat) in bad {
            // Not the helper, which takes a row's length from the rows: here they may be wrong.
            let problem = thrown {
                try chat.rows.withUnsafeBytes { rows in
                    try withOddAddress(chat.fixed) { try session.restore(chat.tokens, rows: [rows], fixed: $0) }
                }
            }
            #expect(problem?.kind == .misuse, "\(name)")
            #expect(session.tokens == tokens && session.readCount == tokens.count - 1, "\(name)")
            #expect(try session.save() == before && session.save(at: 10) == atTen, "\(name)")
        }

        // Runs that add up to the right length, though neither is whole rows.
        let parts = thrown {
            try good.rows.withUnsafeBytes { rows in
                try withOddAddress(good.fixed) {
                    try session.restore(good.tokens, rows: [UnsafeRawBufferPointer(rebasing: rows[..<(row + 1)]),
                                                            UnsafeRawBufferPointer(rebasing: rows[(row + 1)...])],
                                        fixed: $0)
                }
            }
        }
        #expect(parts?.kind == .misuse)
        // Whole rows whose lengths add up to more than a number holds: nothing of them may be read.
        let huge = good.rows.withUnsafeBytes { rows in
            thrown {
                let run = UnsafeRawBufferPointer(start: rows.baseAddress, count: Int.max / row * row)
                try withOddAddress(good.fixed) { try session.restore(good.tokens, rows: [run, run, run], fixed: $0) }
            }
        }
        #expect(huge?.kind == .misuse)

        #expect(try session.save() == before && session.save(at: 10) == atTen)
        let next = madeUp(3, from: 300)
        let written = try session.reply(after: next, greedy(8)).tokens
        let undisturbed = try twin.reply(after: next, greedy(8)).tokens
        #expect(try samePicks(written, undisturbed, after: tokens + next, of: model))
        #expect(session.rewind(to: 12) == (kind.rewindsFreely ? 12 : 10))
    }

    @Test(arguments: Kind.allCases)
    func point9_copyingRefusesWhatCannotBeTaken(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(10))
        try session.setCheckpoint(0)
        try session.reply(after: madeUp(10, from: 10), greedy(4))
        let row = session.rowBytes, read = session.readCount
        try #require(read == 23 && session.tokens.count == 24 && row > 0)

        var space = [UInt8](repeating: 0xAA, count: 30 * row)
        space.withUnsafeMutableBytes { all in
            func refused(_ positions: Range<Int>, _ count: Int, sourceLocation: SourceLocation = #_sourceLocation) {
                let part = UnsafeMutableRawBufferPointer(rebasing: all[..<count])
                #expect(thrown { try session.copyRows(positions, to: part) }?.kind == .misuse,
                        sourceLocation: sourceLocation)
            }
            refused(-1..<2, 3 * row)
            refused(0..<read + 1, (read + 1) * row)
            refused(read + 1..<read + 1, 0)
            refused(Int.min..<Int.max, row)
            refused(Int.max - 1..<Int.max, row)
            refused(0..<2, row)
            refused(0..<2, 2 * row + 1)
            refused(0..<2, 2 * row - 1)
        }
        #expect(space.allSatisfy { $0 == 0xAA })

        // Fixed parts: of what was read and of the checkpoint, and for a model that rewinds freely of every point.
        for position in [-1, read + 1, Int.max, Int.min] {
            #expect(session.fixedBytes(at: position) == nil, "\(position)")
        }
        let size = try #require(session.fixedBytes(at: read))
        #expect(kind.rewindsFreely == (size == 0) && session.fixedBytes(at: 10) == size)
        for position in [0, 5, 11, read - 1] {
            #expect(session.fixedBytes(at: position) == (kind.rewindsFreely ? 0 : nil), "\(position)")
        }
        var fixed = [UInt8](repeating: 0xAA, count: size + 1)
        fixed.withUnsafeMutableBytes { all in
            func refused(_ position: Int, _ count: Int, sourceLocation: SourceLocation = #_sourceLocation) {
                let part = UnsafeMutableRawBufferPointer(rebasing: all[..<count])
                #expect(thrown { try session.copyFixed(at: position, to: part) }?.kind == .misuse,
                        sourceLocation: sourceLocation)
            }
            refused(read, size + 1)
            refused(10, size + 1)
            if size > 0 {
                refused(read, size - 1)
                refused(10, 0)
                refused(5, size)
            }
            refused(-1, size)
            refused(read + 1, size)
        }
        #expect(fixed.allSatisfy { $0 == 0xAA })
        // Nothing asked of it is a row or a byte that it cannot give.
        try session.copyRows(read..<read, to: UnsafeMutableRawBufferPointer(start: nil, count: 0))
    }

    @Test(arguments: Kind.allCases)
    func point9_stateCallsFromInsideAClosureAreRefused(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open()
        try session.readAll(letters("x"))
        let chat = try session.save(), format = session.stateFormat, row = session.rowBytes
        var calls = 0
        func inside() {
            calls += 1
            let before = session.tokens
            #expect(session.fixedBytes(at: session.readCount) == nil && session.fixedBytes(at: 0) == nil)
            #expect(session.stateFormat == format && session.rowBytes == row)
            var space = [UInt8](repeating: 0, count: row)
            space.withUnsafeMutableBytes { bytes in
                #expect(thrown { try session.copyRows(0..<1, to: bytes) }?.kind == .misuse)
                #expect(thrown { try session.copyFixed(at: 0, to: bytes) }?.kind == .misuse)
            }
            #expect(thrown { try session.restore(chat) }?.kind == .misuse)
            #expect(session.tokens == before)
        }
        var written: [Int32] = []
        _ = try session.write(after: letters("a"), greedy(8), filter: nil, onStep: { _ in
            inside()
            return true
        }, onToken: {
            written.append($0)
            inside()
            return true
        })
        #expect(written == letters("bcdabcda") && calls == 9)
    }

    @Test(arguments: Kind.allCases)
    func point9_afterAGPUProblemAndAfterClose(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        var fails = false
        let session = try model.open(gpu: GPU()) { gpu in
            try CommandStream(gpu: gpu) { _, _ in
                if fails { throw GPUError.execution("injected") }
            }
        }
        try session.readAll(madeUp(10))
        let chat = try session.save(), format = session.stateFormat, row = session.rowBytes
        #expect(!format.isEmpty && row > 0)
        fails = true
        let problem = thrown { try session.readAll(madeUp(2)) }
        #expect(problem?.kind == .gpu)
        fails = false

        func expectRefused(_ expected: DendriteProblem?, sourceLocation: SourceLocation = #_sourceLocation) {
            let empty = UnsafeMutableRawBufferPointer(start: nil, count: 0)
            for body in [{ try session.copyRows(0..<0, to: empty) }, { try session.copyFixed(at: 0, to: empty) },
                         { try session.restore(chat) }] {
                #expect(thrown(body) == expected, sourceLocation: sourceLocation)
            }
            #expect(session.fixedBytes(at: 0) == nil && session.tokens.isEmpty, sourceLocation: sourceLocation)
        }
        expectRefused(problem)
        #expect(session.stateFormat == format && session.rowBytes == row)
        session.close()
        let closed = thrown { try session.readAll([]) }
        #expect(closed?.kind == .misuse)
        expectRefused(closed)
        #expect(session.stateFormat.isEmpty && session.rowBytes == 0)
    }

    /// A file without attention layers keeps no rows: its state is the fixed part alone.
    @Test func point9_aModelThatKeepsNoRowsGivesAndTakesItsState() throws {
        let url = try TinyModel(seed: 5, attention: false).withVocabulary().write()
        defer { try? FileManager.default.removeItem(at: url) }
        func open() throws -> MetalSession {
            try MetalSession(url, DendriteOptions(contextTokens: 200)) { _ in true }
        }
        let session = try open()
        try session.readAll(madeUp(20))
        let chat = try session.save()
        #expect(session.rowBytes == 0 && chat.rows.isEmpty && !chat.fixed.isEmpty)
        let new = try open()
        try new.restore(chat, cuts: [7])
        #expect(try new.save() == chat)
        let next = madeUp(3, from: 300)
        #expect(try new.reply(after: next, greedy(8)).tokens == session.reply(after: next, greedy(8)).tokens)

        let before = try new.save()
        var bad = chat
        bad.fixed.removeLast()
        #expect(thrown { try new.restore(bad) }?.kind == .misuse)
        // A byte of rows where there are none.
        var byte: UInt8 = 0
        withUnsafeBytes(of: &byte) { run in
            chat.fixed.withUnsafeBytes { fixed in
                #expect(thrown { try new.restore(chat.tokens, rows: [run], fixed: fixed) }?.kind == .misuse)
            }
        }
        #expect(try new.save() == before)
    }

    @Test(arguments: Kind.allCases)
    func point9_aStateIsRestoredAfterAStoppedRead(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let chat = try saved(madeUp(30), of: model)
        let session = try model.open(context: 1000)
        // Stopped before the second step.
        #expect(try !session.read(madeUp(600, from: 500)) { $0 == 0 })
        #expect(session.tokens.count == 512 && session.readCount == 512)
        try session.restore(chat)
        #expect(try session.save() == chat)
        try expectFresh(session, madeUp(30), of: model)
    }

    @Test(arguments: Kind.allCases)
    func point9_aStateIsRestoredAfterAWriteWhoseFilterFailed(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let chat = try saved(madeUp(30), of: model)
        let session = try model.open()
        let nothing = Rules { _ in [] }
        #expect(thrown { try session.reply(after: madeUp(10, from: 500), greedy(4), filter: nothing) }?.kind == .misuse)
        #expect(session.tokens.isEmpty && session.readCount == 0)
        try session.restore(chat)
        #expect(try session.save() == chat)
        try expectFresh(session, madeUp(30), of: model)
    }

    private func saved(_ prompt: [Int32], of model: ModelFileOnDisk) throws -> Chat {
        let session = try model.open()
        try session.readAll(prompt)
        return try session.save()
    }

    /// The control: a state that lacks a part has to change the text.
    @Test(arguments: Kind.allCases)
    func point9_aLayersRowsZeroedChangesTheText(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(40))
        var chat = try session.save()
        try #require(session.rowBytes > 0)
        // The plain model has two layers that keep rows; of the others, the first part is the one attention layer's.
        let layer = kind == .qwen ? session.rowBytes : session.rowBytes / 2
        for start in stride(from: 0, to: chat.rows.count, by: session.rowBytes) {
            chat.rows.replaceSubrange(start..<start + layer, with: repeatElement(0, count: layer))
        }
        let next = madeUp(3, from: 300)
        let right = try session.reply(after: next, greedy(8)).tokens
        let new = try model.open()
        try new.restore(chat)
        let wrong = try new.reply(after: next, greedy(8)).tokens
        #expect(try !samePicks(wrong, right, after: madeUp(40) + next, of: model), "\(wrong) \(right)")
    }

    @Test func point9_theStateOfAQwenSessionWithGuessesHasAnotherFormat() throws {
        let model = try ModelFileOnDisk(.guessing)
        let with = try model.open(), without = try model.open(guesses: false)
        #expect(with.stateFormat != without.stateFormat)
        try with.readAll(madeUp(10))
        try without.readAll(madeUp(10))
        let guessing = try with.save(), plain = try without.save()
        #expect(thrown { try with.restore(plain) }?.kind == .misuse)
        #expect(thrown { try without.restore(guessing) }?.kind == .misuse)

        // A plain model's guesses are copies, which leave nothing in the state.
        let llama = try ModelFileOnDisk(.plain)
        #expect(try llama.open().stateFormat == llama.open(guesses: false).stateFormat)
    }

    /// Bytes out of a damaged file, of the right lengths: whatever they give, the process lives.
    @Test(arguments: Kind.allCases)
    func point9_damagedBytesEndInAProblemAtWorst(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open()
        try session.readAll(madeUp(10))
        var chat = try session.save()
        try #require(!chat.rows.isEmpty && (kind.rewindsFreely || chat.fixed.count > 16))
        chat.rows = [UInt8](repeating: 0xFF, count: chat.rows.count)
        // Behind the position and the count of carried rows, which are checked.
        if !chat.fixed.isEmpty {
            chat.fixed.replaceSubrange(16..., with: repeatElement(0xFF, count: chat.fixed.count - 16))
        }
        try session.restore(chat)
        #expect(thrown { try session.reply(after: madeUp(3), greedy(8)) }?.kind == .gpu)
    }
}
