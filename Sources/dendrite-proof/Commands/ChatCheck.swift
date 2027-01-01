import Darwin
import Dendrite
import DendriteGGUF
import DendriteInterface
import DendriteLlama
import DendriteMetal
import DendriteModel
import DendriteQwen
import DendriteSpeed
import Foundation

/// The chat calls on a real file, made as an app makes them: through `DendriteInterface` alone. The judging and the
/// made-up chat are in ChatCheckJudging.swift.

/// What one run of `chat-check` is asked to do.
struct ChatCheckRequest: Equatable {
    enum Part: String, CaseIterable { case same, size, time }
    /// The ways of writing that `same` holds to a fresh read; `control` is the third with a damaged state.
    enum Way: String { case one = "a", checkpoint = "b", saved = "c", control }
    enum Measure: String, CaseIterable { case check, open, rewind, copy, second, scoring }

    let part: Part
    let contexts: [Int]
    let ways: [Way]
    let measures: [Measure]
    let runs: Int

    init(_ arguments: [String]) throws {
        guard let part = try option("part", in: arguments).flatMap(Part.init) else {
            throw ProofFailure("--part takes \(Part.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        self.part = part
        for (name, owner) in [("ways", Part.same), ("measure", .time), ("runs", .time)] where part != owner {
            guard try option(name, in: arguments) == nil else { throw ProofFailure("--\(name) belongs to --part \(owner)") }
        }
        let control = arguments.contains("--control")
        guard !control || (part == .same && !arguments.contains("--ways")) else {
            throw ProofFailure("--control goes with --part same, and without --ways")
        }
        func number(_ name: String) throws -> Int? {
            try option(name, in: arguments).map { text in
                guard let number = Int(text), number > 0 else { throw ProofFailure("--\(name) takes a number above 0") }
                return number
            }
        }
        let context = try number("context")
        contexts = context.map { [$0] } ?? (part == .same ? [4096] : part == .size ? [2000, 16000] : [16384])
        runs = try number("runs") ?? (part == .time ? 5 : 0)

        func list<T: RawRepresentable>(_ name: String, _ text: String, of allowed: [T]) throws -> [T]
        where T.RawValue == String {
            let values = try text.split(separator: ",", omittingEmptySubsequences: false).map { word in
                guard let value = allowed.first(where: { $0.rawValue == word }) else {
                    throw ProofFailure("--\(name) takes \(allowed.map(\.rawValue).joined(separator: ", "))")
                }
                return value
            }
            try requireNoRepeats(values.map(\.rawValue), in: "--\(name)")
            return values
        }
        let chosen = try option("ways", in: arguments).map { try list("ways", $0, of: [Way.one, .checkpoint, .saved]) }
        ways = part != .same ? [] : control ? [.control] : chosen ?? [.one, .checkpoint, .saved]
        let measured = try option("measure", in: arguments).map { try list("measure", $0, of: Measure.allCases) }
        measures = part != .time ? [] : measured ?? Measure.allCases
    }
}

enum ChatCheck: ProofCommand {
    static let name = "chat-check"
    static let usage = """
        chat-check --part same|size|time [--context N] [--model PATH (default: $DENDRITE_MODEL)]
          same [--ways a,b,c | --control]: a made-up chat of three messages with a tool step, written (a) in one session,
          (b) going back to a checkpoint and on, (c) after saving and loading in a new session, each held to a fresh
          read. --control damages the saved state and has to fail.
          size: the estimate of `check` beside what an open session holds and what Metal counts, at 2000 and 16000 tokens.
          time [--measure check,open,rewind,copy,second,scoring] [--runs 5]: medians, with the file in memory.
        """
    static let valueOptions: Set<String> = ["--model", "--part", "--context", "--ways", "--measure", "--runs"]
    static let flags: Set<String> = ["--control"]

    static func run(_ arguments: [String]) throws {
        let request = try ChatCheckRequest(arguments)
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        // The architecture and the chat format. Its errors would name the file.
        let file: GGUFFile, architectureName: String
        do {
            file = try GGUFFile(url: URL(filePath: path))
            architectureName = try architecture(of: file)
        } catch {
            throw ProofFailure("the model file's header cannot be read")
        }
        let model = ChatModel(url: URL(filePath: path), file: file, architecture: architectureName)
        print(String(format: "model: \(architectureName), %.1f GB; context \(request.contexts.map(String.init).joined(separator: " and "))",
                     Double(file.mappingLength) / 1e9))

        let failures = switch request.part {
        case .same: try same(model, request)
        case .size: try size(model, request.contexts)
        case .time: try time(model, request)
        }
        guard failures.isEmpty else {
            throw ProofFailure("FAILED\n" + failures.map { "  \($0)" }.joined(separator: "\n"))
        }
        print("PASSED")
    }
}

private struct ChatModel {
    let url: URL
    let file: GGUFFile
    let architecture: String
    let engine = MetalEngine()

    func options(_ context: Int, slots: Int = 2) -> DendriteOptions {
        DendriteOptions(contextTokens: context, checkpointSlots: slots)
    }

    func open(_ context: Int, onProgress: (Double) -> Bool = { _ in true }) throws -> any DendriteSession {
        try engine.open(url, options(context), onProgress: onProgress)
    }

    func format() throws -> ChatFormat {
        try chatFormat(architecture: architecture, tokenizer: Tokenizer(file: file))
    }

    /// How many layers keep rows: what a row is made of, for the control's damage.
    func rowLayers() throws -> Int {
        guard architecture == "qwen35" else { return try LlamaConfiguration(file: file).layers }
        let configuration = try QwenConfiguration(file: file)
        return (0..<configuration.layers).filter { configuration.isAttention(layer: $0) }.count
            + (configuration.hasGuessingLayer ? 1 : 0)
    }
}

// MARK: - What the parts share

private func seconds(_ body: () throws -> Void) rethrows -> Double {
    try milliseconds(body) / 1000
}

/// The best token, with no end to the reply before the limit.
private func greedy(_ limit: Int, ignoresEnd: Bool = true) -> WriteSettings {
    WriteSettings(temperature: 0, topK: 0, topP: 1, minP: 0, seed: 1, limit: limit, ignoresEnd: ignoresEnd)
}

@discardableResult
private func write(_ session: any DendriteSession, after new: [Int32], _ settings: WriteSettings,
                   filter: (any DendriteTokenFilter)? = nil) throws -> (tokens: [Int32], result: WriteResult) {
    var written: [Int32] = []
    let result = try session.write(after: new, settings, filter: filter, onStep: { _ in true }) {
        written.append($0)
        return true
    }
    return (written, result)
}

private func read(_ session: any DendriteSession, _ new: [Int32]) throws {
    _ = try session.read(new) { _ in true }
}

/// Made-up text as tokens, exactly `count` of them.
private func madeUpTokens(_ count: Int, _ vocabulary: any DendriteVocabulary) throws -> [Int32] {
    // A line of the notes is more than one token, so this many lines are always enough.
    let tokens = vocabulary.encode(madeUpNotes(0..<count), readsControl: false)
    guard tokens.count >= count else { throw ProofFailure("the made-up text is too short") }
    return Array(tokens.prefix(count))
}

/// The three messages as tokens, the notes grown until the first has about `target` of them.
private func chatTokenLists(_ model: ChatModel, _ vocabulary: any DendriteVocabulary,
                            firstMessage target: Int) throws -> [[Int32]] {
    let format = try model.format()
    func written(_ lines: Int) -> [[Int32]] {
        chatMessages(format, notes: madeUpNotes(0..<lines)).map { vocabulary.encode($0, readsControl: true) }
    }
    var lines = 1, messages = written(1)
    while let count = messages.first?.count, count < target {
        // Fewer lines than are missing, so that the message ends close to the target.
        lines += max(1, (target - count) / 100)
        messages = written(lines)
    }
    if vocabulary.wantsStart, let start = vocabulary.bosToken, !messages.isEmpty { messages[0].insert(start, at: 0) }
    return messages
}

// MARK: - same

/// A session's chat, taken out as a caller would keep it.
private struct SavedChat {
    let tokens: [Int32]
    /// The last written token, which the model had not read and the state leaves out.
    let unread: [Int32]
    var rows: [UInt8]
    let fixed: [UInt8]

    init(_ session: any DendriteSession) throws {
        let count = session.readCount
        tokens = Array(session.tokens.prefix(count))
        unread = Array(session.tokens.dropFirst(count))
        var rows = [UInt8](repeating: 0, count: count * session.rowBytes)
        try rows.withUnsafeMutableBytes { try session.copyRows(0..<count, to: $0) }
        guard let size = session.fixedBytes(at: count) else { throw ProofFailure("no state at \(count) tokens") }
        var fixed = [UInt8](repeating: 0, count: size)
        try fixed.withUnsafeMutableBytes { try session.copyFixed(at: count, to: $0) }
        (self.rows, self.fixed) = (rows, fixed)
    }

    func restore(into session: any DendriteSession) throws {
        try rows.withUnsafeBytes { rows in
            try fixed.withUnsafeBytes { try session.restore(tokens, rows: [rows], fixed: $0) }
        }
    }
}

private extension ChatCheck {
    static func same(_ model: ChatModel, _ request: ChatCheckRequest) throws -> [String] {
        let context = request.contexts[0]
        var session = try model.open(context)
        defer { session.close() }
        let vocabulary = session.vocabulary
        // What the replies and the two further messages add to the first one is about 500 tokens.
        let messages = try chatTokenLists(model, vocabulary,
                                          firstMessage: ChatLimits.chatTokens - 4 * ChatLimits.replyTokens)
        let limit = ChatLimits.replyTokens
        func text(_ tokens: [Int32]) -> String {
            var bytes: [UInt8] = []
            for token in tokens { vocabulary.appendBytes(of: token, to: &bytes) }
            return String(decoding: bytes, as: UTF8.self)
        }
        func requireLength(_ written: [Int32], _ name: String) throws {
            guard written.count == limit else {
                throw ProofFailure("\(name): \(written.count) tokens written, not \(limit)")
            }
        }

        // (d) first: each reply after a fresh read. Its replies are the common text of every way.
        var prefixes: [[Int32]] = [], replies: [[Int32]] = [], chat: [Int32] = []
        for (index, message) in messages.enumerated() {
            chat += message
            session.rewind(to: 0)
            let written = try write(session, after: chat, greedy(limit)).tokens
            try requireLength(written, "(d) reply \(index + 1)")
            prefixes.append(chat)
            replies.append(written)
            chat += written
            print("(d) reply \(index + 1), after \(prefixes[index].count) tokens: \(text(written).debugDescription)")
        }

        /// What a way itself would have written, reply by reply.
        var own: [(way: ChatCheckRequest.Way, reply: Int, tokens: [Int32])] = []
        func follow(_ way: ChatCheckRequest.Way, _ reply: Int, after new: [Int32]) throws {
            let filter = FollowingFilter(replies[reply])
            let written = try write(session, after: new, greedy(limit), filter: filter).tokens
            try requireLength(written, "(\(way.rawValue)) reply \(reply + 1)")
            guard written == replies[reply], session.tokens == prefixes[reply] + replies[reply] else {
                throw ProofFailure("(\(way.rawValue)) reply \(reply + 1): the session does not hold the common text")
            }
            own.append((way, reply, filter.own))
        }
        /// Where a message is cut for what happens in the middle of it.
        func split(_ message: [Int32]) -> Int { max(1, message.count / 2) }

        for way in request.ways {
            session.rewind(to: 0)
            for (index, message) in messages.enumerated() {
                switch way {
                case .one:
                    try follow(way, index, after: message)
                case .checkpoint:
                    let head = split(message), rest = Array(message.dropFirst(head))
                    try read(session, Array(message.prefix(head)))
                    try session.setCheckpoint(0)
                    let kept = session.tokens.count
                    // Something else is written from here, and then forgotten.
                    let detour = vocabulary.encode(" Forget that. Count up to twenty.", readsControl: false)
                    try write(session, after: rest + detour, greedy(40))
                    let left = session.rewind(to: kept)
                    guard left == kept else { throw ProofFailure("rewind left \(left) tokens, not the \(kept) of the checkpoint") }
                    try follow(way, index, after: rest)
                case .saved, .control:
                    var rest = message
                    if index == 0 {
                        try read(session, Array(message.prefix(split(message))))
                        rest = Array(message.dropFirst(split(message)))
                    }
                    var saved = try SavedChat(session)
                    if way == .control {
                        try zeroFirstLayer(of: &saved.rows, rowBytes: session.rowBytes, layers: model.rowLayers())
                    }
                    session.close()
                    session = try model.open(context)
                    try saved.restore(into: session)
                    try follow(way, index, after: saved.unread + rest)
                }
            }
        }

        var failures: [String] = [], nearTies = 0
        for (way, reply, tokens) in own {
            let name = "(\(way.rawValue)) reply \(reply + 1)"
            let partings = try judgeReplies(own: tokens, reference: replies[reply]) { position in
                session.rewind(to: 0)
                let keeper = RowKeeper()
                try write(session, after: prefixes[reply] + replies[reply].prefix(position),
                          greedy(1, ignoresEnd: false), filter: keeper)
                return keeper.scores
            }
            if partings.isEmpty { print("\(name): the same \(tokens.count) picks as (d)") }
            for (number, parting) in partings.enumerated() {
                let what = parting.isNearTie ? "near tie" : "NOT A TIE"
                let words = [parting.own, parting.reference].map { token in
                    token.map { "\($0) \(text([$0]).debugDescription)" } ?? "none"
                }
                print(String(format: "\(name): \(number == 0 ? "parts from (d)" : "differs again") at token "
                             + "\(parting.position): its pick \(words[0]), (d)'s \(words[1]), gap %.2e, \(what)", parting.gap))
                if parting.isNearTie { nearTies += 1 } else { failures.append("\(name), token \(parting.position): no near tie") }
            }
        }
        print("near ties: \(nearTies). Every reply was written on from (d)'s text: where a way picked another token, "
            + "(d)'s was written in its place, and the two are judged in the row of a fresh read of that text.")
        print("ways judged: \(request.ways.map(\.rawValue).joined(separator: ", "))")
        return failures
    }
}

// MARK: - size

private extension ChatCheck {
    static func size(_ model: ChatModel, _ contexts: [Int]) throws -> [String] {
        var failures: [String] = []
        for context in contexts {
            func estimate(slots: Int) throws -> Int {
                switch model.engine.check(model.url, model.options(context, slots: slots)) {
                case .runs(let bytes, _): return Int(bytes)
                case .refused(let problem): throw problem
                }
            }
            // Checkpoints lie outside what Metal counts, and without slots the estimate is the GPU's part alone.
            let whole = try estimate(slots: 2), onGPU = try estimate(slots: 0)
            let before = memoryHeld().allocated
            var session: (any DendriteSession)? = try model.open(context)
            let held = Int(session?.memoryBytes ?? 0), counted = memoryHeld().allocated - before
            session?.close()
            session = nil
            let after = memoryHeld().allocated - before
            func off(_ estimate: Int, _ actual: Int) -> Double { 100 * Double(estimate - actual) / Double(actual) }
            print(String(format: "context \(context): estimate \(whole) B; memoryBytes \(held) B (estimate %+.2f %%); "
                         + "without checkpoints \(onGPU) B, Metal counts \(counted) B (estimate %+.2f %%); "
                         + "after close Metal counts \(after) B more than before",
                         off(whole, held), off(onGPU, counted)))
            if !isWithin(ChatLimits.sizeShare, whole, of: held) {
                failures.append("context \(context): the estimate is over 10 % from memoryBytes")
            }
            if !isWithin(ChatLimits.sizeShare, onGPU, of: counted) {
                failures.append("context \(context): the estimate is over 10 % from what Metal counts")
            }
        }
        return failures
    }
}

// MARK: - time

private func report(_ what: String, _ times: [Double], goal: Double? = nil) {
    let all = times.map { String(format: "%.3f", $0 * 1000) }.joined(separator: ", ")
    let middle = median(times)
    let verdict = goal.map { String(format: ", goal under %g ms: ", $0 * 1000) + (middle < $0 ? "met" : "MISSED") } ?? ""
    print(String(format: "\(what): median %.3f ms of \(times.count) (\(all))\(verdict)", middle * 1000))
}

/// How much of the file is in memory, after asking the system to drop this file's pages when `evicting`. Only this
/// file's: the Mac's caches are not purged.
private func residentShare(of url: URL, evicting: Bool) throws -> Double {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    let length = Int(try handle.seekToEnd()), page = Int(getpagesize())
    guard length > 0, let mapping = mmap(nil, length, PROT_READ, MAP_SHARED, handle.fileDescriptor, 0),
          mapping != MAP_FAILED else { throw ProofFailure("the file cannot be mapped") }
    defer { munmap(mapping, length) }
    if evicting { msync(mapping, length, MS_INVALIDATE) }
    var states = [CChar](repeating: 0, count: (length + page - 1) / page)
    guard mincore(mapping, length, &states) == 0 else { throw ProofFailure("the system does not say what is in memory") }
    return Double(states.count { Int32($0) & MINCORE_INCORE != 0 }) / Double(states.count)
}

private extension ChatCheck {
    static func time(_ model: ChatModel, _ request: ChatCheckRequest) throws -> [String] {
        let context = request.contexts[0], runs = request.runs, measures = request.measures
        // 8000 tokens, and fewer only where the context that was asked for does not hold them and a reply.
        let length = min(8000, context - 400), mark = length - min(2000, length / 2)
        guard length >= 200 else { throw ProofFailure("--part time takes a context of at least 600 tokens") }
        var failures: [String] = []
        if measures.contains(.check) {
            let times = try (0..<runs).map { _ in
                try seconds {
                    if case .refused(let problem) = model.engine.check(model.url, model.options(context)) { throw problem }
                }
            }
            report("check", times, goal: 0.1)
        }
        if measures.contains(.open) { try timeOpen(model, context, runs) }
        if measures.contains(.rewind) || measures.contains(.copy) || measures.contains(.second) {
            let session = try model.open(context)
            defer { session.close() }
            if measures.contains(.rewind) || measures.contains(.copy) {
                let tokens = try madeUpTokens(length, session.vocabulary)
                try read(session, Array(tokens.prefix(mark)))
                try session.setCheckpoint(0)
                try read(session, Array(tokens.dropFirst(mark)))
                if measures.contains(.rewind) { failures += try timeRewind(session, tokens, mark: mark, runs) }
                if measures.contains(.copy) { try timeCopy(session, runs) }
            }
            if measures.contains(.second) {
                session.rewind(to: 0)
                try timeSecond(model, session, length, runs)
            }
        }
        if measures.contains(.scoring) { try timeScoring(model, length, runs) }
        return failures
    }

    static func timeOpen(_ model: ChatModel, _ context: Int, _ runs: Int) throws {
        func open() throws -> (seconds: Double, progress: String) {
            var progress: [(Double, Double)] = []
            var session: (any DendriteSession)?
            let start = DispatchTime.now().uptimeNanoseconds
            func elapsed() -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9 }
            session = try model.open(context) {
                progress.append((elapsed(), $0))
                return true
            }
            let took = elapsed()
            session?.close()
            session = nil
            return (took, progress.map { String(format: "%.2f at %.2f s", $0.1, $0.0) }.joined(separator: ", "))
        }
        print(String(format: "share of the file in memory before opening: %.0f %%",
                     100 * (try residentShare(of: model.url, evicting: false))))
        let opened = try (0..<runs).map { _ in try open() }
        report("open, file in memory", opened.map(\.seconds))
        print("onProgress, first and last open: \(opened.first?.progress ?? "") | \(opened.last?.progress ?? "")")
        let left = try residentShare(of: model.url, evicting: true)
        guard left < 0.05 else {
            print(String(format: "open, cold file: not measured, %.0f %% of the file stays in memory without purging "
                         + "the Mac's caches", 100 * left))
            return
        }
        let cold = try open()
        print(String(format: "open, cold file (%.1f %% of it in memory before): %.3f s; onProgress: ", 100 * left,
                     cold.seconds) + cold.progress)
    }

    /// The session has read `tokens` and has a checkpoint at `mark`, if the model keeps any.
    static func timeRewind(_ session: any DendriteSession, _ tokens: [Int32], mark: Int,
                           _ runs: Int) throws -> [String] {
        let end = tokens.count, over = end - mark
        var set: [Double] = [], back: [Double] = [], far: [Double] = [], failures: [String] = []
        for _ in 0..<runs {
            set.append(try seconds { try session.setCheckpoint(1) })
            try read(session, Array(tokens.prefix(32)))
            var left = 0
            back.append(seconds { left = session.rewind(to: end) })
            if left != end { failures.append("rewind to the checkpoint at \(end) left \(left)") }
            far.append(seconds { left = session.rewind(to: mark) })
            if left != mark { failures.append("rewind over \(over) tokens left \(left), not \(mark)") }
            try read(session, Array(tokens.dropFirst(left)))
        }
        let plain = session.rewindsFreely
        report("set a checkpoint at \(end) tokens\(plain ? " (nothing to do for this model)" : "")", set,
               goal: plain ? nil : 0.05)
        report("\(plain ? "rewind over 32 tokens" : "return to a checkpoint")", back, goal: plain ? 0.001 : 0.05)
        report("rewind over \(over) tokens, \(end) to \(mark)", far, goal: plain ? 0.001 : 0.05)
        return failures
    }

    static func timeCopy(_ session: any DendriteSession, _ runs: Int) throws {
        let count = session.readCount, tokens = Array(session.tokens.prefix(count))
        guard let size = session.fixedBytes(at: count) else { throw ProofFailure("no state at \(count) tokens") }
        // Touched before, so that the copy is timed and not the system handing out the memory.
        var rows = [UInt8](repeating: 1, count: count * session.rowBytes), fixed = [UInt8](repeating: 1, count: size)
        var copy: [Double] = [], restore: [Double] = []
        for _ in 0..<runs {
            copy.append(try seconds {
                try rows.withUnsafeMutableBytes { try session.copyRows(0..<count, to: $0) }
                try fixed.withUnsafeMutableBytes { try session.copyFixed(at: count, to: $0) }
            })
            restore.append(try seconds {
                try rows.withUnsafeBytes { rows in
                    try fixed.withUnsafeBytes { try session.restore(tokens, rows: [rows], fixed: $0) }
                }
            })
        }
        let what = String(format: "%d rows of \(session.rowBytes) B and \(size) B, %.2f GB", count,
                          Double(rows.count + size) / 1e9)
        report("copy \(what)", copy, goal: 0.5)
        report("restore \(what)", restore, goal: 0.5)
    }

    static func timeSecond(_ model: ChatModel, _ session: any DendriteSession, _ length: Int, _ runs: Int) throws {
        let messages = try chatTokenLists(model, session.vocabulary, firstMessage: length - ChatLimits.replyTokens)
        try write(session, after: messages[0], greedy(ChatLimits.replyTokens))
        try session.setCheckpoint(0)
        let kept = session.readCount, unread = Array(session.tokens.dropFirst(kept))
        let new = unread + messages[2]
        var times: [Double] = [], readTokens: [Int] = []
        for _ in 0..<runs {
            let left = session.rewind(to: kept)
            guard left == kept else { throw ProofFailure("rewind left \(left) tokens, not \(kept)") }
            var read = 0
            times.append(try seconds { read = try write(session, after: new, greedy(1)).result.readTokens })
            readTokens.append(read)
        }
        report("second message after \(kept + unread.count) tokens, to its first token", times)
        let most = new.count + 512
        print("it read \(readTokens) tokens; \(new.count) are new (goal: at most one step more, \(most)): "
            + (readTokens.allSatisfy { $0 <= most } ? "met" : "MISSED"))
    }

    /// What scoring the last row of every reading step costs. The interface has no switch for it, and `speed` scores
    /// every step's last row too, so this takes the model itself: the same tokens in the same steps, in turns.
    static func timeScoring(_ model: ChatModel, _ length: Int, _ runs: Int) throws {
        let tokens: [Int32]
        do {
            let session = try model.open(length)
            defer { session.close() }
            tokens = try madeUpTokens(length, session.vocabulary)
        }
        let engine = try openModel(gpu: GPU(), file: model.file, contextTokens: length)
        func reading(scoringEveryStep: Bool) throws -> Double {
            engine.reset()
            return try seconds {
                for start in stride(from: 0, to: tokens.count, by: engine.maxRows) {
                    let end = min(start + engine.maxRows, tokens.count)
                    let step = try engine.step(Array(tokens[start..<end]),
                                               scores: scoringEveryStep || end == tokens.count ? .last : .none)
                    // The last pick is read, so that the work is waited for in both ways alike.
                    if end == tokens.count { _ = step.topTokens[0] }
                    try engine.settle()
                }
            }
        }
        _ = try reading(scoringEveryStep: true)
        var every: [Double] = [], last: [Double] = []
        for run in 0..<runs {
            for scoring in run.isMultiple(of: 2) ? [true, false] : [false, true] {
                if scoring { every.append(try reading(scoringEveryStep: true)) }
                if !scoring { last.append(try reading(scoringEveryStep: false)) }
            }
        }
        report("\(length) tokens read, the last row of every step scored (as the session reads)", every)
        report("\(length) tokens read, only the last step scored", last)
        let steps = (tokens.count + engine.maxRows - 1) / engine.maxRows
        print(String(format: "scoring costs %+.2f %% of the reading, %.2f ms a step", 100 * (median(every) / median(last) - 1),
                     (median(every) - median(last)) * 1000 / Double(steps - 1)))
    }
}
