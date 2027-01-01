@testable import Dendrite
import DendriteTestSupport
import Foundation
import Testing

/// A model's file that is shortened while a session has it open, as when its drive goes away. Each test runs in a
/// process of its own, where touching a page that is gone shows as a failure and ends nothing else.
private enum Child {
    private struct Failure: Error, CustomStringConvertible {
        let description: String
    }

    private static func require(_ holds: Bool, _ reason: @autoclosure () -> String) throws {
        guard holds else { throw Failure(description: reason()) }
    }

    private static func say(_ line: String) {
        print(line)
        fflush(stdout)
    }

    private static func report(_ kind: Kind, steady: Bool = false,
                               _ body: (ModelFileOnDisk) throws -> Void) {
        do {
            let model = try ModelFileOnDisk(kind, steady: steady)
            // For the parent to remove, should this process end here.
            say("file \(model.url.path)")
            try body(model)
            say("passed")
        } catch {
            say("FAILED: \(error)")
        }
    }

    private static func problem(_ body: () throws -> Void) throws -> DendriteProblem {
        do {
            try body()
        } catch let problem as DendriteProblem {
            return problem
        }
        throw Failure(description: "nothing is thrown")
    }

    /// The session is as the interface says after a problem of the file, and can be closed.
    private static func requireEmptied(_ session: MetalSession, after found: DendriteProblem,
                                       of model: ModelFileOnDisk, held: Int64) throws {
        try require(found.kind == .file && !found.reason.contains("/"), "\(found.kind): \(found.reason)")
        try require(session.tokens.isEmpty && session.readCount == 0, "tokens \(session.tokens.count)")
        try require(session.memoryBytes == held && session.contextTokens == 400, "the session changed")
        let again = try problem { try session.readAll(madeUp(3)) }
        try require(again == found, "again: \(again.kind) \(again.reason)")
        try require(session.rewind(to: 5) == 0, "rewind")
        session.close()
        try require(mappings(of: model.url) == 0, "the file is still mapped")
    }

    /// All of the file goes, and the next call reads.
    static func shortened(_ kind: Kind) {
        report(kind) { model in
            let session = try model.open()
            try session.readAll(madeUp(8))
            try session.setCheckpoint(0)
            let held = session.memoryBytes
            try require(truncate(model.url.path, 0) == 0, "not shortened")
            let found = try problem { try session.readAll(madeUp(8, from: 8)) }
            say("\(kind): \(found.kind): \(found.reason)")
            try requireEmptied(session, after: found, of: model, held: held)
        }
    }

    /// It goes while a reply is written: the next step, or the draft before it, finds out.
    static func shortenedWhileWriting(_ kind: Kind) {
        report(kind, steady: true) { model in
            let session = try model.open()
            let held = session.memoryBytes
            var written = 0, shortened = false
            let found = try problem {
                _ = try session.write(after: letters("xa"), greedy(60), filter: nil, onStep: { _ in true }) { _ in
                    written += 1
                    if written == 20 { shortened = truncate(model.url.path, 0) == 0 }
                    return true
                }
            }
            say("\(kind) while writing: \(written) written, \(found.kind): \(found.reason)")
            try require(shortened, "not shortened")
            try requireEmptied(session, after: found, of: model, held: held)
        }
    }
}

/// What the child said, and that it got to its end. Removes its file where the child did not come to do so.
private func judge(_ result: ExitTest.Result?) {
    guard let result else { return }
    let text = String(decoding: result.standardOutputContent, as: UTF8.self)
    print(text)
    #expect(text.contains("passed\n") && !text.contains("FAILED"), "\(text)")
    for line in text.split(separator: "\n") where line.hasPrefix("file ") && line.hasSuffix(".gguf") {
        try? FileManager.default.removeItem(atPath: String(line.dropFirst(5)))
    }
}

@Suite(.enabled(if: sessionsRun))
struct FileGoneTests {
    @Test func aPlainModelsFileGoes() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Child.shortened(.plain)
        })
    }

    @Test func theFileOfAModelWithRunningStateGoes() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Child.shortened(.qwen)
        })
    }

    @Test func theFileOfAGuessingModelGoes() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Child.shortened(.guessing)
        })
    }

    @Test func aPlainModelsFileGoesWhileItWrites() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Child.shortenedWhileWriting(.plain)
        })
    }

    @Test func theFileOfAGuessingModelGoesWhileItWrites() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Child.shortenedWhileWriting(.guessing)
        })
    }
}
