@testable import Dendrite
import DendriteMetal
import DendriteTestSupport
import Foundation
import Metal
import Testing

/// A GPU that fails from the moment it is told to.
private final class Fault {
    var fails = false

    func stream(_ gpu: GPU) throws -> CommandStream {
        try CommandStream(gpu: gpu) { _, _ in
            if self.fails { throw GPUError.execution("injected") }
        }
    }
}

/// What the interface says of errors, of closing and of calls from inside a closure.
@Suite(.enabled(if: sessionsRun))
struct SessionErrorTests {
    /// Every call after a problem of the GPU but `close` and `vocabulary`: the same problem, or an empty value.
    private func expectBroken(_ session: MetalSession, _ problem: DendriteProblem?, freely: Bool, context: Int = 400,
                              sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(thrown { try session.readAll(madeUp(2)) } == problem, sourceLocation: sourceLocation)
        #expect(thrown { try session.readAll([]) } == problem, sourceLocation: sourceLocation)
        #expect(thrown { try session.reply(after: madeUp(2), greedy(2)) } == problem, sourceLocation: sourceLocation)
        #expect(thrown { try session.setCheckpoint(0) } == problem, sourceLocation: sourceLocation)
        #expect(session.tokens.isEmpty && session.readCount == 0 && session.rewind(to: 3) == 0,
                sourceLocation: sourceLocation)
        // The model is held until `close`, and says so.
        #expect(session.memoryBytes > 0 && session.contextTokens == context && session.rewindsFreely == freely,
                sourceLocation: sourceLocation)
        #expect(session.vocabulary.count == 9000, sourceLocation: sourceLocation)
        session.close()
        #expect(thrown { try session.readAll([]) }?.kind == .misuse, sourceLocation: sourceLocation)
    }

    @Test(arguments: Kind.allCases, [true, false])
    func point13_anInjectedGPUErrorEmptiesTheSession(kind: Kind, writing: Bool) throws {
        let model = try ModelFileOnDisk(kind, steady: true), fault = Fault()
        let session = try model.open(gpu: GPU(), stream: fault.stream)
        try session.readAll(letters("xa"))
        try session.setCheckpoint(1)
        fault.fails = true
        let problem = thrown {
            if writing { try session.reply(after: letters("b"), greedy(9)) } else { try session.readAll(letters("b")) }
        }
        #expect(problem?.kind == .gpu)
        fault.fails = false
        expectBroken(session, problem, freely: kind.rewindsFreely)
        #expect(try model.open().reply(after: letters("xa"), greedy(4)).tokens == letters("bcda"))
    }

    /// The first thing after the first token is a round: the guessing layer's draft, or the step of a copy.
    @Test(arguments: Kind.allCases)
    func point13_aGPUErrorWhileGuessingCounts(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true), fault = Fault()
        let session = try model.open(gpu: GPU(), stream: fault.stream)
        var written: [Int32] = []
        let problem = thrown {
            _ = try session.write(after: letters("abcdabcda"), greedy(20), filter: nil, onStep: { _ in true }) {
                written.append($0)
                fault.fails = true
                return true
            }
        }
        #expect(problem?.kind == .gpu && written.count == 1)
        expectBroken(session, problem, freely: kind.rewindsFreely)
    }

    /// Scores that are no numbers show in `read` already, so that such a state is never kept.
    @Test(arguments: Kind.allCases)
    func scoresThatAreNoNumbersShowInRead(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind, steady: true) { $0["output_norm.weight"]?[0] = .nan }
        for count in [2, 600] {
            let session = try model.open(context: 700)
            let problem = thrown { try session.readAll(madeUp(count)) }
            #expect(problem?.kind == .gpu)
            expectBroken(session, problem, freely: kind.rewindsFreely, context: 700)
        }
        let written = try model.open()
        #expect(thrown { try written.reply(after: madeUp(2), greedy(0)) }?.kind == .gpu)
    }

    @Test(arguments: Kind.allCases)
    func whatIsFoundBeforeReadingChangesNothing(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        let session = try model.open(context: 30, slots: 2)
        let (written, _) = try session.reply(after: madeUp(10), greedy(3))
        try session.setCheckpoint(1)
        for bad: Int32 in [-1, 9000, .max, .min] {
            #expect(thrown { try session.readAll([1, bad]) }?.kind == .misuse)
            #expect(thrown { try session.reply(after: [bad], greedy(3)) }?.kind == .misuse)
        }
        for slot in [-1, 2, .max] {
            #expect(thrown { try session.setCheckpoint(slot) }?.kind == .misuse)
        }
        #expect(thrown { try session.readAll(madeUp(18)) }?.kind == .context)
        #expect(session.tokens == madeUp(10) + written && session.readCount == 12)
        session.rewind(to: 0)
        #expect(thrown { try model.open(slots: 0).setCheckpoint(0) }?.kind == .misuse)
    }

    /// The design review's point: a closure that calls the session it was called from.
    @Test(arguments: Kind.allCases, ["onStep", "onToken", "filter", "read"])
    func aCallFromInsideAClosureIsRefused(kind: Kind, from: String) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open()
        try session.readAll(letters("x"))
        var calls = 0
        func inside() {
            calls += 1
            let before = session.tokens
            #expect(thrown { try session.readAll(letters("a")) }?.kind == .misuse)
            #expect(thrown { try session.reply(after: letters("a"), greedy(1)) }?.kind == .misuse)
            #expect(thrown { try session.setCheckpoint(0) }?.kind == .misuse)
            #expect(session.rewind(to: 0) == before.count && session.tokens == before)
        }
        if from == "read" {
            #expect(try session.read(letters("abcd")) { _ in inside(); return true })
            #expect(session.tokens == letters("xabcd"))
        } else {
            let rules = Rules { _ in nil }
            if from == "filter" { rules.inside = inside }
            var written: [Int32] = []
            let result = try session.write(after: letters("a"), greedy(12), filter: rules, onStep: { _ in
                if from == "onStep" { inside() }
                return true
            }, onToken: {
                written.append($0)
                if from == "onToken" { inside() }
                return true
            })
            #expect(result.end == .limit && written == letters("bcdabcdabcda"))
            #expect(session.tokens == letters("xa") + written)
        }
        #expect(calls > 0)
    }

    private func expectClosed(_ session: MetalSession, sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(session.tokens.isEmpty && session.readCount == 0 && session.memoryBytes == 0,
                sourceLocation: sourceLocation)
        #expect(session.contextTokens == 0 && session.rewind(to: 0) == 0 && !session.rewindsFreely,
                sourceLocation: sourceLocation)
        for body in [{ _ = try session.readAll(madeUp(1)) }, { _ = try session.readAll([]) },
                     { _ = try session.reply(after: madeUp(1), greedy(1)) }, { try session.setCheckpoint(0) }] {
            #expect(thrown(body)?.kind == .misuse, sourceLocation: sourceLocation)
        }
        #expect(session.vocabulary.encode("a", readsControl: true) == letters("a"), sourceLocation: sourceLocation)
    }

    @Test(arguments: Kind.allCases)
    func point10_aClosedSessionGivesEmptyValues(kind: Kind) throws {
        let session = try ModelFileOnDisk(kind).open()
        try session.reply(after: madeUp(5), greedy(3))
        session.close()
        session.close()
        expectClosed(session)
    }

    /// The design review's point: `close` from inside a closure takes effect when the running call returns.
    @Test(arguments: Kind.allCases, ["onStep", "onToken", "filter", "read"])
    func closeFromInsideAClosureStopsTheCall(kind: Kind, from: String) throws {
        let model = try ModelFileOnDisk(kind, steady: true)
        let session = try model.open(context: 1500)
        func close() {
            session.close()
            session.close()
            // Not before the running call returns.
            #expect(session.contextTokens == 1500 && session.memoryBytes > 0)
        }
        if from == "read" {
            var asked = 0
            #expect(try !session.read(madeUp(1200)) { _ in
                asked += 1
                close()
                return true
            })
            #expect(asked == 1)
        } else {
            let rules = Rules { _ in nil }
            if from == "filter" { rules.inside = close }
            var given = 0
            let result = try session.write(after: letters("xa"), greedy(30), filter: rules, onStep: { _ in
                if from == "onStep" { close() }
                return true
            }, onToken: { _ in
                given += 1
                if from == "onToken" { close() }
                return true
            })
            #expect(result.end == .stopped && result.writtenTokens == given && given <= 1)
        }
        expectClosed(session)
    }

    /// A close asked from a closure is done also where the running call then throws.
    @Test(arguments: Kind.allCases)
    func closeFromInsideAClosureOfACallThatFails(kind: Kind) throws {
        let session = try ModelFileOnDisk(kind, steady: true).open()
        let rules = Rules { _ in [] }
        rules.inside = { session.close() }
        #expect(thrown { try session.reply(after: letters("xa"), greedy(3), filter: rules) }?.kind == .misuse)
        expectClosed(session)
    }
}

/// What is left after sessions have gone, each way of letting one go. In a process of its own: see
/// MemorySupport.swift. No renewal of the residency set is checked here, as a session does not show it: OpenTests
/// does.
private enum Gone: CaseIterable {
    case closed, letGo, closedFromAClosure

    private struct Failure: Error, CustomStringConvertible {
        let description: String
    }

    private static func require(_ holds: Bool, _ reason: @autoclosure () -> String) throws {
        guard holds else { throw Failure(description: reason()) }
    }

    /// Returns after a failure too, so that the model's file is removed.
    static func run(_ kind: Kind, leak: Leak = .none) {
        do {
            let model = try ModelFileOnDisk(kind, steady: true)
            guard let device = MTLCreateSystemDefaultDevice() else { return try require(false, "no GPU") }
            // What the first chat of the process compiles stays: everything is measured from after it.
            do {
                let session = try model.open()
                try session.reply(after: letters("xa"), greedy(12))
                session.close()
            }
            let before = device.currentAllocatedSize
            var leaking = Leaking(leak)
            for way in allCases {
                try check(way, of: model, device: device, before: before, leaking: &leaking)
            }
            print("passed")
        } catch {
            print("FAILED: \(error)")
        }
    }

    /// Twenty sessions that go this way.
    private static func check(_ way: Gone, of model: ModelFileOnDisk, device: any MTLDevice, before: Int,
                              leaking: inout Leaking) throws {
        var after: [Int] = [], held = 0
        for round in 1...20 {
            let gpu = try GPU()
            gpu.residents = []
            weak var gone: MetalSession?
            var residents: [Resident] = []
            /// Nothing of the model is left, whether or not the session is.
            func requireNothingOfTheModel() throws {
                try require(settles { residents.allSatisfy { $0.object == nil } },
                            "\(way) round \(round): \(residents.count { $0.object != nil }) of "
                                + "\(residents.count) residents live on")
                try require(mappings(of: model.url) == 0, "\(way) round \(round): the file is still mapped")
            }
            do {
                let session = try model.open(gpu: gpu)
                gone = session
                try session.reply(after: letters("xa"), greedy(12))
                residents = gpu.residents ?? []
                held = residents.reduce(0) { $0 + $1.bytes }
                try require(residents.count > 1 && mappings(of: model.url) > 0, "\(way): no residents are noted")
                let open = device.currentAllocatedSize
                try require(open >= before + held / 2, "\(way): the model is not counted: \(open)")
                leaking.keep(of: residents, device: device)
                switch way {
                case .closed: session.close()
                case .letGo: break
                case .closedFromAClosure:
                    _ = try session.read(letters("a")) { _ in
                        session.close()
                        return true
                    }
                }
                // While the session is still held.
                if way != .letGo { try requireNothingOfTheModel() }
            }
            try require(gone == nil, "\(way): the session lives on")
            try requireNothingOfTheModel()
            _ = settles { device.currentAllocatedSize <= before + held / 2 }
            after.append(device.currentAllocatedSize)
        }
        print("\(model.kind) \(way): before \(before), held \(held), after \(after)")
        if let reason = heldOn(after, before: before, model: held) { try require(false, "\(way): \(reason)") }
    }
}

@Suite(.enabled(if: sessionsRun))
struct SessionMemoryTests {
    private func said(_ result: ExitTest.Result?) -> String {
        String(decoding: result?.standardOutputContent ?? [], as: UTF8.self)
    }

    private func judge(_ result: ExitTest.Result?) {
        guard let result else { return }
        let text = said(result)
        print(text)
        #expect(text.contains("passed\n") && !text.contains("FAILED"), "\(text)")
    }

    @Test func point10_aPlainSessionThatIsGoneHoldsNothing() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) { Gone.run(.plain) })
    }

    @Test func point10_aSessionWithRunningStateThatIsGoneHoldsNothing() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) { Gone.run(.qwen) })
    }

    @Test func point10_aGuessingSessionThatIsGoneHoldsNothing() async {
        judge(await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) { Gone.run(.guessing) })
    }

    /// The checks above find what a child keeps on purpose.
    @Test func point10_aBufferKeptFromASessionIsFound() async {
        let result = await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Gone.run(.plain, leak: .resident)
        }
        #expect(said(result).contains("FAILED: closed round 1: 1 of"), "\(said(result))")
    }

    @Test func point10_aPageKeptEachSessionIsFound() async {
        let result = await #expect(processExitsWith: .success, observing: [\.standardOutputContent]) {
            Gone.run(.plain, leak: .page)
        }
        #expect(said(result).contains("FAILED: closed: it grows"), "\(said(result))")
    }
}
