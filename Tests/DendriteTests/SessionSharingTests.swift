@testable import Dendrite
import Foundation
import Testing

/// Sessions beside each other, and one that changes threads between calls.
@Suite(.enabled(if: sessionsRun))
struct SessionSharingTests {
    /// Two turns of a chat, the second reading behind the first.
    private func turns(_ start: Int) -> [[Int32]] { [madeUp(30, from: start), madeUp(5, from: start + 300)] }

    @Test(arguments: [(Kind.plain, Kind.plain), (.plain, .qwen), (.qwen, .guessing), (.guessing, .guessing)])
    func twoSessionsUsedInTurnGiveWhatEachGivesAlone(first: Kind, second: Kind) throws {
        let models = [try ModelFileOnDisk(first), try ModelFileOnDisk(second)]
        let prompts = [turns(0), turns(1000)]
        let sessions = try models.map { try $0.open() }
        var together: [[[Int32]]] = [[], []]
        for turn in 0..<2 {
            for index in 0..<2 {
                together[index].append(try sessions[index].reply(after: prompts[index][turn], greedy(8)).tokens)
            }
        }
        for index in 0..<2 {
            let alone = try models[index].open()
            var sequence: [Int32] = []
            for turn in 0..<2 {
                sequence += prompts[index][turn]
                let reply = try alone.reply(after: prompts[index][turn], greedy(8)).tokens
                #expect(try samePicks(together[index][turn], reply, after: sequence, of: models[index]),
                        "session \(index), turn \(turn): \(together[index][turn]) \(reply)")
                // At a near tie the two may part, and what follows is another chat.
                guard together[index][turn] == reply else { break }
                sequence += reply
            }
        }
    }

    @Test(arguments: Kind.allCases)
    func aSessionIsUsedFromOneThreadAfterAnother(kind: Kind) throws {
        let model = try ModelFileOnDisk(kind)
        nonisolated(unsafe) let session = try model.open()
        /// Runs `body` on a thread of its own and waits for it.
        func onAThread(_ body: @escaping @Sendable () -> Void) {
            let done = DispatchSemaphore(value: 0)
            Thread {
                body()
                done.signal()
            }.start()
            done.wait()
        }
        nonisolated(unsafe) var replies: [[Int32]] = [], problem: (any Error)?
        for turn in turns(0) {
            onAThread {
                do {
                    replies.append(try session.reply(after: turn, greedy(8)).tokens)
                } catch {
                    problem = error
                }
            }
        }
        onAThread { session.close() }
        #expect(problem == nil && replies.count == 2, "\(String(describing: problem))")
        let alone = try model.open()
        let first = try alone.reply(after: turns(0)[0], greedy(8)).tokens
        #expect(try samePicks(replies.first ?? [], first, after: turns(0)[0], of: model))
        if replies.first == first {
            let second = try alone.reply(after: turns(0)[1], greedy(8)).tokens
            #expect(try samePicks(replies.last ?? [], second, after: turns(0)[0] + first + turns(0)[1], of: model))
        }
    }
}
