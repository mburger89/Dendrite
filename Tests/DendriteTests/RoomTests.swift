@testable import Dendrite
import DendriteGGUF
import DendriteMetal
import DendriteTestSupport
import Foundation
import Metal
import Testing

private let options = DendriteOptions(contextTokens: 100)
/// What the app holds besides, and the room that the limit leaves it: half of that.
private let other = 64 << 20

/// The tiny plain model as a file, and a limit that it fits alone, but not beside `other` bytes.
private func model() throws -> (url: URL, limit: Int) {
    let url = try TinyLlama(.llama).withVocabulary().write()
    let support = try Support(file: GGUFFile(url: url), options: options, gpu: GPU())
    return (url, support.gpuBytes + other / 2)
}

private func buffer() throws -> any MTLBuffer {
    try #require(MTLCreateSystemDefaultDevice()?.makeBuffer(length: other, options: .storageModePrivate))
}

/// A model for which there is no room beside what the process holds is refused before its file is read in.
@Suite(.enabled(if: sessionsRun))
struct RoomTests {
    @Test func aModelWithoutRoomIsRefusedBeforeItIsReadIn() throws {
        let (url, limit) = try model()
        defer { try? FileManager.default.removeItem(at: url) }
        let held = try buffer()
        var values: [Double] = []
        let problem = thrown {
            _ = try OpenedModel(url, options, workingSetLimit: limit) {
                values.append($0)
                return true
            }
        }
        #expect(problem?.kind == .memory && values == [0], "\(values)")
        #expect(problem?.reason.contains("already holds") == true, "\(problem?.reason ?? "")")
        withExtendedLifetime(held) {}
    }

    /// What was let go a moment before may still be counted. In a process of its own, where nothing else holds memory.
    @Test func memoryThatGoesWithinAMomentIsWaitedFor() async {
        await #expect(processExitsWith: .success) {
            let (url, limit) = try model()
            defer { try? FileManager.default.removeItem(at: url) }
            nonisolated(unsafe) var held: (any MTLBuffer)? = try buffer()
            Thread {
                Thread.sleep(forTimeInterval: 0.3)
                held = nil
            }.start()
            _ = try OpenedModel(url, options, workingSetLimit: limit) { _ in true }
            #expect(held == nil)
        }
    }
}
