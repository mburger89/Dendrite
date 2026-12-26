import Foundation
import llama
import Testing
@testable import dendrite_check

/// Each rebuilt piece, fed what llama.cpp's model was fed, must give what the model gave. Needs the model file and the
/// values `dendrite-check capture` saved.
private let model = ProcessInfo.processInfo.environment["DENDRITE_MODEL"]
private let captures = ProcessInfo.processInfo.environment["DENDRITE_CAPTURES"]

private let hasGuessingLayer = model.map { (try? ModelShape(path: $0).guessingLayer) != nil } ?? false

@Suite(.serialized, .enabled(if: model != nil && captures != nil))
struct LayerGraphTests {
    private func captured(_ name: String) throws -> CapturedCase {
        try CapturedCase(URL(fileURLWithPath: captures!).appendingPathComponent(name))
    }

    private func check(_ results: [String: [Float]], _ saved: CapturedCase) throws {
        #expect(!results.isEmpty)
        for (name, values) in results.sorted(by: { $0.key < $1.key }) {
            let error = relativeError(values, try saved.values(name))
            print("\(saved.index.case) \(name): \(error)")
            #expect(error <= 1e-5, "\(saved.index.case) \(name)")
        }
    }

    @Test(arguments: ["c512", "c5", "c1", "r5"])
    func deltaNet(name: String) throws {
        let saved = try captured(name)
        try check(Replay(modelPath: model!).deltaNet(saved), saved)
    }

    @Test(arguments: ["c512", "c5", "c1", "r5"])
    func attention(name: String) throws {
        let saved = try captured(name)
        try check(Replay(modelPath: model!).attention(saved), saved)
    }

    @Test(.enabled(if: hasGuessingLayer), arguments: ["c512", "c5", "c1", "r5"])
    func mtp(name: String) throws {
        let saved = try captured(name)
        try check(Replay(modelPath: model!).mtp(saved), saved)
    }

    @Test(arguments: ["c512", "c5", "c1", "r5"])
    func output(name: String) throws {
        let saved = try captured(name)
        try check(Replay(modelPath: model!).output(saved), saved)
    }
}
