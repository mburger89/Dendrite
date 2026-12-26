import Foundation
import Testing
@testable import dendrite_check

/// `capture` refuses a saved state that the steps before it cannot have left behind.
@Suite struct StateCheckTests {
    private let root = FileManager.default.temporaryDirectory.appendingPathComponent("statecheck-\(UUID().uuidString)")

    private func make(_ name: String, _ tensors: [String: ([Int], [Float])]) throws -> CapturedCase {
        let directory = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var index = CaseIndex(case: name, rows: 4, depth: 0, tokens: [], positions: [], logitRows: [], tensors: [:])
        for (file, (shape, values)) in tensors {
            try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("\(file).f32")) }
            index.tensors[file] = .init(shape: shape)
        }
        try JSONEncoder().encode(index).write(to: directory.appendingPathComponent("index.json"))
        return try CapturedCase(directory)
    }

    /// 1/3 is not an f16 number, so a key stored as f16 differs from the computed one.
    private let keys: [Float] = [1.0 / 3, 2.0 / 3, 1, 2]
    private var stored: [Float] { keys.map { Float(Float16($0)) } }

    private func first() throws -> CapturedCase {
        try make("c512", [
            "3.k": ([4, 1, 1], keys), "3.v": ([4, 1, 1], keys), "64.k": ([4, 1, 1], keys), "64.v": ([4, 1, 1], keys),
            "0.qkv": ([4, 1], [1, 2, 3, 4]), "0.state_out": ([2], [5, 6]),
        ])
    }

    private func second(k: [Float]? = nil, conv: [Float] = [2, 3, 4], recurrent: [Float] = [5, 6]) throws -> CapturedCase {
        try make("c5", [
            "3.state_k": ([4, 1, 1], k ?? stored), "3.state_v": ([4, 1, 1], stored),
            "64.state_k": ([4, 1, 1], stored), "64.state_v": ([4, 1, 1], stored),
            "0.state_conv": ([3, 1], conv), "0.state_recurrent": ([2], recurrent),
        ])
    }

    @Test func theStateLeftBehindIsAccepted() throws {
        defer { try? FileManager.default.removeItem(at: root) }
        try checkState(second(), after: [first()], guessingLayer: 64)
    }

    @Test(arguments: ["keys", "conv", "recurrent"])
    func anyOtherStateIsRefused(wrong: String) throws {
        defer { try? FileManager.default.removeItem(at: root) }
        let before = try first()
        let saved = switch wrong {
        case "keys": try second(k: keys)
        case "conv": try second(conv: [1, 2, 3])
        default: try second(recurrent: [5, 7])
        }
        #expect(throws: CheckError.self) { try checkState(saved, after: [before], guessingLayer: 64) }
    }
}
