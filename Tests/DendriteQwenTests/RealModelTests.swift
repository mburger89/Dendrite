import Accelerate
import Foundation
import Metal
import Testing
import DendriteGGUF
import DendriteMetal
@testable import DendriteQwen

private let environment = ProcessInfo.processInfo.environment
/// The other tests with the model file map single layers; this one holds all of it, so it has to be asked for.
private var haveCaptures: Bool {
    environment["DENDRITE_MODEL"] != nil && environment["DENDRITE_CAPTURES"] != nil
        && environment["DENDRITE_WHOLE_MODEL"] == "1"
}

private struct Case {
    struct Index: Decodable {
        let rows: Int
        let tokens: [Int32]
        let logitRows: [Int]
    }

    let folder: URL
    let index: Index

    init(_ name: String) throws {
        folder = URL(filePath: environment["DENDRITE_CAPTURES"] ?? "").appending(path: name)
        index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: folder.appending(path: "index.json")))
    }

    func floats(_ name: String) throws -> [Float] {
        let data = try Data(contentsOf: folder.appending(path: "\(name).f32"))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}

private func relativeError(_ ours: [Float], _ reference: [Float]) -> Float {
    guard ours.count == reference.count else { return .infinity }
    let difference = vDSP.sumOfSquares(vDSP.subtract(ours, reference))
    return (difference / max(vDSP.sumOfSquares(reference), .leastNormalMagnitude)).squareRoot()
}

/// The whole 27B against llama.cpp's captures (Tools/Check/CAPTURES.md): the embedding, layers 0, 3 and 63, the scores
/// and the best token, read from empty as the captures were. Nothing of layer 31 was captured. It needs the memory for
/// the whole model: set DENDRITE_WHOLE_MODEL=1, and only when there is room.
@Suite(.enabled(if: haveCaptures), .serialized) struct RealModelTests {
    /// What the test's layers are compared with: (the rows after this layer, the captured name, the relative error
    /// allowed). The embedding is a table read and has to be exact. Layers 0 and 3 are held to the plan's 1e-3
    /// (measured at most 8.9e-4). After 63 layers the differences to llama.cpp's arithmetic have added up
    /// (measured 1.9e-3 there and 1.5e-3 in the scores), hence 3e-3: whether that is good enough is decided by the
    /// acceptance test of the whole model's answers (Task 3 of the plan), not here.
    private static let layers: [(Int, String, Float)] = [
        (-1, "0.input", 0), (0, "0.output", 1e-3), (3, "3.output", 1e-3), (63, "output.input", 3e-3),
    ]
    private static let scoreLimit: Float = 3e-3

    @Test func wholeModelMatchesTheCaptures() throws {
        let gpu = try GPU()
        let file = try GGUFFile(url: URL(filePath: environment["DENDRITE_MODEL"] ?? ""))
        let opened = Date()
        let model = try QwenModel(gpu: gpu, file: file, contextTokens: 600)
        print("loaded in \(Date().timeIntervalSince(opened)) s, \(model.configuration)")
        let width = model.configuration.width, vocabulary = model.configuration.vocabulary
        for (layer, _, _) in Self.layers { model.taps[layer] = try gpu.buffer(bytes: model.maxRows * width * 4) }

        /// Runs one captured step and prints and checks how close it came.
        func compare(_ name: String, scores: ScoredRows) throws {
            let capture = try Case(name)
            let rows = capture.index.rows
            let result = try model.step(capture.index.tokens, scores: scores)
            print("\(name): GPU \(result.time.gpuSeconds) s, wall \(result.time.wallSeconds) s")
            for (layer, tensor, limit) in Self.layers {
                let buffer = try #require(model.taps[layer])
                let start = buffer.contents().bindMemory(to: Float.self, capacity: rows * width)
                let error = relativeError(Array(UnsafeBufferPointer(start: start, count: rows * width)),
                                          try capture.floats(tensor))
                print("\(name): after layer \(layer), error \(error)")
                #expect(error <= limit, "\(name) layer \(layer): \(error)")
            }
            let logits = try capture.floats("output.logits"), top = try capture.floats("output.top")
            // With `.last`, only the last row is scored; it is also the last captured one.
            let scored = scores == .all ? Array(0..<rows) : [rows - 1]
            for (place, row) in scored.enumerated() {
                let at = try #require(capture.index.logitRows.firstIndex(of: row))
                let theirs = Array(logits[at * vocabulary..<(at + 1) * vocabulary])
                let error = relativeError(Array(result.scores(row: place)), theirs)
                let expected = Int32(top[row * 4])
                print("\(name): row \(row) scores error \(error), top \(result.topTokens[place]) / \(expected)")
                #expect(error <= Self.scoreLimit, "\(name) row \(row): \(error)")
                #expect(result.topTokens[place] == expected, "\(name) row \(row)")
            }
        }

        try compare("c512", scores: .last)
        // One token after the 512, then taken back, so that c5 starts where c512 ended.
        try compare("c1", scores: .all)
        try model.keep(0)
        try compare("c5", scores: .all)
        try model.keep(5)
        try compare("r5", scores: .all)
        print("Metal holds \(gpu.device.currentAllocatedSize) bytes, of them the file \(file.mappingLength)")
    }
}
