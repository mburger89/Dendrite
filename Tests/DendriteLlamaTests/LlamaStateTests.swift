import DendriteGGUF
import DendriteMetal
import DendriteTestSupport
import Testing
@testable import DendriteLlama
@testable import DendriteModel

private let vocabulary = 9000

private func tokens(_ range: Range<Int>) -> [Int32] {
    range.map { Int32(($0 &* 7919 &+ 3) % vocabulary) }
}

/// The bits of every score of the next three steps.
private func probe(_ model: LlamaModel) throws -> [UInt32] {
    var bits: [UInt32] = []
    for rows in [8, 1, 4] {
        let start = model.position
        let result = try model.step(tokens(start + 100..<start + 100 + rows), scores: .all)
        for row in 0..<rows { bits += result.scores(row: row).map(\.bitPattern) }
    }
    return bits
}

private func read(_ model: LlamaModel, _ sizes: [Int]) throws {
    for rows in sizes { _ = try model.step(tokens(model.position..<model.position + rows), scores: .none) }
}

private func rows(of model: LlamaModel) -> [UInt8] {
    var bytes = [UInt8](repeating: 0xAA, count: model.position * model.rowBytes)
    bytes.withUnsafeMutableBytes { model.copyRows(0..<model.position, to: $0) }
    return bytes
}

/// Into an empty model, with the rows in runs that are cut before each of `cuts`.
private func put(_ bytes: [UInt8], count: Int, into model: LlamaModel, cuts: [Int] = []) {
    model.reset()
    let row = bytes.count / max(count, 1)
    let edges = [0] + cuts + [count]
    bytes.withUnsafeBytes { all in
        let runs = zip(edges, edges.dropFirst()).map { UnsafeRawBufferPointer(rebasing: all[$0 * row..<$1 * row]) }
        model.takeRows(runs, count: count)
    }
    model.rewind(to: count)
}

/// Going back, and giving and taking the keys and values, on narrow made-up models of all four kinds.
@Suite(.serialized) struct LlamaStateTests {
    private let gpu: GPU

    init() throws { gpu = try GPU() }

    private func model(_ file: GGUFFile, context: Int = 600) throws -> LlamaModel {
        try LlamaModel(gpu: gpu, file: file, contextTokens: context)
    }

    /// Read a token a step, so that a fresh model can be given the same steps up to any position.
    @Test(arguments: TinyLlama.Kind.allCases)
    func goesBackToAnyPosition(kind: TinyLlama.Kind) throws {
        let file = try TinyLlama(kind).open()
        let model = try model(file)
        for position in [30, 29, 17, 1, 0] {
            model.reset()
            try read(model, Array(repeating: 1, count: 30))
            model.rewind(to: position)
            #expect(model.position == position)
            #expect(throws: ModelError.self) { try model.keep(position) }
            let fresh = try self.model(file)
            try read(fresh, Array(repeating: 1, count: position))
            let same = try probe(model) == probe(fresh)
            #expect(same, "back to \(position)")
        }
    }

    @Test(arguments: TinyLlama.Kind.allCases)
    func takenRowsGoOnBitForBit(kind: TinyLlama.Kind) throws {
        let file = try TinyLlama(kind).open()
        let model = try model(file)
        for sizes in [[40], [40, 1], [40, 1, 8], [40, 1, 8, 1, 5]] {
            model.reset()
            try read(model, sizes)
            let count = model.position, saved = rows(of: model)
            let expected = try probe(model)
            let other = try self.model(file, context: 400)
            put(saved, count: count, into: other)
            #expect(other.position == count)
            let inNew = try probe(other) == expected
            #expect(inNew, "\(sizes): a new model")
            model.rewind(to: count)
            let inSame = try probe(model) == expected
            #expect(inSame, "\(sizes): the same model, gone back")
        }
    }

    @Test func rowsMayComeInRunsAndAllCount() throws {
        let file = try TinyLlama(.llama).open()
        let model = try model(file)
        try read(model, [40, 1, 8, 1])
        let saved = rows(of: model)
        // 2 layers of 8 key/value heads of 128, a key and a value each, as halves.
        #expect(model.rowBytes == 2 * 8 * 128 * 2 * 2)
        let expected = try probe(model)
        for cuts in [[], [1], [17], [49], [1, 17, 49]] {
            let other = try self.model(file)
            put(saved, count: 50, into: other, cuts: cuts)
            #expect(rows(of: other) == saved, "cut before \(cuts)")
            let same = try probe(other) == expected
            #expect(same, "cut before \(cuts)")
        }
        // Without one layer's rows the scores differ.
        var blanked = saved
        for start in stride(from: 0, to: blanked.count, by: model.rowBytes) {
            blanked.replaceSubrange(start..<start + model.rowBytes / 2,
                                    with: repeatElement(0, count: model.rowBytes / 2))
        }
        let other = try self.model(file)
        put(blanked, count: 50, into: other)
        let same = try probe(other) == expected
        #expect(!same)
    }

    @Test func hasNoFixedPart() throws {
        let file = try TinyLlama(.llama).open()
        let model = try model(file, context: 100)
        #expect(model.rewindsFreely)
        #expect(model.fixedBytes == 0)
        let none = UnsafeRawBufferPointer(start: nil, count: 0)
        for position in [0, 7, 100] { #expect(model.canTake(fixed: none, position: position)) }
        for position in [-1, 101, Int.max] { #expect(!model.canTake(fixed: none, position: position)) }
        [UInt8(0)].withUnsafeBytes { #expect(!model.canTake(fixed: $0, position: 0)) }
        model.copyFixed(to: UnsafeMutableRawBufferPointer(start: nil, count: 0))
        try read(model, [12])
        model.takeFixed(none, position: 5)
        #expect(model.position == 5)
    }

    @Test func theFormatNamesWhatTheBytesMean() throws {
        let llama = try TinyLlama(.llama).open()
        let format = try model(llama).stateFormat
        #expect(format.hasPrefix("dendrite-1 llama "))
        #expect(format.allSatisfy { $0.isASCII })
        #expect(try format == model(llama, context: 100).stateFormat)
        for other in [TinyLlama(.mistral3), TinyLlama(.llama, layers: 3), TinyLlama(.llama, width: 128)] {
            #expect(try format != model(other.open()).stateFormat)
        }
    }
}
