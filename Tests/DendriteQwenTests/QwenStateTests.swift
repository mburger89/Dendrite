import DendriteGGUF
import DendriteMetal
import Testing
@testable import DendriteModel
@testable import DendriteOps
@testable import DendriteQwen
import DendriteTestSupport

private let vocabulary = TinyModel.vocabulary
/// The bytes of one layer's part of a row: 4 key/value heads of 256, a key and a value each, as halves.
private let layerRow = 4 * 256 * 2 * 2

private func tokens(_ range: Range<Int>) -> [Int32] {
    range.map { Int32(($0 &* 7919 &+ 3) % vocabulary) }
}

private enum Move {
    case step(Int), keep(Int)
}

/// Steps of 40, 1, 8 with `keep(3)`, 1 and 5 tokens. A state is taken after each move; 50 tokens stand at the end.
private let script: [Move] = [.step(40), .step(1), .step(8), .keep(3), .step(1), .step(5)]

private func run(_ moves: ArraySlice<Move>, on model: QwenModel) throws {
    model.reset()
    for move in moves {
        switch move {
        case .step(let rows): _ = try model.step(tokens(model.position..<model.position + rows), scores: .none)
        case .keep(let rows): try model.keep(rows)
        }
    }
}

/// The bits of every score of the next three steps, the first of which drops guesses.
private func probe(_ model: QwenModel) throws -> [UInt32] {
    var bits: [UInt32] = []
    for (rows, kept) in [(8, 5), (1, 1), (4, 4)] {
        let start = model.position
        let result = try model.step(tokens(start + 100..<start + 100 + rows), scores: .all)
        for row in 0..<rows { bits += result.scores(row: row).map(\.bitPattern) }
        if kept < rows { try model.keep(kept) }
    }
    return bits
}

/// A draft's guesses and the bits of the scores of its last one.
private func draft(_ model: QwenModel) throws -> [UInt32] {
    let guesses = try model.draft(after: 77, count: 4)
    #expect(guesses.count == 4)
    let buffer = try #require(model.guessing?.scores)
    let start = buffer.contents().bindMemory(to: UInt32.self, capacity: vocabulary)
    return guesses.map(UInt32.init) + Array(UnsafeBufferPointer(start: start, count: vocabulary))
}

private struct Saved {
    var position: Int
    var rows: [UInt8]
    var fixed: [UInt8]

    init(_ model: QwenModel) {
        position = model.position
        rows = [UInt8](repeating: 0xAA, count: model.position * model.rowBytes)
        rows.withUnsafeMutableBytes { model.copyRows(0..<model.position, to: $0) }
        fixed = [UInt8](repeating: 0xAA, count: model.fixedBytes)
        fixed.withUnsafeMutableBytes { model.copyFixed(to: $0) }
    }

    var carried: Int64 { fixed.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: Int64.self) } }

    func canBeTaken(by model: QwenModel, at position: Int? = nil) -> Bool {
        fixed.withUnsafeBytes { model.canTake(fixed: $0, position: position ?? self.position) }
    }

    func goBack(_ model: QwenModel) {
        fixed.withUnsafeBytes { model.takeFixed($0, position: position) }
    }

    /// Into an empty model, with the rows in runs that are cut before each of `cuts`.
    func put(into model: QwenModel, cuts: [Int] = []) {
        model.reset()
        let row = rows.count / max(position, 1)
        let edges = [0] + cuts + [position]
        rows.withUnsafeBytes { all in
            let runs = zip(edges, edges.dropFirst()).map { UnsafeRawBufferPointer(rebasing: all[$0 * row..<$1 * row]) }
            model.takeRows(runs, count: position)
        }
        goBack(model)
    }
}

/// Going back, and giving and taking the running state, on the narrow made-up model.
@Suite(.serialized) struct QwenStateTests {
    private let gpu: GPU
    private let file: GGUFFile

    init() throws {
        gpu = try GPU()
        file = try TinyModel(seed: 11, guessing: true).open()
    }

    private func model(guessing: Bool, context: Int = 600, maxGuesses: Int = 7) throws -> QwenModel {
        try QwenModel(gpu: gpu, file: file, contextTokens: context, maxGuesses: maxGuesses,
                      guessing: guessing ? .full : nil)
    }

    @Test(arguments: [false, true])
    func aTakenStateGoesOnBitForBit(guessing: Bool) throws {
        let model = try model(guessing: guessing)
        for point in 1...script.count {
            try run(script[..<point], on: model)
            let saved = Saved(model)
            let drafted = guessing ? try draft(model) : []
            let expected = try probe(model)

            let other = try self.model(guessing: guessing, context: 400)
            #expect(saved.canBeTaken(by: other), "point \(point)")
            saved.put(into: other)
            #expect(other.position == saved.position, "point \(point)")
            // What was rolled back stays so, and there is nothing to roll back before a step.
            #expect(throws: ModelError.self) { try other.keep(other.position) }
            if guessing {
                let same = try draft(other) == drafted
                #expect(same, "point \(point): the draft in a new model")
            }
            let inNew = try probe(other) == expected
            #expect(inNew, "point \(point): a new model")

            saved.goBack(model)
            #expect(model.position == saved.position, "point \(point)")
            if guessing {
                let same = try draft(model) == drafted
                #expect(same, "point \(point): the draft after going back")
            }
            let inSame = try probe(model) == expected
            #expect(inSame, "point \(point): the same model, gone back")
        }
    }

    @Test(arguments: [false, true])
    func rowsMayComeInRuns(guessing: Bool) throws {
        let model = try model(guessing: guessing)
        try run(script[...], on: model)
        let saved = Saved(model)
        #expect(saved.position == 50)
        #expect(model.rowBytes == (guessing ? 2 : 1) * layerRow)
        let expected = try probe(model)
        for cuts in [[], [1], [17], [49], [1, 17, 49]] {
            let other = try self.model(guessing: guessing)
            saved.put(into: other, cuts: cuts)
            let back = Saved(other)
            #expect(back.rows == saved.rows && back.fixed == saved.fixed, "cut before \(cuts)")
            let same = try probe(other) == expected
            #expect(same, "cut before \(cuts)")
        }
    }

    /// Each leaves one thing out, which has to show.
    @Test(arguments: [false, true])
    func whatIsLeftOutShows(guessing: Bool) throws {
        let model = try model(guessing: guessing)
        try run(script[..<3], on: model)
        let saved = Saved(model)
        #expect(saved.carried == 8)
        let drafted = guessing ? try draft(model) : []
        let expected = try probe(model)

        func taken(_ change: (inout Saved) -> Void) throws -> QwenModel {
            var changed = saved
            change(&changed)
            let other = try self.model(guessing: guessing)
            changed.put(into: other)
            return other
        }
        let none = try probe(taken { $0.fixed.replaceSubrange(8..<16, with: repeatElement(0, count: 8)) }) == expected
        #expect(!none, "no carried rows")
        /// Zeroes `count` bytes from `from` of every row.
        func blank(_ saved: inout Saved, from: Int, count: Int) {
            let row = saved.rows.count / saved.position
            for start in stride(from: from, to: saved.rows.count, by: row) {
                saved.rows.replaceSubrange(start..<start + count, with: repeatElement(0, count: count))
            }
        }
        let layer = try probe(taken { blank(&$0, from: 0, count: layerRow) }) == expected
        #expect(!layer, "one layer's rows zeroed")
        guard guessing else { return }
        // The guessing layer's state and rows are read by drafts only.
        let state = try draft(taken {
            $0.fixed.replaceSubrange($0.fixed.count - TinyModel.width * 4..<$0.fixed.count,
                                     with: repeatElement(0, count: TinyModel.width * 4))
        }) == drafted
        #expect(!state, "the guessing layer's state row left out")
        let rows = try draft(taken { blank(&$0, from: layerRow, count: layerRow) }) == drafted
        #expect(!rows, "the guessing layer's rows left out")
    }

    @Test(arguments: [false, true])
    func refusesWhatCannotBeAFixedPart(guessing: Bool) throws {
        let model = try model(guessing: guessing)
        try run(script[...], on: model)
        let saved = Saved(model)
        #expect(saved.canBeTaken(by: model))
        for position in [-1, 0, 49, 51, Int.max, Int.min] {
            #expect(!saved.canBeTaken(by: model, at: position), "position \(position)")
        }
        for length in [0, 1, 8, 15, 16, saved.fixed.count - 1, saved.fixed.count + 1] {
            var other = saved
            other.fixed = Array((saved.fixed + [0]).prefix(length))
            #expect(!other.canBeTaken(by: model), "\(length) bytes")
        }
        // A step can reject its 7 guesses and the token before them.
        for (carried, fits) in [(-1, false), (0, true), (8, true), (9, false), (Int64.min, false)] {
            var other = saved
            withUnsafeBytes(of: Int64(carried)) { other.fixed.replaceSubrange(8..<16, with: $0) }
            #expect(other.canBeTaken(by: model) == fits, "\(carried) carried rows")
        }
        var early = saved
        withUnsafeBytes(of: Int64(2)) { early.fixed.replaceSubrange(0..<8, with: $0) }
        #expect(!early.canBeTaken(by: model, at: 2), "more carried rows than there are tokens")
        #expect(!saved.canBeTaken(by: try self.model(guessing: guessing, context: 49)), "a context too short")
    }

    /// The copy fills exactly the size that was said, and what is not in use is zeros, whatever ran there before.
    @Test(arguments: [false, true])
    func equalStatesHaveEqualBytes(guessing: Bool) throws {
        let fresh = try model(guessing: guessing), used = try model(guessing: guessing)
        _ = try used.step(tokens(200..<290), scores: .none)
        _ = try used.step(tokens(0..<8), scores: .none)
        for point in 1...script.count {
            try run(script[..<point], on: fresh)
            try run(script[..<point], on: used)
            let first = Saved(fresh), second = Saved(used)
            #expect(first.fixed == second.fixed && first.rows == second.rows, "point \(point)")
            #expect(first.fixed.count == QwenModel.fixedStateBytes(configuration: fresh.configuration, maxGuesses: 7,
                                                                    guessing: guessing))
            var guarded = [UInt8](repeating: 0x55, count: first.fixed.count + 64)
            guarded.withUnsafeMutableBytes {
                fresh.copyFixed(to: UnsafeMutableRawBufferPointer(rebasing: $0[..<first.fixed.count]))
            }
            #expect(Array(guarded.prefix(first.fixed.count)) == first.fixed, "point \(point): every byte is written")
            #expect(guarded.dropFirst(first.fixed.count).allSatisfy { $0 == 0x55 }, "point \(point): and no more")
        }
    }

    @Test(arguments: [false, true])
    func theStateBeforeTheFirstTokenIsTaken(guessing: Bool) throws {
        let empty = try model(guessing: guessing), used = try model(guessing: guessing)
        empty.reset()
        let saved = Saved(empty)
        #expect(saved.position == 0 && saved.rows.isEmpty)
        let expected = try probe(empty)
        try run(script[...], on: used)
        #expect(saved.canBeTaken(by: used))
        saved.goBack(used)
        #expect(used.position == 0)
        let same = try probe(used) == expected
        #expect(same)
    }

    @Test(arguments: [false, true])
    func theStateOfAFullContextIsTaken(guessing: Bool) throws {
        let model = try model(guessing: guessing, context: 50)
        try run(script[...], on: model)
        let saved = Saved(model)
        #expect(saved.position == model.contextTokens)
        let other = try self.model(guessing: guessing, context: 50)
        #expect(saved.canBeTaken(by: other))
        saved.put(into: other)
        let back = Saved(other)
        #expect(other.position == 50 && back.rows == saved.rows && back.fixed == saved.fixed)
        #expect(throws: ModelError.self) { _ = try other.step(tokens(0..<1), scores: .none) }
        // With room behind it, it goes on as the model that gave it would have.
        let roomy = try self.model(guessing: guessing), fresh = try self.model(guessing: guessing)
        saved.put(into: roomy)
        try run(script[...], on: fresh)
        let same = try probe(roomy) == probe(fresh)
        #expect(same)
    }

    @Test(arguments: [false, true])
    func aStateIsTakenWithAnotherLongerTextBehindIt(guessing: Bool) throws {
        let model = try model(guessing: guessing)
        try run(script[..<2], on: model)
        let saved = Saved(model)
        let expected = try probe(model)
        saved.goBack(model)
        for start in [700, 828, 956] {
            _ = try model.step(tokens(start..<start + 128), scores: .none)
        }
        saved.goBack(model)
        #expect(model.position == saved.position)
        let same = try probe(model) == expected
        #expect(same)
    }

    @Test func theFormatNamesWhatTheBytesMean() throws {
        let model = try model(guessing: true)
        #expect(!model.rewindsFreely)
        #expect(model.stateFormat.hasPrefix("dendrite-1 qwen35 "))
        #expect(model.stateFormat.allSatisfy { $0.isASCII })
        #expect(try model.stateFormat == self.model(guessing: true, context: 100).stateFormat)
        #expect(try model.stateFormat != self.model(guessing: false).stateFormat)
        #expect(try model.stateFormat != self.model(guessing: true, maxGuesses: 3).stateFormat)
    }
}
