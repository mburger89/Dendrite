import DendriteMetal
import Metal
import Testing
@testable import DendriteOps

/// What layers remember, given and taken as bytes.
@Suite(.serialized) struct StateTests {
    /// For each layer, for each key/value head: its key, then its value.
    @Test func aRowHoldsEachLayersHeadsKeyThenValue() throws {
        let gpu = try GPU()
        let shapes = [HeadCounts.qwen9B.attention, try #require(AttentionShape(
            queryHeads: 32, kvHeads: 8, headWidth: 128, rotated: 128, pairs: .neighbours, hasNorms: false,
            hasGate: false))]
        let caches = try shapes.map { try KVCache(gpu: gpu, shape: $0, maxTokens: 100) }
        for (layer, cache) in caches.enumerated() {
            for (kind, buffer) in [cache.keyBuffer, cache.valueBuffer].enumerated() {
                let count = buffer.length / 2
                let halves = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
                for index in 0..<count { halves[index] = UInt16(truncatingIfNeeded: index &* 7 &+ kind &* 3 &+ layer) }
            }
        }
        let width = (4 * 256 + 8 * 128) * 2 * 2
        #expect(caches.rowBytes == width)

        var rows = [UInt8](repeating: 0xAA, count: 4 * width)
        rows.withUnsafeMutableBytes { caches.copyRows(3..<7, to: $0) }
        var expected: [UInt8] = []
        for position in 3..<7 {
            for cache in caches {
                for head in 0..<cache.shape.kvHeads {
                    for buffer in [cache.keyBuffer, cache.valueBuffer] {
                        let bytes = cache.shape.headWidth * 2
                        let start = (head * cache.capacity + position) * bytes
                        expected += UnsafeRawBufferPointer(start: buffer.contents() + start, count: bytes)
                    }
                }
            }
        }
        #expect(rows == expected)

        // Into caches made for more tokens, from two runs.
        let others = try shapes.map { try KVCache(gpu: gpu, shape: $0, maxTokens: 300) }
        rows.withUnsafeBytes { all in
            others.takeRows([UnsafeRawBufferPointer(rebasing: all[..<width]),
                             UnsafeRawBufferPointer(rebasing: all[width...])], count: 4)
        }
        for (cache, other) in zip(caches, others) {
            for head in 0..<cache.shape.kvHeads {
                for position in 0..<4 {
                    let keys = other.keys(head: head, position: position).map(\.bitPattern)
                    let values = other.values(head: head, position: position).map(\.bitPattern)
                    #expect(keys == cache.keys(head: head, position: position + 3).map(\.bitPattern))
                    #expect(values == cache.values(head: head, position: position + 3).map(\.bitPattern))
                }
            }
        }
    }

    private func bytes(of state: DeltaNetState) -> [UInt8] {
        let count = DeltaNetState.fixedBytes(shape: state.shape, maxRollback: state.maxRollback)
        var bytes = [UInt8](repeating: 0xAA, count: count)
        bytes.withUnsafeMutableBytes {
            if let start = $0.baseAddress { state.copyFixed(to: start) }
        }
        return bytes
    }

    private func take(_ bytes: [UInt8], carried: Int, into state: DeltaNetState) {
        bytes.withUnsafeBytes {
            if let start = $0.baseAddress { state.takeFixed(start, carried: carried) }
        }
    }

    @Test(arguments: bothSizes)
    func aDeltaNetStateIsTakenAsItIs(heads: HeadCounts) throws {
        var random = Seeded(state: 5)
        let weights = random.weights(heads)
        let rig = try DeltaNetRig(heads: heads, weights: weights)
        _ = try rig.step(random.input(heads, rows: 17))
        rig.state.keep(15)
        #expect(rig.state.carried == 3)
        let saved = bytes(of: rig.state)

        // Behind the 3 carried rows, the history's other rows and records are zeros.
        let recurrent = rig.shape.stateCount * 4, channels = rig.shape.channels * 4
        let history = (rig.state.maxRollback + 3) * channels, record = rig.shape.record * 4
        #expect(saved[(recurrent + 6 * channels)..<(recurrent + history)].allSatisfy { $0 == 0 })
        #expect(saved[(recurrent + history + 3 * record)...].allSatisfy { $0 == 0 })
        #expect(saved[(recurrent + history)..<(recurrent + history + 3 * record)].contains { $0 != 0 })

        // Into a state that something else has run on.
        let other = try DeltaNetRig(heads: heads, weights: weights)
        _ = try other.step(random.input(heads, rows: 9))
        take(saved, carried: 3, into: other.state)
        #expect(other.state.carried == 3)
        #expect(bytes(of: other.state) == saved)
        for rows in [5, 1, 9] {
            let input = random.input(heads, rows: rows)
            let ours = try rig.step(input), theirs = try other.step(input)
            let same = ours.delta.map(\.bitPattern) == theirs.delta.map(\.bitPattern)
                && ours.normGated.map(\.bitPattern) == theirs.normGated.map(\.bitPattern)
            #expect(same, "\(rows) rows")
        }
    }

    /// What a failed command left behind is trusted again only after `reset()`.
    @Test func takingDoesNotMakeAnInvalidStateValid() throws {
        var random = Seeded(state: 6)
        let weights = random.weights(.qwen9B)
        let rig = try DeltaNetRig(heads: .qwen9B, weights: weights)
        _ = try rig.step(random.input(.qwen9B, rows: 2))
        let saved = bytes(of: rig.state)
        rig.state.invalidate()
        take(saved, carried: 2, into: rig.state)
        #expect(!rig.state.isValid)
        rig.state.reset()
        take(saved, carried: 2, into: rig.state)
        #expect(rig.state.isValid)
        #expect(rig.state.carried == 2)
    }
}
