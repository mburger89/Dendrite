import DendriteMetal
import DendriteOps
import Metal
import Testing

/// The kernels against the CPU reference on random weights and inputs. A tenth of the allowed error is asked
/// for: these values are well behaved.
@Suite(.serialized) struct DeltaNetTests {
    static let limit: Float = 1e-4

    private func expect(_ ours: DeltaNetReference.Outputs, _ reference: DeltaNetReference.Outputs,
                        _ what: String, sourceLocation: SourceLocation = #_sourceLocation) {
        let delta = deltaError(ours.delta, reference.delta)
        let gated = deltaError(ours.normGated, reference.normGated)
        #expect(delta < Self.limit, "delta of \(what): \(delta)", sourceLocation: sourceLocation)
        #expect(gated < Self.limit, "norm and gate of \(what): \(gated)", sourceLocation: sourceLocation)
    }

    /// Runs `rows` rows on both, keeps the first `keep` of them, and compares. The reference keeps only those.
    private func step(_ rig: DeltaNetRig, _ reference: inout DeltaNetReference, _ random: inout Seeded,
                      rows: Int, keep: Int? = nil, _ what: String,
                      sourceLocation: SourceLocation = #_sourceLocation) throws {
        let input = random.input(rows: rows)
        let ours = try rig.step(input)
        var all = reference
        expect(ours, all.run(input, rows: 0..<rows), what, sourceLocation: sourceLocation)
        if let keep { rig.state.keep(keep) }
        _ = reference.run(input, rows: 0..<(keep ?? rows))
    }

    @Test(arguments: [1, 2, 5, 17])
    func stepsFromEmptyAndOn(rows: Int) throws {
        var random = Seeded(state: UInt64(rows))
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        for round in 0..<3 {
            try step(rig, &reference, &random, rows: rows, "step \(round) of \(rows) rows")
        }
    }

    @Test(arguments: [511, 512])
    func longStepLeavesTheStateExact(rows: Int) throws {
        var random = Seeded(state: UInt64(rows))
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        let input = random.input(rows: rows)
        let ours = try rig.step(input)
        // All but the rows that could still be rejected are written.
        let written = rows - rig.state.maxRollback
        var expected = reference.run(input, rows: 0..<written)
        let error = deltaError(rig.committed, reference.state)
        #expect(error < Self.limit, "committed state: \(error)")
        let rest = reference.run(input, rows: written..<rows)
        expected.delta += rest.delta
        expected.normGated += rest.normGated
        expect(ours, expected, "\(rows) rows")
        try step(rig, &reference, &random, rows: 1, "the token after \(rows)")
    }

    @Test(arguments: 0...5)
    func keepingSomeRowsForgetsTheRest(kept: Int) throws {
        var random = Seeded(state: 100 + UInt64(kept))
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        try step(rig, &reference, &random, rows: 7, "the start")
        try step(rig, &reference, &random, rows: 5, keep: kept, "the guesses")
        try step(rig, &reference, &random, rows: 1, "the token after keep(\(kept))")
        try step(rig, &reference, &random, rows: 5, "the step after that")
        try step(rig, &reference, &random, rows: 1, "and the next")
    }

    @Test func manyRounds() throws {
        var random = Seeded(state: 7)
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        let rounds: [(rows: Int, keep: Int)] = [
            (5, 3), (5, 1), (5, 5), (5, 0), (5, 2), (1, 1), (5, 4), (1, 0), (2, 1), (5, 5), (3, 2), (5, 1), (5, 0),
            (5, 0), (5, 3), (17, 12), (5, 5), (17, 17), (1, 1),
        ]
        for (index, round) in rounds.enumerated() {
            try step(rig, &reference, &random, rows: round.rows, keep: round.keep, "round \(index) \(round)")
        }
        try step(rig, &reference, &random, rows: 5, "the end")
    }

    @Test(arguments: [507, 509, 512])
    func keepRightAfterALongStep(kept: Int) throws {
        var random = Seeded(state: UInt64(kept))
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        try step(rig, &reference, &random, rows: 512, keep: kept, "the prompt")
        try step(rig, &reference, &random, rows: 5, keep: 2, "the guesses after keep(\(kept))")
        try step(rig, &reference, &random, rows: 1, "the token after them")
    }

    @Test func everyShapeOfSIMDGroupAgrees() throws {
        var random = Seeded(state: 11)
        let weights = random.weights()
        let first = random.input(rows: 5), second = random.input(rows: 17)
        var reference = DeltaNetReference(weights: weights)
        let expected = [reference.run(first, rows: 0..<5), reference.run(second, rows: 0..<17)]
        for rows in [4, 8, 16] {
            let rig: DeltaNetRig
            do {
                rig = try DeltaNetRig(weights: weights, rowsPerSIMDGroup: rows)
            } catch DeltaNetError.threadgroupTooSmall where rows == 4 {
                continue  // A GPU may refuse the large threadgroup that 4 rows each need.
            }
            expect(try rig.step(first), expected[0], "\(rows) rows each")
            expect(try rig.step(second), expected[1], "\(rows) rows each, second step")
        }
    }

    /// With nothing that may be rejected, every step writes the state after its last row.
    @Test func withoutRollbackTheStateIsWrittenAtTheEnd() throws {
        var random = Seeded(state: 13)
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights, maxRollback: 0)
        var reference = DeltaNetReference(weights: weights)
        for rows in [1, 5, 33] {
            try step(rig, &reference, &random, rows: rows, "\(rows) rows")
            let error = deltaError(rig.committed, reference.state)
            #expect(error < Self.limit, "state after \(rows) rows: \(error)")
        }
    }

    /// Rows have been written to the state and others are waiting when it is reset: none of that may be left.
    @Test func resetForgetsEverything() throws {
        var random = Seeded(state: 19)
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        try step(rig, &reference, &random, rows: 7, "before")
        try step(rig, &reference, &random, rows: 5, keep: 3, "before, with rows waiting")
        for round in 0..<2 {
            rig.state.reset()
            if round == 1 { rig.state.keep(0) }
            reference = DeltaNetReference(weights: weights)
            try step(rig, &reference, &random, rows: 5, "after reset \(round)")
            try step(rig, &reference, &random, rows: 1, "and on after reset \(round)")
            try step(rig, &reference, &random, rows: 7, "and writing after reset \(round)")
        }
    }

    @Test func aSecondKeepCanOnlyKeepFewer() throws {
        var random = Seeded(state: 23)
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        let input = random.input(rows: 5)
        _ = try rig.step(input)
        rig.state.keep(4)
        rig.state.keep(4)
        rig.state.keep(2)
        _ = reference.run(input, rows: 0..<2)
        try step(rig, &reference, &random, rows: 5, "after keep 4, 4, 2")
    }

    @Test func aRejectedRowDoesNotComeBack() async {
        await #expect(processExitsWith: .failure) {
            var random = Seeded(state: 29)
            let rig = try DeltaNetRig(weights: random.weights())
            _ = try rig.step(random.input(rows: 5))
            rig.state.keep(3)
            rig.state.keep(5)
        }
    }

    @Test func commandsThatDoNotRunInvalidateTheState() throws {
        struct Later: Error {}
        var random = Seeded(state: 31)
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        rig.fill(random.input(rows: 5))
        #expect(throws: Later.self) {
            try rig.stream.run(advancing: [rig.state]) { encoder in
                try rig.encode(encoder, rows: 5)
                throw Later()  // As when a later multiply cannot be encoded: the step's commands are dropped.
            }
        }
        #expect(!rig.state.isValid)
        #expect(throws: DeltaNetError.self) { try rig.step(random.input(rows: 1)) }
        rig.state.reset()
        var reference = DeltaNetReference(weights: weights)
        try step(rig, &reference, &random, rows: 5, "after the reset")
    }

    /// Two layers on one set of kernels and scratch, their steps one after the other in one command buffer.
    @Test func twoStatesShareOneDeltaNet() throws {
        var random = Seeded(state: 37)
        let weights = [random.weights(), random.weights()]
        let first = try DeltaNetRig(weights: weights[0])
        let rigs = [first, try DeltaNetRig(weights: weights[1], sharing: first)]
        var references = weights.map { DeltaNetReference(weights: $0) }
        for (rows, keep) in [(7, 7), (5, 2), (17, 15), (1, 1), (5, 5)] {
            let inputs = [random.input(rows: rows), random.input(rows: rows)]
            for (rig, input) in zip(rigs, inputs) { rig.fill(input) }
            _ = try first.stream.run(advancing: rigs.map(\.state)) { encoder in
                for rig in rigs { try rig.encode(encoder, rows: rows) }
            }
            for index in 0..<2 {
                var all = references[index]
                expect(rigs[index].outputs(rows: rows), all.run(inputs[index], rows: 0..<rows),
                       "layer \(index), \(rows) rows")
                rigs[index].state.keep(keep)
                _ = references[index].run(inputs[index], rows: 0..<keep)
            }
        }
    }

    /// On an encoder that may run dispatches side by side, the step has to order its own.
    @Test func runsOnAConcurrentEncoder() throws {
        var random = Seeded(state: 41)
        let weights = [random.weights(), random.weights()]
        let first = try DeltaNetRig(weights: weights[0])
        let rigs = [first, try DeltaNetRig(weights: weights[1], sharing: first)]
        var references = weights.map { DeltaNetReference(weights: $0) }
        let queue = try #require(first.gpu.device.makeCommandQueue())
        for rows in [5, 17, 1, 33, 5] {
            let inputs = [random.input(rows: rows), random.input(rows: rows)]
            for (rig, input) in zip(rigs, inputs) { rig.fill(input) }
            let commands = try #require(queue.makeCommandBuffer())
            let encoder = try #require(commands.makeComputeCommandEncoder(dispatchType: .concurrent))
            for rig in rigs {
                try rig.encode(encoder, rows: rows)
                encoder.orderAfterEarlierDispatches()  // Both use the one scratch buffer.
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            #expect(commands.status == .completed)
            for index in 0..<2 {
                expect(rigs[index].outputs(rows: rows), references[index].run(inputs[index], rows: 0..<rows),
                       "layer \(index), \(rows) rows")
            }
        }
    }

    @Test func startsFromALoadedState() throws {
        var random = Seeded(state: 17)
        let weights = random.weights()
        let rig = try DeltaNetRig(weights: weights)
        var reference = DeltaNetReference(weights: weights)
        _ = reference.run(random.input(rows: 9), rows: 0..<9)
        rig.state.load(recurrent: reference.state, history: reference.history)
        try step(rig, &reference, &random, rows: 5, "after loading")
        try step(rig, &reference, &random, rows: 5, "and on")
    }
}
