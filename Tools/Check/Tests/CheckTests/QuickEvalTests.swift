import Testing
@testable import dendrite_check

@Test(arguments: [1, 2, 3, 4, 8]) func quantisingKeepsWeightsClose(bits: Int) {
    let values: [Float] = (0..<64).map { Float($0 % 17) / 8 - 1 }
    var back = [Float](repeating: 0, count: values.count)
    values.withUnsafeBufferPointer { v in
        back.withUnsafeMutableBufferPointer { quantized(v, block: 32, bits: bits, into: $0) }
    }
    let error = zip(values, back).map { abs($0 - $1) }.max() ?? 0
    // One step of the coarsest reading of the range -1...1.
    #expect(error <= 2 / Float(1 << (bits - 1)))
}

@Test func collectorKeepsTheBestInOrder() {
    let collector = Collector(states: 1, size: 3)
    let scores: [Float] = [1, 5, 3, 5, 2, 4]
    scores.withUnsafeBufferPointer { collector.offer(state: 0, row: $0.baseAddress!, count: $0.count, first: 10) }
    #expect(collector.best(0) == [11, 13, 15])
}
