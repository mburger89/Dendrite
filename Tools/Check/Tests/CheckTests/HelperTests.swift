import Testing
@testable import dendrite_check

@Suite struct HelperTests {
    /// A view that skips elements between rows must be read row by row.
    @Test func gatherFollowsStrides() {
        let values: [Float] = [0, 1, 9, 9, 2, 3, 9, 9]
        let read = values.withUnsafeBytes { gather(bytes: $0, ne: [2, 2, 1, 1], nb: [4, 16, 32, 32], half: false) }
        #expect(read == [0, 1, 2, 3])
    }

    @Test func gatherWidensHalves() {
        let values: [Float16] = [1, 2, 3, 4]
        let read = values.withUnsafeBytes { gather(bytes: $0, ne: [2, 2, 1, 1], nb: [2, 4, 8, 8], half: true) }
        #expect(read == [1, 2, 3, 4])
    }

    @Test func relativeErrorIsAgainstTheReference() {
        #expect(relativeError([3, 4], [3, 4]) == 0)
        #expect(abs(relativeError([3, 5], [3, 4]) - 0.2) < 1e-9)
    }
}

@Suite struct SteadyTests {
    /// The rule both engines follow: a set spread over 5 % of its median is timed again.
    @Test func aSpreadSetIsTimedAgain() throws {
        var sets = [[1.0, 1.0, 1.2], [1.0, 1.01, 1.02]]
        let result = try steady { sets.removeFirst() }
        #expect(result.attempts == 2)
        #expect(!result.noisy)
        #expect(result.times == [1.0, 1.01, 1.02])
    }

    @Test func aSetThatStaysSpreadIsMarkedAndTheTightestKept() throws {
        var sets = [[1.0, 1.0, 1.5], [1.0, 1.0, 1.1], [1.0, 1.0, 1.3]]
        let result = try steady { sets.removeFirst() }
        #expect(result.attempts == 3)
        #expect(result.noisy)
        #expect(abs(result.spread - 0.1) < 1e-9)
    }
}
