import DendriteMetal
import Metal

/// For which tokens of a step the output table runs.
public enum ScoredRows: Sendable {
    case none, last, all
}

public struct StepResult {
    /// The best token after each scored row: none, one for the last token, or one for every token.
    public let topTokens: [Int32]
    public let time: GPUTime
    private let table: (any MTLBuffer)?
    private let vocabulary: Int
    /// The model's count of the steps it has run, and what it was for this one.
    private let steps: StepCount
    private let step: Int

    package init(topTokens: [Int32], time: GPUTime, table: (any MTLBuffer)?, vocabulary: Int, steps: StepCount) {
        self.steps = steps
        step = steps.value
        self.topTokens = topTokens
        self.time = time
        self.table = table
        self.vocabulary = vocabulary
    }

    /// The score of every token after scored row `row`, counted as in `topTokens`. The pointer is into the model's
    /// own memory: **it is valid only until the model's next step**, and only while this result is kept. Asking after
    /// that step stops the program.
    public func scores(row: Int) -> UnsafeBufferPointer<Float> {
        precondition(steps.value == step,
                     "these are the scores of an older step, which a newer one has overwritten: read them before it")
        precondition(row >= 0 && row < topTokens.count, "\(topTokens.count) rows were scored")
        guard let table else { preconditionFailure("scored rows have a table") }
        let start = (table.contents() + row * vocabulary * 4).bindMemory(to: Float.self, capacity: vocabulary)
        return UnsafeBufferPointer(start: start, count: vocabulary)
    }
}

/// How many steps a model has run, shared with its results.
package final class StepCount {
    package var value = 0

    package init() {}
}
