import DendriteInterface
import DendriteModel

/// The calls that keep a chat outside the session: rows, one for each token, and the fixed part of one point.
extension MetalSession: DendriteSession {
    public var stateFormat: String { opened?.model.stateFormat ?? "" }
    public var rowBytes: Int { opened?.model.rowBytes ?? 0 }

    public func fixedBytes(at position: Int) -> Int? {
        guard !isRunning, gpuProblem == nil, let model = opened?.model, (0...readCount).contains(position) else {
            return nil
        }
        // A model with running state holds it for where it is, and the checkpoints for where they were set.
        guard model.rewindsFreely || position == model.position || checkpoint(at: position) != nil else { return nil }
        return model.fixedBytes
    }

    public func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer) throws(DendriteProblem) {
        let model = try ready().model
        // The bounds come first: the count of a range as wide as the numbers would end the process.
        guard positions.lowerBound >= 0, positions.upperBound <= readCount,
              bytes.count == positions.count * model.rowBytes else {
            throw DendriteProblem(.misuse, "These rows have not all been read, or the space for them has the wrong size.")
        }
        model.copyRows(positions, to: bytes)
    }

    public func copyFixed(at position: Int, to bytes: UnsafeMutableRawBufferPointer) throws(DendriteProblem) {
        let model = try ready().model
        guard let size = fixedBytes(at: position), bytes.count == size else {
            throw DendriteProblem(.misuse, "There is no state at this point, or the space for it has the wrong size.")
        }
        if let checkpoint = checkpoint(at: position) {
            bytes.copyMemory(from: UnsafeRawBufferPointer(checkpoint.bytes))
        } else {
            model.copyFixed(to: bytes)
        }
    }

    public func restore(_ tokens: [Int32], rows: [UnsafeRawBufferPointer],
                        fixed: UnsafeRawBufferPointer) throws(DendriteProblem) {
        let opened = try ready()
        let model = opened.model
        // All of it is checked before any of it is changed: these bytes come from a file, which may hold anything.
        guard tokens.count <= opened.contextTokens else {
            throw DendriteProblem(.misuse, "The saved chat is longer than the context.")
        }
        if let bad = tokens.first(where: { $0 < 0 || $0 >= model.vocabulary }) {
            throw problem(ModelError.unknownToken(bad))
        }
        guard Self.areRows(rows, of: tokens.count, bytes: model.rowBytes) else {
            throw DendriteProblem(.misuse, "The saved rows do not fit the saved tokens.")
        }
        guard model.canTake(fixed: fixed, position: tokens.count) else {
            throw DendriteProblem(.misuse, "The saved state does not fit this model.")
        }
        model.takeRows(rows, count: tokens.count)
        model.takeFixed(fixed, position: tokens.count)
        replaceSequence(tokens)
    }

    private func checkpoint(at position: Int) -> Checkpoint? {
        checkpoints.first { $0.position == position }
    }

    /// Whether the runs are whole rows that together are those of `count` tokens. Takes each from what is left, as the
    /// sum of any lengths can be more than a number holds.
    private static func areRows(_ runs: [UnsafeRawBufferPointer], of count: Int, bytes row: Int) -> Bool {
        var left = count * row
        for run in runs {
            // A model that keeps no rows has rows of no bytes, and only an empty run fits them.
            guard run.count % max(row, 1) == 0, run.count <= left else { return false }
            left -= run.count
        }
        return left == 0
    }
}
