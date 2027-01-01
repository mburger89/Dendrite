import DendriteModel
import DendriteOps

/// All that a plain model remembers is its keys and values, so it goes back by the count alone.
extension LlamaModel: StatefulModel {
    private var caches: [KVCache] { layers.map(\.cache) }

    package var rewindsFreely: Bool { true }

    package var stateFormat: String {
        let shape = configuration.shape
        return "dendrite-1 \(configuration.architecture.rawValue) layers=\(configuration.layers)"
            + " width=\(configuration.width) heads=\(shape.queryHeads) kv=\(shape.kvHeads)x\(shape.headWidth)"
    }

    package var rowBytes: Int { caches.rowBytes }
    package var fixedBytes: Int { 0 }

    package func rewind(to position: Int) {
        precondition(position >= 0 && position <= self.position, "only tokens that were read can be forgotten")
        store(position)
    }

    package func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer) {
        precondition(positions.upperBound <= position, "only tokens that were read")
        caches.copyRows(positions, to: bytes)
    }

    package func copyFixed(to bytes: UnsafeMutableRawBufferPointer) {
        precondition(bytes.isEmpty, "a plain model has no fixed part")
    }

    package func canTake(fixed: UnsafeRawBufferPointer, position: Int) -> Bool {
        fixed.isEmpty && (0...contextTokens).contains(position)
    }

    package func takeFixed(_ bytes: UnsafeRawBufferPointer, position: Int) {
        precondition(canTake(fixed: bytes, position: position), "a plain model has no fixed part")
        store(position)
    }

    package func takeRows(_ runs: [UnsafeRawBufferPointer], count: Int) {
        precondition(count <= contextTokens, "the context holds \(contextTokens) tokens")
        caches.takeRows(runs, count: count)
        store(count)
    }

    /// The caches hold the rows of `count` tokens, and the sequence stands behind them.
    private func store(_ count: Int) {
        for layer in layers { layer.assumeStored(count) }
        sequence.move(to: count)
    }
}
