import DendriteModel
import DendriteOps

/// The model's running state cannot be wound back: it goes back by taking a fixed part kept at that position.
extension QwenModel: StatefulModel {
    /// The keys and values in the order of a row: the attention layers', then the guessing layer's.
    private var caches: [KVCache] {
        var all = layers.compactMap { layer -> KVCache? in
            if case .attention(let layer) = layer { layer.cache } else { nil }
        }
        if let guessing { all.append(guessing.layer.cache) }
        return all
    }

    /// Where the delta-net layers' states begin in a fixed part, behind the position and the count of carried rows.
    private var statesOffset: Int { 2 * MemoryLayout<Int64>.stride }

    package var rewindsFreely: Bool { false }

    package var stateFormat: String {
        let heads = configuration.heads, attention = heads.attention
        return "dendrite-1 qwen35 layers=\(configuration.layers) every=\(configuration.attentionInterval)"
            + " width=\(configuration.width) heads=\(heads.query) kv=\(attention.kvHeads)x\(attention.headWidth)"
            + " delta=\(heads.deltaValues) guessing=\(guessing == nil ? "off" : "on") guesses=\(maxGuesses)"
    }

    package var rowBytes: Int { caches.rowBytes }

    package var fixedBytes: Int {
        Self.fixedStateBytes(configuration: configuration, maxGuesses: maxGuesses, guessing: guessing != nil)
    }

    package func rewind(to position: Int) {
        preconditionFailure("a model with running state goes back by taking a fixed part")
    }

    package func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer) {
        precondition(positions.upperBound <= position, "only tokens that were read")
        caches.copyRows(positions, to: bytes)
    }

    package func copyFixed(to bytes: UnsafeMutableRawBufferPointer) {
        precondition(bytes.count == fixedBytes, "the fixed part has \(fixedBytes) bytes")
        guard let start = bytes.baseAddress else { return }
        // All delta-net layers took the same steps, so they carry the same number of rows.
        bytes.storeBytes(of: Int64(position), as: Int64.self)
        bytes.storeBytes(of: Int64(states.first?.carried ?? 0), toByteOffset: MemoryLayout<Int64>.stride,
                         as: Int64.self)
        var at = start + statesOffset
        for state in states {
            state.copyFixed(to: at)
            at += DeltaNetState.fixedBytes(shape: state.shape, maxRollback: state.maxRollback)
        }
        guessing?.copyState(to: at)
    }

    package func canTake(fixed: UnsafeRawBufferPointer, position: Int) -> Bool {
        guard fixed.count == fixedBytes, (0...contextTokens).contains(position) else { return false }
        let stored = fixed.loadUnaligned(as: Int64.self)
        let carried = fixed.loadUnaligned(fromByteOffset: MemoryLayout<Int64>.stride, as: Int64.self)
        // Carried rows are tokens of the last step, which can reject no more than this.
        let most = min(position, DeltaNetLayer.maxRollback(maxGuesses: maxGuesses))
        return stored == position && (0...Int64(most)).contains(carried)
    }

    package func takeFixed(_ bytes: UnsafeRawBufferPointer, position: Int) {
        precondition(canTake(fixed: bytes, position: position), "not a fixed part of this position")
        guard let start = bytes.baseAddress else { return }
        let carried = Int(bytes.loadUnaligned(fromByteOffset: MemoryLayout<Int64>.stride, as: Int64.self))
        var at = start + statesOffset
        for state in states {
            state.takeFixed(at, carried: carried)
            at += DeltaNetState.fixedBytes(shape: state.shape, maxRollback: state.maxRollback)
        }
        guessing?.takeState(at, position: position)
        store(position)
    }

    package func takeRows(_ runs: [UnsafeRawBufferPointer], count: Int) {
        precondition(count <= contextTokens, "the context holds \(contextTokens) tokens")
        caches.takeRows(runs, count: count)
        guessing?.layer.assumeStored(count)
        store(count)
    }

    /// The caches hold the rows of `count` tokens, and the sequence stands behind them.
    private func store(_ count: Int) {
        for case .attention(let layer) in layers { layer.assumeStored(count) }
        sequence.move(to: count)
    }
}
