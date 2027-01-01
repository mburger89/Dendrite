import Foundation

/// The stored keys and values of several layers as rows, one for each token: for each layer in the array's order, for
/// each of its key/value heads the key and then the value, as halves.
extension Array where Element == KVCache {
    package var rowBytes: Int {
        reduce(0) { $0 + $1.shape.kvHeads * $1.shape.headWidth * 2 * MemoryLayout<Float16>.stride }
    }

    /// The rows of these tokens, into `bytes` of `positions.count * rowBytes`. Only while the GPU does not write them.
    package func copyRows(_ positions: Range<Int>, to bytes: UnsafeMutableRawBufferPointer) {
        precondition(positions.lowerBound >= 0 && allSatisfy { positions.upperBound <= $0.capacity },
                     "only rows that the caches have room for")
        precondition(bytes.count == positions.count * rowBytes, "\(positions.count) rows of \(rowBytes) bytes")
        nonisolated(unsafe) let out = bytes.baseAddress
        guard out != nil else { return }
        eachPiece { piece, offset, row in
            guard let start = out else { return }
            for index in positions.indices {
                (start + (index - positions.lowerBound) * row + offset)
                    .copyMemory(from: piece.start + index * piece.size, byteCount: piece.size)
            }
        }
    }

    /// Stores rows 0 up to `count`, given in runs of whole rows. Only while no step is running.
    package func takeRows(_ runs: [UnsafeRawBufferPointer], count: Int) {
        let row = rowBytes
        precondition(count >= 0 && allSatisfy { count <= $0.capacity }, "only rows that the caches have room for")
        precondition(runs.allSatisfy { $0.count % Swift.max(row, 1) == 0 }
            && runs.reduce(0) { $0 + $1.count } == count * row, "\(count) whole rows of \(row) bytes")
        nonisolated(unsafe) let given = runs
        eachPiece { piece, offset, row in
            var index = 0
            for run in given {
                for at in stride(from: offset, to: run.count, by: row) {
                    guard let start = run.baseAddress else { continue }
                    (piece.start + index * piece.size).copyMemory(from: start + at, byteCount: piece.size)
                    index += 1
                }
            }
        }
    }

    /// Calls `copy` for one head's keys or values at a time: where they lie in their cache, what a token takes of them,
    /// where that is in a row, and the row's length. The layers run beside each other, each on a core of its own.
    private func eachPiece(_ copy: @Sendable (_ piece: (start: UnsafeMutableRawPointer, size: Int), _ offset: Int,
                                              _ row: Int) -> Void) {
        var layers: [[(start: UnsafeMutableRawPointer, size: Int, offset: Int)]] = []
        var offset = 0
        for cache in self {
            let size = cache.shape.headWidth * MemoryLayout<Float16>.stride
            var pieces: [(start: UnsafeMutableRawPointer, size: Int, offset: Int)] = []
            for head in 0..<cache.shape.kvHeads {
                for buffer in [cache.keyBuffer, cache.valueBuffer] {
                    pieces.append((buffer.contents() + head * cache.capacity * size, size, offset))
                    offset += size
                }
            }
            layers.append(pieces)
        }
        // Plain addresses: each iteration writes places of its own.
        nonisolated(unsafe) let all = layers
        let row = offset
        DispatchQueue.concurrentPerform(iterations: all.count) { layer in
            for piece in all[layer] { copy((piece.start, piece.size), piece.offset, row) }
        }
    }
}
