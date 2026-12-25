import Foundation
import Metal
import Testing
import DendriteMetal
import DendriteOps

@Suite struct FeedForwardTests {
    @Test(arguments: [1, 5, 17])
    func siluGateMatchesSwift(rows: Int) throws {
        let gpu = try GPU()
        let feed = try FeedForward(gpu: gpu)
        var random = SeededFloats(state: 3)
        let count = rows * 17408
        let gate = random.floats(count, scale: 12), up = random.floats(count, scale: 3)
        let gateBuffer = try floatBuffer(gpu, gate), upBuffer = try floatBuffer(gpu, up)
        let output = try gpu.buffer(bytes: count * 4)
        _ = try CommandStream(gpu: gpu).run { e in
            feed.encodeActivation(e, gate: gateBuffer, up: upBuffer, output: output, count: count)
        }
        let expected = (0..<count).map { gate[$0] / (1 + exp(-gate[$0])) * up[$0] }
        #expect(relativeError(floats(output, count: count), expected) < 1e-5)
    }

    /// The last step of a layer adds the residual into the feed-forward output where it lies.
    @Test func addInPlaceTouchesOnlyItsElements() throws {
        let gpu = try GPU()
        let feed = try FeedForward(gpu: gpu)
        var random = SeededFloats(state: 4)
        let count = 5 * 5120 + 3
        let a = random.floats(count + 4), b = random.floats(count)
        let output = try floatBuffer(gpu, a), other = try floatBuffer(gpu, b)
        _ = try CommandStream(gpu: gpu).run { e in
            feed.encodeAdd(e, output, other, into: output, count: count)
        }
        #expect(floats(output, count: count + 4) == zip(a, b).map(+) + Array(a[count...]))
    }
}
