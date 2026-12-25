import Foundation
import Metal
import DendriteMetal

/// Shared helpers of the operation tests: buffers of floats and the plain Swift reference's random numbers.
struct SeededFloats {
    var state: UInt64
    mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(state >> 40) / Float(1 << 24) * 2 - 1
    }
    mutating func floats(_ count: Int, scale: Float = 1) -> [Float] {
        (0..<count).map { _ in next() * scale }
    }
}

func floatBuffer(_ gpu: GPU, _ values: [Float]) throws -> any MTLBuffer {
    try values.withUnsafeBytes { try gpu.buffer(copying: $0) }
}

func floats(_ buffer: any MTLBuffer, offset: Int = 0, count: Int) -> [Float] {
    let start = (buffer.contents() + offset).bindMemory(to: Float.self, capacity: count)
    return Array(UnsafeBufferPointer(start: start, count: count))
}

/// ‖ours − reference‖ / ‖reference‖, the measure of the plan.
func relativeError(_ ours: [Float], _ reference: [Float]) -> Float {
    precondition(ours.count == reference.count)
    var difference: Float = 0
    var norm: Float = 0
    for i in ours.indices {
        difference += (ours[i] - reference[i]) * (ours[i] - reference[i])
        norm += reference[i] * reference[i]
    }
    return (difference / max(norm, .leastNormalMagnitude)).squareRoot()
}
