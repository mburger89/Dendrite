import Foundation
import llama

/// Writes the small file that the tests of the Swift unpackers compare with: blocks of the newer weight formats and the
/// numbers llama.cpp makes of them. No model and no GPU is used.
func formatFixture(out: URL) throws {
    var random = SeededRandom(state: 26)
    var cases: [String: [String: String]] = [:]

    for (name, type, blockElements, blockBytes, halves) in [
        ("q4_K", GGML_TYPE_Q4_K, 256, 144, [0, 2]), ("q8_0", GGML_TYPE_Q8_0, 32, 34, [0]),
    ] {
        // Half the blocks are what llama.cpp's quantizer writes, at sizes from ordinary to so small that the scale is a
        // subnormal half; the other half are any bytes at all, with a finite scale.
        var bytes: [UInt8] = []
        for scale in [Float(1), 0.02, 1e-4, 3e-6] {
            let source = (0..<blockElements).map { _ in scale * random.unit() }
            var block = [UInt8](repeating: 0, count: blockBytes)
            _ = source.withUnsafeBufferPointer { source in
                block.withUnsafeMutableBytes { block in
                    ggml_quantize_chunk(type, source.baseAddress, block.baseAddress, 0, 1, Int64(blockElements), nil)
                }
            }
            bytes += block
        }
        for index in 0..<4 {
            var block = (0..<blockBytes).map { _ in UInt8(truncatingIfNeeded: random.next()) }
            for place in halves {
                let bits = UInt16(random.next() % 0x0900) + 1 | (index % 2 == 0 ? 0 : 0x8000)
                block[place] = UInt8(bits & 255)
                block[place + 1] = UInt8(bits >> 8)
            }
            // The largest and smallest bytes, whatever the draw gave.
            if type == GGML_TYPE_Q8_0 { (block[2], block[3], block[4]) = (0x80, 0x7f, 0xff) }
            bytes += block
        }
        let traits = try require(ggml_get_type_traits(type), "no traits for \(name)")
        let toFloat = try require(traits.pointee.to_float, "\(name) has no to_float")
        var values = [Float](repeating: 0, count: bytes.count / blockBytes * blockElements)
        let count = Int64(values.count)
        bytes.withUnsafeBytes { bytes in
            values.withUnsafeMutableBufferPointer { values in
                toFloat(bytes.baseAddress, values.baseAddress, count)
            }
        }
        cases[name] = encoded(bytes, values)
    }

    var patterns: [UInt16] = [0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x4780, 0x7f7f, 0xff7f, 0x7f80, 0xff80]
    patterns += (0..<500).map { _ in UInt16(truncatingIfNeeded: random.next()) }.filter { $0 & 0x7f80 != 0x7f80 }
    var values = [Float](repeating: 0, count: patterns.count)
    patterns.withUnsafeBytes { raw in
        values.withUnsafeMutableBufferPointer { values in
            ggml_bf16_to_fp32_row(raw.baseAddress?.assumingMemoryBound(to: ggml_bf16_t.self), values.baseAddress,
                                  Int64(patterns.count))
        }
    }
    cases["bf16"] = encoded(patterns.withUnsafeBytes { Array($0) }, values)

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(cases).write(to: out)
}

/// The bytes of the blocks and of the numbers they stand for, as text.
private func encoded(_ bytes: [UInt8], _ values: [Float]) -> [String: String] {
    ["bytes": Data(bytes).base64EncodedString(), "values": values.withUnsafeBytes { Data($0) }.base64EncodedString()]
}

/// The same numbers on every run, so that writing the file again changes nothing.
private struct SeededRandom {
    var state: UInt64
    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return state >> 33
    }
    /// Between -1 and 1.
    mutating func unit() -> Float { Float(next() % 2_000_001) / 1_000_000 - 1 }
}
