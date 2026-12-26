// The reference every kernel is held to: a plain unpacker written from the block formats, and a plain multiply.
// Nothing here comes from the Metal code.
import Accelerate
import DendriteGGUF
import Foundation

/// The same numbers on every run.
struct Random: RandomNumberGenerator {
    var state: UInt64
    init(_ seed: UInt64) { state = seed &* 0x9E37_79B9_7F4A_7C15 | 1 }
    mutating func next() -> UInt64 {
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return state
    }
}

/// A half from its bits, subnormal ones included.
func half(_ low: UInt8, _ high: UInt8) -> Float {
    let bits = UInt16(low) | UInt16(high) << 8
    let sign: Float = bits & 0x8000 == 0 ? 1 : -1
    let exponent = Int(bits >> 10 & 31), mantissa = Float(bits & 1023)
    if exponent == 0 { return sign * mantissa * powf(2, -24) }
    return sign * (1 + mantissa / 1024) * powf(2, Float(exponent - 15))
}

private let iq4Values: [Float] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

private func unpackIQ4(_ b: [UInt8], into w: inout [Float]) {
    let d = half(b[0], b[1])
    let high = Int(b[2]) | Int(b[3]) << 8
    for ib in 0..<8 {
        let low = Int(b[4 + ib / 2]) >> (4 * (ib % 2)) & 15
        let scale = d * Float((low | (high >> (2 * ib) & 3) << 4) - 32)
        for j in 0..<16 {
            let byte = Int(b[8 + 16 * ib + j])
            w[32 * ib + j] = scale * iq4Values[byte & 15]
            w[32 * ib + 16 + j] = scale * iq4Values[byte >> 4]
        }
    }
}

private func unpackQ5(_ b: [UInt8], into w: inout [Float]) {
    let d = half(b[0], b[1]), dmin = half(b[2], b[3])
    let s = b[4..<16].map(Int.init)
    var scale = [Int](repeating: 0, count: 8), minimum = scale
    for j in 0..<4 {
        scale[j] = s[j] & 63
        minimum[j] = s[j + 4] & 63
        scale[j + 4] = (s[j + 8] & 15) | (s[j] >> 6) << 4
        minimum[j + 4] = (s[j + 8] >> 4) | (s[j + 4] >> 6) << 4
    }
    for g in 0..<4 {
        for l in 0..<32 {
            let qh = Int(b[16 + l]), ql = Int(b[48 + 32 * g + l])
            let first = (ql & 15) + 16 * (qh >> (2 * g) & 1)
            let second = (ql >> 4) + 16 * (qh >> (2 * g + 1) & 1)
            w[64 * g + l] = d * Float(scale[2 * g]) * Float(first) - dmin * Float(minimum[2 * g])
            w[64 * g + 32 + l] = d * Float(scale[2 * g + 1]) * Float(second) - dmin * Float(minimum[2 * g + 1])
        }
    }
}

private func unpackQ6(_ b: [UInt8], into w: inout [Float]) {
    let d = half(b[208], b[209])
    for h in 0..<2 {
        for l in 0..<32 {
            let a = Int(b[64 * h + l]), other = Int(b[64 * h + 32 + l]), c = Int(b[128 + 32 * h + l])
            let low = [a & 15, other & 15, a >> 4, other >> 4]
            for quarter in 0..<4 {
                let i = 128 * h + 32 * quarter + l
                let q = low[quarter] | (c >> (2 * quarter) & 3) << 4
                w[i] = d * Float(Int8(bitPattern: b[192 + i / 16])) * Float(q - 32)
            }
        }
    }
}

private func unpackQ4(_ b: [UInt8], into w: inout [Float]) {
    let d = half(b[0], b[1]), dmin = half(b[2], b[3])
    let s = b[4..<16].map(Int.init)
    var scale = [Int](repeating: 0, count: 8), minimum = scale
    for j in 0..<4 {
        scale[j] = s[j] & 63
        minimum[j] = s[j + 4] & 63
        scale[j + 4] = (s[j + 8] & 15) | (s[j] >> 6) << 4
        minimum[j + 4] = (s[j + 8] >> 4) | (s[j + 4] >> 6) << 4
    }
    for g in 0..<4 {
        for l in 0..<32 {
            let q = Int(b[16 + 32 * g + l])
            w[64 * g + l] = d * Float(scale[2 * g]) * Float(q & 15) - dmin * Float(minimum[2 * g])
            w[64 * g + 32 + l] = d * Float(scale[2 * g + 1]) * Float(q >> 4) - dmin * Float(minimum[2 * g + 1])
        }
    }
}

private func unpackQ8(_ b: [UInt8], into w: inout [Float]) {
    let d = half(b[0], b[1])
    for i in 0..<32 { w[i] = d * Float(Int8(bitPattern: b[2 + i])) }
}

/// A BF16 value is the upper half of a float.
func bfloat(_ low: UInt8, _ high: UInt8) -> Float {
    Float(bitPattern: (UInt32(low) | UInt32(high) << 8) << 16)
}

/// The weights of packed (or unpacked) bytes, in order.
func unpack(_ type: TensorType, _ bytes: [UInt8]) -> [Float] {
    if type == .f32 {
        return bytes.withUnsafeBytes { raw in (0..<bytes.count / 4).map { raw.loadUnaligned(fromByteOffset: 4 * $0, as: Float.self) } }
    }
    if type == .bf16 {
        return stride(from: 0, to: bytes.count, by: 2).map { bfloat(bytes[$0], bytes[$0 + 1]) }
    }
    var out: [Float] = []
    out.reserveCapacity(bytes.count / type.blockBytes * type.blockElements)
    var w = [Float](repeating: 0, count: type.blockElements)
    for start in stride(from: 0, to: bytes.count, by: type.blockBytes) {
        let block = Array(bytes[start..<start + type.blockBytes])
        switch type {
        case .iq4_XS: unpackIQ4(block, into: &w)
        case .q5_K: unpackQ5(block, into: &w)
        case .q6_K: unpackQ6(block, into: &w)
        case .q4_K: unpackQ4(block, into: &w)
        case .q8_0: unpackQ8(block, into: &w)
        default: fatalError("no reference for \(type)")
        }
        out += w
    }
    return out
}

/// Random blocks of a type. Every byte is random except the `d`s, which must be finite: they are small halves of
/// either sign, many of them subnormal, as in the model. F32 and BF16 are numbers between -1 and 1.
func randomBytes(_ type: TensorType, elements: Int, using random: inout Random) -> [UInt8] {
    if type == .f32 {
        return (0..<elements).map { _ in Float.random(in: -1...1, using: &random) }.withUnsafeBytes { Array($0) }
    }
    if type == .bf16 {
        return (0..<elements).flatMap { _ in
            let bits = Float.random(in: -1...1, using: &random).bitPattern
            return [UInt8(truncatingIfNeeded: bits >> 16), UInt8(truncatingIfNeeded: bits >> 24)]
        }
    }
    let blocks = elements / type.blockElements, size = type.blockBytes
    var bytes = [UInt8](repeating: 0, count: blocks * size)
    for i in bytes.indices { bytes[i] = UInt8(truncatingIfNeeded: random.next()) }
    for block in 0..<blocks {
        let places: [Int] = switch type {
        case .iq4_XS, .q8_0: [0]
        case .q4_K, .q5_K: [0, 2]
        case .q6_K: [208]
        default: fatalError("no random blocks for \(type)")
        }
        for place in places {
            var bits = UInt16.random(in: 1...0x0900, using: &random)
            // The quantizers of Q4_K and Q5_K write a `dmin` and a `d` that are not negative.
            if type != .q4_K && type != .q5_K && Bool.random(using: &random) { bits |= 0x8000 }
            bytes[block * size + place] = UInt8(bits & 255)
            bytes[block * size + place + 1] = UInt8(bits >> 8)
        }
    }
    return bytes
}

/// `output[t][o] = Σ input[t][i] · w[o][i]`, in doubles.
func multiply(_ weights: [Float], inputs: Int, _ activations: [Float], rows: Int) -> [Float] {
    let outputs = weights.count / inputs
    let w = weights.map(Double.init), x = activations.prefix(rows * inputs).map(Double.init)
    var y = [Float](repeating: 0, count: rows * outputs)
    y.withUnsafeMutableBufferPointer { y in
        nonisolated(unsafe) let y = y
        w.withUnsafeBufferPointer { w in
            x.withUnsafeBufferPointer { x in
                nonisolated(unsafe) let w = w, x = x
                DispatchQueue.concurrentPerform(iterations: rows) { t in
                    for o in 0..<outputs {
                        var sum = 0.0
                        vDSP_dotprD(x.baseAddress! + t * inputs, 1, w.baseAddress! + o * inputs, 1, &sum, vDSP_Length(inputs))
                        y[t * outputs + o] = Float(sum)
                    }
                }
            }
        }
    }
    return y
}

/// The largest `‖ours − reference‖ / ‖reference‖` over the rows.
func worstRowError(_ ours: [Float], _ reference: [Float], outputs: Int) -> Double {
    precondition(ours.count == reference.count)
    var worst = 0.0
    for start in stride(from: 0, to: ours.count, by: outputs) {
        var difference = 0.0, size = 0.0
        for i in start..<start + outputs {
            let d = Double(ours[i]) - Double(reference[i])
            difference += d * d
            size += Double(reference[i]) * Double(reference[i])
        }
        let error = (difference / max(size, 1e-60)).squareRoot()
        worst = error.isNaN ? .infinity : max(worst, error)
    }
    return worst
}

/// A GGUF file holding one matrix, written to a temporary place, opened and removed. The mapping outlives the name.
/// `before` bytes of another tensor put the matrix further on; it takes a multiple of 32.
func matrixFile(_ type: TensorType, inputs: Int, outputs: Int, bytes: [UInt8], before: Int = 0) throws -> GGUFFile {
    precondition(bytes.count == inputs / type.blockElements * type.blockBytes * outputs)
    var data = Data()
    func integer<T: FixedWidthInteger>(_ v: T) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
    data.append(contentsOf: "GGUF".utf8)
    integer(UInt32(3))
    integer(UInt64(before > 0 ? 2 : 1))  // tensors
    integer(UInt64(0))  // metadata entries
    if before > 0 {
        integer(UInt64(1))
        data.append(contentsOf: "v".utf8)
        integer(UInt32(1))
        integer(UInt64(before / 4))
        integer(TensorType.f32.rawValue)
        integer(UInt64(0))
    }
    integer(UInt64(1))
    data.append(contentsOf: "w".utf8)
    integer(UInt32(2))
    integer(UInt64(inputs))
    integer(UInt64(outputs))
    integer(type.rawValue)
    integer(UInt64(before))
    while data.count % 32 != 0 { data.append(0) }
    data.append(contentsOf: [UInt8](repeating: 0, count: before))
    data.append(contentsOf: bytes)
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
    try data.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    return try GGUFFile(url: url)
}

let modelPath = ProcessInfo.processInfo.environment["DENDRITE_MODEL"]

/// For what was written down from the 27B IQ4_XS file alone, told by its size: a fault in how types or shapes are
/// read must fail those tests, not skip them.
let namesThe27BIQ4File: Bool = {
    guard let modelPath else { return false }
    let file = URL(fileURLWithPath: modelPath).resolvingSymlinksInPath()
    return (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) == 15_309_039_200
}()
