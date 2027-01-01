import DendriteGGUF
import Foundation

/// The bytes of a GGUF file in the making, for the tiny models.
struct HeaderWriter {
    private(set) var data = Data()

    mutating func put<T: FixedWidthInteger>(_ value: T) {
        withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }

    mutating func put(_ text: String) {
        put(UInt64(text.utf8.count))
        data.append(contentsOf: text.utf8)
    }

    /// The type of a value and the value, as they follow a key.
    mutating func put(_ value: TinyLlama.Value) {
        switch value {
        case .int(let number):
            put(UInt32(4))  // u32
            put(UInt32(number))
        case .float(let number):
            put(UInt32(6))  // f32
            put(number.bitPattern)
        case .string(let text):
            put(UInt32(8))
            put(text)
        case .strings(let list):
            put(UInt32(9))  // an array
            put(UInt32(8))
            put(UInt64(list.count))
            for text in list { put(text) }
        case .ints(let list):
            put(UInt32(9))
            put(UInt32(5))  // i32
            put(UInt64(list.count))
            for number in list { put(number) }
        }
    }

    mutating func start() {
        data.append(contentsOf: "GGUF".utf8)
        put(UInt32(3))
    }

    /// Pads the header to the alignment and writes it with the tensors' data to a file in the temporary folder.
    mutating func write(before tensorData: Data) throws -> URL {
        while data.count % 32 != 0 { data.append(0) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
        try (data + tensorData).write(to: url)
        return url
    }
}
