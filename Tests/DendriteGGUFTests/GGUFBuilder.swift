import Foundation
@testable import DendriteGGUF

/// Writes small GGUF files byte by byte, so each test can damage exactly one thing.
struct Bytes {
    var data = Data()
    mutating func int<T: FixedWidthInteger>(_ v: T) {
        withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) }
    }
    mutating func string(_ s: String) {
        int(UInt64(s.utf8.count))
        data.append(contentsOf: s.utf8)
    }
}

/// One metadata value as it lies in the file: its type number and its payload.
struct Value {
    var type: UInt32
    var payload: Data

    static func fixed<T: FixedWidthInteger>(_ type: UInt32, _ v: T) -> Value {
        var b = Bytes(); b.int(v); return Value(type: type, payload: b.data)
    }
    static func u8(_ v: UInt8) -> Value { fixed(0, v) }
    static func i8(_ v: Int8) -> Value { fixed(1, v) }
    static func u16(_ v: UInt16) -> Value { fixed(2, v) }
    static func i16(_ v: Int16) -> Value { fixed(3, v) }
    static func u32(_ v: UInt32) -> Value { fixed(4, v) }
    static func i32(_ v: Int32) -> Value { fixed(5, v) }
    static func f32(_ v: Float) -> Value { fixed(6, v.bitPattern) }
    static func bool(_ v: UInt8) -> Value { fixed(7, v) }
    static func u64(_ v: UInt64) -> Value { fixed(10, v) }
    static func i64(_ v: Int64) -> Value { fixed(11, v) }
    static func f64(_ v: Double) -> Value { fixed(12, v.bitPattern) }
    static func string(_ s: String) -> Value {
        var b = Bytes(); b.string(s); return Value(type: 8, payload: b.data)
    }
    static func array(_ elementType: UInt32, count: UInt64? = nil, _ items: [Value]) -> Value {
        var b = Bytes()
        b.int(elementType)
        b.int(count ?? UInt64(items.count))
        for item in items { b.data.append(item.payload) }
        return Value(type: 9, payload: b.data)
    }
}

struct Tensor {
    var name: String
    var shape: [UInt64]
    var type: UInt32
    var offset: UInt64
}

struct Builder {
    var magic = "GGUF"
    var version: UInt32 = 3
    var metadata: [(String, Value)] = []
    var tensors: [Tensor] = []
    var tensorData = Data()
    var alignment = 32
    var tensorCount: UInt64?
    var metadataCount: UInt64?

    var header: Data {
        var b = Bytes()
        b.data.append(contentsOf: magic.utf8)
        b.int(version)
        b.int(tensorCount ?? UInt64(tensors.count))
        b.int(metadataCount ?? UInt64(metadata.count))
        for (key, value) in metadata {
            b.string(key)
            b.int(value.type)
            b.data.append(value.payload)
        }
        for t in tensors {
            b.string(t.name)
            b.int(UInt32(t.shape.count))
            for d in t.shape { b.int(d) }
            b.int(t.type)
            b.int(t.offset)
        }
        return b.data
    }

    var file: Data {
        var d = header
        while d.count % alignment != 0 { d.append(0) }
        d.append(tensorData)
        return d
    }
}

/// Writes the bytes to a temporary file, opens it, and removes it again. The mapping outlives the name.
func open(_ data: Data) throws -> GGUFFile {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
    try data.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    return try GGUFFile(url: url)
}

func failure(_ data: Data) -> GGUFError? {
    do {
        _ = try open(data)
        return nil
    } catch {
        return error as? GGUFError
    }
}
