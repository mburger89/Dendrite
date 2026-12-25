import Foundation

/// Reads the header front to back. Every length in the file is checked against what is left before it is used.
struct HeaderReader {
    /// Lists up to this long are read into `metadata`; longer ones are only located.
    static let longArrayThreshold = 1024
    private static let maxStringBytes = 16 << 20
    private static let maxDecodedBytes = 64 << 20
    private static let maxValues = 1 << 20
    private static let maxDepth = 4

    let bytes: UnsafeRawBufferPointer
    private(set) var position = 0
    // What has been copied out of the file so far, to keep a hostile header from filling memory.
    private var decodedBytes = 0
    private var decodedValues = 0

    init(bytes: UnsafeRawBufferPointer) {
        self.bytes = bytes
    }

    private var remaining: Int { bytes.count - position }

    mutating func skip(_ count: Int) throws(GGUFError) {
        guard count >= 0, count <= remaining else { throw .truncatedHeader }
        position += count
    }

    mutating func integer<T: FixedWidthInteger & BitwiseCopyable>(_: T.Type) throws(GGUFError) -> T {
        let start = position
        try skip(MemoryLayout<T>.size)
        return T(littleEndian: bytes.loadUnaligned(fromByteOffset: start, as: T.self))
    }

    /// A length or count. One too large for an `Int` cannot fit in the file either.
    mutating func length() throws(GGUFError) -> Int {
        guard let value = Int(exactly: try integer(UInt64.self)) else { throw .truncatedHeader }
        return value
    }

    mutating func string() throws(GGUFError) -> String {
        let count = try length()
        let start = position
        try skip(count)
        guard count <= Self.maxStringBytes, count <= Self.maxDecodedBytes - decodedBytes else { throw .headerTooLarge }
        decodedBytes += count
        guard let text = String(bytes: bytes[start..<position], encoding: .utf8) else { throw .badText }
        return text
    }

    mutating func elementType() throws(GGUFError) -> GGUFElementType {
        let raw = try integer(UInt32.self)
        guard let type = GGUFElementType(rawValue: raw) else { throw .badValueType(raw) }
        return type
    }

    /// The element type and count that begin an array. The count is checked against the smallest size the elements can have.
    mutating func arrayStart() throws(GGUFError) -> (type: GGUFElementType, count: Int) {
        let type = try elementType()
        let count = try length()
        let smallest = type.fixedSize ?? (type == .string ? 8 : 12)
        guard count <= remaining / smallest else { throw .truncatedHeader }
        return (type, count)
    }

    mutating func value(_ type: GGUFElementType, key: String, depth: Int = 0) throws(GGUFError) -> GGUFValue {
        decodedValues += 1
        guard decodedValues <= Self.maxValues else { throw .headerTooLarge }
        switch type {
        case .uint8: return .int(Int(try integer(UInt8.self)))
        case .int8: return .int(Int(try integer(Int8.self)))
        case .uint16: return .int(Int(try integer(UInt16.self)))
        case .int16: return .int(Int(try integer(Int16.self)))
        case .uint32: return .int(Int(try integer(UInt32.self)))
        case .int32: return .int(Int(try integer(Int32.self)))
        case .int64: return .int(Int(try integer(Int64.self)))
        case .uint64:
            guard let number = Int(exactly: try integer(UInt64.self)) else { throw .badValue(key) }
            return .int(number)
        case .float32: return .float(Double(Float(bitPattern: try integer(UInt32.self))))
        case .float64: return .float(Double(bitPattern: try integer(UInt64.self)))
        case .bool:
            let byte = try integer(UInt8.self)
            guard byte <= 1 else { throw .badValue(key) }
            return .bool(byte == 1)
        case .string: return .string(try string())
        case .array:
            let (elementType, count) = try arrayStart()
            return try array(elementType, count: count, key: key, depth: depth + 1)
        }
    }

    mutating func array(_ type: GGUFElementType, count: Int, key: String, depth: Int) throws(GGUFError) -> GGUFValue {
        guard depth <= Self.maxDepth else { throw .nestingTooDeep }
        var items: [GGUFValue] = []
        items.reserveCapacity(min(count, Self.longArrayThreshold))
        for _ in 0..<count {
            items.append(try value(type, key: key, depth: depth))
        }
        return .array(items)
    }

    /// Steps over the elements of an array without building anything.
    mutating func skipElements(_ type: GGUFElementType, count: Int, depth: Int = 1) throws(GGUFError) {
        guard depth <= Self.maxDepth else { throw .nestingTooDeep }
        if let size = type.fixedSize {
            // `arrayStart` checked that the product fits in what is left.
            return try skip(count * size)
        }
        for _ in 0..<count {
            if type == .string {
                try skip(try length())
            } else {
                let (inner, innerCount) = try arrayStart()
                try skipElements(inner, count: innerCount, depth: depth + 1)
            }
        }
    }
}
