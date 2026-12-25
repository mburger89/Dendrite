/// A metadata value. All integer widths become `int` and both float widths become `float`.
public enum GGUFValue: Sendable, Equatable {
    case int(Int)
    case float(Double)
    case string(String)
    case bool(Bool)
    case array([GGUFValue])
}

/// The type numbers of metadata values in a GGUF file.
public enum GGUFElementType: UInt32, Sendable {
    case uint8 = 0, int8, uint16, int16, uint32, int32, float32, bool, string, array, uint64, int64, float64

    /// The size in the file, or nil for strings and arrays, which carry their own lengths.
    var fixedSize: Int? {
        switch self {
        case .uint8, .int8, .bool: 1
        case .uint16, .int16: 2
        case .uint32, .int32, .float32: 4
        case .uint64, .int64, .float64: 8
        case .string, .array: nil
        }
    }
}

/// Where a long list lies in the file. Token lists have hundreds of thousands of entries, so opening a file
/// only finds them; whoever needs one reads it from the mapping.
public struct GGUFLongArray: Sendable, Equatable {
    public let elementType: GGUFElementType
    public let count: Int
    /// Of the first element, from the start of the file. A string is an 8-byte length followed by its bytes.
    public let offset: Int
    /// Of all elements together.
    public let byteCount: Int
}
