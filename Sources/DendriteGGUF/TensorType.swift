/// The tensor layouts we read. The numbers are the ones written in GGUF files.
public enum TensorType: UInt32, Sendable {
    case f32 = 0
    case f16 = 1
    case q4_K = 12
    case q5_K = 13
    case q6_K = 14
    case q8_0 = 8
    case iq4_XS = 23
    case bf16 = 30

    /// How many neighbouring elements of a row are packed into one block.
    public var blockElements: Int {
        switch self {
        case .f32, .f16, .bf16: 1
        case .q8_0: 32
        case .q4_K, .q5_K, .q6_K, .iq4_XS: 256
        }
    }

    /// The size of one block in the file.
    public var blockBytes: Int {
        switch self {
        case .f32: 4
        case .f16, .bf16: 2
        case .q4_K: 144
        case .q5_K: 176
        case .q6_K: 210
        case .q8_0: 34
        case .iq4_XS: 136
        }
    }
}
