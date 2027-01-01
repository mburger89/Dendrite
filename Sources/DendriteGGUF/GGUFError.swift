/// Why a file could not be read. A damaged or hostile file always ends in one of these.
public enum GGUFError: Error, Equatable, Sendable, CustomStringConvertible {
    case cannotOpen(String)
    /// Opened, but its bytes could not be read.
    case cannotRead(String)
    case badMagic
    case unsupportedVersion(UInt32)
    /// The file ends, or claims to hold more than it can, before the list of tensors is complete.
    case truncatedHeader
    /// A tensor's data would reach past the end of the file.
    case truncatedTensorData(String)
    case badCount
    /// More text or values than any real model has; reading them would take too much memory.
    case headerTooLarge
    case nestingTooDeep
    case badValueType(UInt32)
    /// The value under this key cannot be held: a boolean that is neither 0 nor 1, or a number above `Int.max`.
    case badValue(String)
    case badText
    case duplicateName(String)
    case badAlignment
    case badShape(String)
    case misalignedTensor(String)
    case unknownTensorType(tensor: String, type: UInt32)
    case missingTensor(String)

    public var description: String {
        switch self {
        case .cannotOpen(let why): "cannot open the file: \(why)"
        case .cannotRead(let why): "cannot read the file: \(why)"
        case .badMagic: "not a GGUF file"
        case .unsupportedVersion(let version): "GGUF version \(version) is not supported (2 and 3 are, little-endian)"
        case .truncatedHeader: "the file ends inside its header"
        case .truncatedTensorData(let name): "the data of tensor \(name) reaches past the end of the file"
        case .badCount: "the file claims an impossible number of tensors or metadata entries"
        case .headerTooLarge: "the header holds more data than a model can need"
        case .nestingTooDeep: "metadata arrays are nested too deeply"
        case .badValueType(let type): "unknown metadata value type \(type)"
        case .badValue(let key): "the value of \(key) cannot be read"
        case .badText: "a name or string is not valid UTF-8"
        case .duplicateName(let name): "\(name) appears twice"
        case .badAlignment: "general.alignment must be a power of two from 8 bytes to 1 MiB"
        case .badShape(let name): "tensor \(name) has an impossible shape"
        case .misalignedTensor(let name): "tensor \(name) does not start on the file's alignment"
        case .unknownTensorType(let name, let type): "tensor \(name) has type \(type), which is not supported"
        case .missingTensor(let name): "there is no tensor \(name)"
        }
    }
}
