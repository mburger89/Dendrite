import DendriteGGUF
import DendriteMetal
import Metal

/// One weight matrix of a GGUF file, ready for the GPU: `outputs` rows of `inputs` weights, each row packed in whole blocks.
public struct WeightMatrix {
    public enum Storage: Sendable {
        /// The file's mapping itself, without a copy. The buffer starts on the page before the tensor.
        case mapped
        /// A buffer of its own.
        case copied
    }

    /// The formats a matrix can be in.
    public static let types: Set<TensorType> = [.f32, .bf16, .q8_0, .q4_K, .q5_K, .q6_K, .iq4_XS]

    public let name: String
    public let inputs: Int
    public let outputs: Int
    public let type: TensorType
    /// A mapped matrix's buffer points into the file and does not keep it open: keep the `WeightMatrix` alive until the
    /// command buffers that use it have finished.
    public let buffer: any MTLBuffer
    /// Where the first block is, inside `buffer`.
    public let offset: Int
    /// The bytes of one output row, and of the whole matrix.
    public let rowBytes: Int
    public var byteCount: Int { rowBytes * outputs }
    /// A mapped buffer points into the file, so the file has to live as long as the matrix. Nil where no file is behind
    /// the matrix.
    private let file: GGUFFile?

    /// The whole pages of a file that hold these bytes of it: what a buffer without a copy can be made over.
    package static func wholePages(_ bytes: Range<Int>) -> Range<Int> {
        let page = Int(getpagesize())
        return bytes.lowerBound / page * page..<(bytes.upperBound + page - 1) / page * page
    }

    /// The part of the file that a mapped buffer of a tensor's own is over.
    package static func mappedRange(file: GGUFFile, info: TensorInfo) -> Range<Int> {
        let start = file.absoluteOffset(of: info)
        return wholePages(start..<start + info.byteCount)
    }

    /// A matrix of values that are in no file, copied into a buffer of its own: `outputs` rows of `inputs` weights,
    /// packed as `type` packs them.
    package init(gpu: GPU, name: String, inputs: Int, outputs: Int, type: TensorType,
                 copying bytes: UnsafeRawBufferPointer) throws {
        guard Self.types.contains(type) else { throw MatMulError.unsupportedType(type) }
        guard inputs > 0, outputs > 0, inputs % type.blockElements == 0,
              bytes.count == inputs / type.blockElements * type.blockBytes * outputs else {
            throw MatMulError.badArguments("\(bytes.count) bytes are not \(outputs) rows of \(inputs) weights")
        }
        self.name = name
        self.inputs = inputs
        self.outputs = outputs
        self.type = type
        rowBytes = bytes.count / outputs
        buffer = try gpu.buffer(copying: bytes)
        offset = 0
        file = nil
    }

    public init(gpu: GPU, file: GGUFFile, name: String) throws {
        try self.init(gpu: gpu, file: file, name: name, storage: .mapped)
    }

    /// The matrix inside `mapped`, a no-copy buffer over a part of the file's mapping that holds it, so that many
    /// matrices are one allocation. Without one, a mapped buffer of its own.
    public init(gpu: GPU, file: GGUFFile, name: String, mapped: (any MTLBuffer)?) throws {
        try self.init(gpu: gpu, file: file, name: name, storage: .mapped, whole: mapped)
    }

    public init(gpu: GPU, file: GGUFFile, name: String, storage: Storage) throws {
        try self.init(gpu: gpu, file: file, name: name, storage: storage, whole: nil)
    }

    private init(gpu: GPU, file: GGUFFile, name: String, storage: Storage, whole: (any MTLBuffer)?) throws {
        let info = try file.tensor(name)
        guard info.shape.count == 2 else { throw MatMulError.notAMatrix(name) }
        guard Self.types.contains(info.type) else { throw MatMulError.unsupportedType(info.type) }
        guard info.shape[0] % info.type.blockElements == 0 else {
            throw MatMulError.badArguments("the rows of \(name) are not whole blocks")
        }
        self.name = name
        self.file = file
        inputs = info.shape[0]
        outputs = info.shape[1]
        type = info.type
        rowBytes = info.shape[0] / info.type.blockElements * info.type.blockBytes
        if let whole {
            // Where the tensor is, counted from where the buffer begins.
            let from = Int(bitPattern: file.mappingBase) + file.absoluteOffset(of: info)
                - Int(bitPattern: whole.contents())
            guard from >= 0, from <= whole.length - info.byteCount else {
                throw MatMulError.badArguments("\(name) does not lie inside the buffer of the file")
            }
            buffer = whole
            offset = from
            return
        }
        switch storage {
        case .mapped:
            let pages = Self.mappedRange(file: file, info: info)
            buffer = try gpu.buffer(noCopy: UnsafeRawBufferPointer(start: file.mappingBase + pages.lowerBound,
                                                                   count: pages.count))
            offset = file.absoluteOffset(of: info) - pages.lowerBound
        case .copied:
            buffer = try file.withBytes(of: info) { try gpu.buffer(copying: $0) }
            offset = 0
        }
    }
}
