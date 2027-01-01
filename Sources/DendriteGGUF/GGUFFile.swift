import Foundation

/// One tensor as the header describes it.
public struct TensorInfo: Sendable, Equatable {
    public let name: String
    /// The sizes in the order GGUF stores them: **`shape[0]` is the fastest-changing dimension**, the length of a row.
    /// A weight matrix is `[inputs, outputs]`: each output row holds `shape[0]` neighbouring values.
    /// This is the reverse of the order NumPy and PyTorch print.
    public let shape: [Int]
    public let type: TensorType
    /// From the start of the file's data section, as written in the file. `GGUFFile.absoluteOffset(of:)` counts from
    /// the start of the file.
    public let offset: Int
    public let byteCount: Int
}

/// A GGUF file mapped into memory, read-only. Opening it reads the header only; tensor data is paged in when used.
///
/// The mapping lasts exactly as long as this object. **Every pointer obtained from it dies with it**, so whatever
/// keeps a pointer, a Metal buffer made without copying for instance, must also keep a reference to the `GGUFFile`.
/// The file must not be shortened while it is open: touching a page that no longer exists stops the process. What the
/// CPU reads of the tensors after opening is therefore read with `read(_:into:)` and comes back as an error; the GPU's
/// part ends in a failed command.
public final class GGUFFile: Sendable {
    public let metadata: [String: GGUFValue]
    /// The tensors of a type we know. Use `tensor(_:)` to be told why a name is absent.
    public let tensors: [String: TensorInfo]
    /// Metadata lists with more than 1024 elements, such as the tokens. They are not in `metadata`.
    public let longArrays: [String: GGUFLongArray]
    /// Where the data section starts, from the start of the file.
    public let dataOffset: Int
    /// The size of the file and of the mapping. The memory behind it runs on, as zeros, to the end of the last page.
    public let mappingLength: Int
    private let unknownTypes: [String: UInt32]
    /// The tensors of a type we don't know, which `tensors` leaves out.
    public var unreadableTensorNames: [String] { Array(unknownTypes.keys) }
    // Never written through, so sharing it between threads is safe.
    private nonisolated(unsafe) let mapping: UnsafeMutableRawPointer
    /// Open for as long as the mapping, for `pageIn` and `read(_:into:)` to read from.
    private let descriptor: Int32

    /// The first byte of the file in memory, on a page boundary. Valid only while this object is alive.
    public var mappingBase: UnsafeRawPointer { UnsafeRawPointer(mapping) }

    public init(url: URL) throws(GGUFError) {
        let (descriptor, mapping, length) = try Self.map(url)
        let header: Header
        do throws(GGUFError) {
            header = try Header(UnsafeRawBufferPointer(start: mapping, count: length))
        } catch {
            munmap(mapping, length)
            close(descriptor)
            throw error
        }
        self.descriptor = descriptor
        self.mapping = mapping
        mappingLength = length
        metadata = header.metadata
        tensors = header.tensors
        longArrays = header.longArrays
        unknownTypes = header.unknownTypes
        dataOffset = header.dataOffset
    }

    deinit {
        munmap(mapping, mappingLength)
        close(descriptor)
    }

    public func tensor(_ name: String) throws(GGUFError) -> TensorInfo {
        if let info = tensors[name] { return info }
        if let type = unknownTypes[name] { throw .unknownTensorType(tensor: name, type: type) }
        throw .missingTensor(name)
    }

    /// Where the tensor starts, from the start of the file.
    public func absoluteOffset(of info: TensorInfo) -> Int {
        // A description from another file could point anywhere, which is a mistake in the program, not in a file.
        precondition(tensors[info.name] == info, "\(info.name) does not belong to this file")
        return dataOffset + info.offset
    }

    /// The tensor's bytes inside the mapping, without copying.
    ///
    /// The pointer is valid only while this `GGUFFile` is alive, and Swift may release an object right after its last
    /// use. Prefer `withBytes(of:_:)`; use this only when something else holds the file for as long as the pointer.
    public func bytes(of info: TensorInfo) -> UnsafeRawBufferPointer {
        UnsafeRawBufferPointer(start: mappingBase + absoluteOffset(of: info), count: info.byteCount)
    }

    /// Lends the tensor's bytes to `body` and keeps the file mapped until it returns. The pointer must not escape.
    public func withBytes<Result, Failure: Error>(
        of info: TensorInfo, _ body: (UnsafeRawBufferPointer) throws(Failure) -> Result
    ) throws(Failure) -> Result {
        defer { withExtendedLifetime(self) {} }
        return try body(bytes(of: info))
    }

    /// Copies exactly these bytes of the file to `buffer`, from the file and not from the mapping: where they can no
    /// longer be had, as after the file was shortened or its drive went away, this throws.
    package func read(_ range: Range<Int>, into buffer: UnsafeMutableRawPointer) throws(GGUFError) {
        try fill(buffer, range) { read(into: $0, count: $1, at: $2) }
    }

    /// `read` answers as `pread` does, and is asked until all of `range` is in `buffer`.
    private func fill(_ buffer: UnsafeMutableRawPointer, _ range: Range<Int>,
                      read: (UnsafeMutableRawPointer, Int, Int) -> Int) throws(GGUFError) {
        var at = range.lowerBound
        while at < range.upperBound {
            let got = read(buffer + (at - range.lowerBound), range.upperBound - at, at)
            if got > 0 {
                at += got
            } else if got == 0 {
                throw .cannotRead("it is shorter than when it was opened")
            } else if errno != EINTR {
                throw .cannotRead(String(cString: strerror(errno)))
            }
        }
    }

    /// Brings these bytes of the file into memory, a piece at a time, so that it can be shown and given up; what is
    /// there already is not read again. Where ranges overlap or touch, their bytes count once, and what lies past the
    /// end of the file not at all. `onPiece` gets the bytes done and in all after each piece; false stops, and the
    /// answer is false.
    package func pageIn(_ ranges: [Range<Int>], pieceBytes: Int = 64 << 20,
                        onPiece: (Int, Int) -> Bool) throws(GGUFError) -> Bool {
        try pageIn(ranges, pieceBytes: pieceBytes, residency: residentPages,
                   read: { read(into: $0, count: $1, at: $2) }, onPiece: onPiece)
    }

    /// With the caller's word on which pages are in memory (`residency`, of so many pages from a first one on) and
    /// its own reading (`read`, which answers as `pread` does), for tests.
    func pageIn(_ ranges: [Range<Int>], pieceBytes: Int, residency: (Int, Int) -> [Bool],
                read: (UnsafeMutableRawPointer, Int, Int) -> Int,
                onPiece: (Int, Int) -> Bool) throws(GGUFError) -> Bool {
        precondition(pieceBytes > 0, "a piece holds at least a byte")
        let page = Int(getpagesize())
        let ranges = merged(ranges)
        let total = ranges.reduce(0) { $0 + $1.count }
        var done = 0
        // What is read is not needed here: reading is what brings the file into memory, where the mapping sees it.
        var scratch: UnsafeMutableRawPointer?
        defer { scratch?.deallocate() }
        for range in ranges {
            var start = range.lowerBound
            while start < range.upperBound {
                let piece = start..<start + min(pieceBytes, range.upperBound - start)
                let first = piece.lowerBound / page
                let there = residency(first, (piece.upperBound - 1) / page - first + 1)
                var index = 0
                while index < there.count {
                    guard !there[index] else {
                        index += 1
                        continue
                    }
                    // Missing pages that follow each other are read in one go.
                    var end = index + 1
                    while end < there.count, !there[end] { end += 1 }
                    let at = max(piece.lowerBound, (first + index) * page)
                    let upTo = min(piece.upperBound, (first + end) * page)
                    let buffer = scratch ?? .allocate(byteCount: min(pieceBytes, total), alignment: page)
                    scratch = buffer
                    try fill(buffer, at..<upTo, read: read)
                    index = end
                }
                done += piece.count
                guard onPiece(done, total) else { return false }
                start = piece.upperBound
            }
        }
        return true
    }

    /// Which of `count` pages of the mapping, from page `first` on, are in memory. Where the system does not say, none
    /// is, and they are read.
    func residentPages(from first: Int, count: Int) -> [Bool] {
        let page = Int(getpagesize())
        var states = [CChar](repeating: 0, count: count)
        guard mincore(mapping + first * page, count * page, &states) == 0 else {
            return [Bool](repeating: false, count: count)
        }
        return states.map { Int32($0) & MINCORE_INCORE != 0 }
    }

    /// `pread` from the file.
    func read(into buffer: UnsafeMutableRawPointer, count: Int, at offset: Int) -> Int {
        pread(descriptor, buffer, count, off_t(offset))
    }

    /// The parts of the ranges that lie in the file, in its order, none overlapping or touching the next.
    private func merged(_ ranges: [Range<Int>]) -> [Range<Int>] {
        var result: [Range<Int>] = []
        for range in ranges.map({ $0.clamped(to: 0..<mappingLength) }).sorted(by: { $0.lowerBound < $1.lowerBound })
        where !range.isEmpty {
            if let last = result.last, range.lowerBound <= last.upperBound {
                result[result.count - 1] = last.lowerBound..<max(last.upperBound, range.upperBound)
            } else {
                result.append(range)
            }
        }
        return result
    }

    /// The open descriptor, the mapping and its length; nothing is left open where this throws.
    private static func map(_ url: URL) throws(GGUFError) -> (Int32, UnsafeMutableRawPointer, Int) {
        guard url.isFileURL else { throw .cannotOpen("not a file URL") }
        // Without O_NONBLOCK, opening a named pipe would wait for a writer.
        let descriptor = url.withUnsafeFileSystemRepresentation { path in
            path.map { Darwin.open($0, O_RDONLY | O_NONBLOCK | O_CLOEXEC) } ?? -1
        }
        guard descriptor >= 0 else { throw .cannotOpen(String(cString: strerror(errno))) }
        var mapped = false
        defer { if !mapped { close(descriptor) } }
        var status = stat()
        guard fstat(descriptor, &status) == 0 else { throw .cannotOpen(String(cString: strerror(errno))) }
        guard status.st_mode & S_IFMT == S_IFREG else { throw .cannotOpen("not a regular file") }
        // An empty file cannot be mapped.
        guard status.st_size > 0, let length = Int(exactly: status.st_size) else { throw .truncatedHeader }
        guard let mapping = mmap(nil, length, PROT_READ, MAP_SHARED, descriptor, 0), mapping != MAP_FAILED else {
            throw .cannotOpen(String(cString: strerror(errno)))
        }
        mapped = true
        return (descriptor, mapping, length)
    }
}

/// Everything the header says, checked against the size of the file.
private struct Header {
    private static let magic: [UInt8] = Array("GGUF".utf8)
    private static let maxEntries = 1 << 20
    private static let maxAlignment = 1 << 20
    private static let maxDimensions = 4

    private(set) var metadata: [String: GGUFValue] = [:]
    private(set) var longArrays: [String: GGUFLongArray] = [:]
    private(set) var tensors: [String: TensorInfo] = [:]
    private(set) var unknownTypes: [String: UInt32] = [:]
    private(set) var dataOffset = 0

    init(_ bytes: UnsafeRawBufferPointer) throws(GGUFError) {
        var reader = HeaderReader(bytes: bytes)
        try reader.skip(Self.magic.count)
        guard bytes.prefix(Self.magic.count).elementsEqual(Self.magic) else { throw .badMagic }
        let version = try reader.integer(UInt32.self)
        guard version == 2 || version == 3 else { throw .unsupportedVersion(version) }
        let tensorCount = try reader.integer(UInt64.self)
        let metadataCount = try reader.integer(UInt64.self)
        guard tensorCount <= Self.maxEntries, metadataCount <= Self.maxEntries else { throw .badCount }

        for _ in 0..<metadataCount {
            try readEntry(&reader)
        }
        let alignment = try alignment()
        for _ in 0..<tensorCount {
            try readTensor(&reader, alignment: alignment)
        }
        // Cannot overflow: the position is inside the file and the alignment is at most 1 MiB.
        dataOffset = (reader.position + alignment - 1) / alignment * alignment
        try checkDataFits(fileLength: bytes.count)
        // The padding before the data may be left off only when nothing follows it. Known tensors have been checked
        // above, so a tensor here is of a type whose size we cannot know.
        if dataOffset > bytes.count {
            guard tensorCount == 0 else { throw .truncatedHeader }
            dataOffset = bytes.count
        }
    }

    private mutating func readEntry(_ reader: inout HeaderReader) throws(GGUFError) {
        let key = try reader.string()
        guard metadata[key] == nil, longArrays[key] == nil else { throw .duplicateName(key) }
        let type = try reader.elementType()
        guard type == .array else {
            metadata[key] = try reader.value(type, key: key)
            return
        }
        let (elementType, count) = try reader.arrayStart()
        if count <= HeaderReader.longArrayThreshold {
            metadata[key] = try reader.array(elementType, count: count, key: key, depth: 1)
        } else {
            let start = reader.position
            try reader.skipElements(elementType, count: count)
            longArrays[key] = GGUFLongArray(
                elementType: elementType, count: count, offset: start, byteCount: reader.position - start)
        }
    }

    private func alignment() throws(GGUFError) -> Int {
        guard longArrays["general.alignment"] == nil else { throw .badAlignment }
        guard let value = metadata["general.alignment"] else { return 32 }
        guard case .int(let number) = value, number >= 8, number <= Self.maxAlignment, number & (number - 1) == 0 else {
            throw .badAlignment
        }
        return number
    }

    private mutating func readTensor(_ reader: inout HeaderReader, alignment: Int) throws(GGUFError) {
        let name = try reader.string()
        guard tensors[name] == nil, unknownTypes[name] == nil else { throw .duplicateName(name) }
        let dimensions = try reader.integer(UInt32.self)
        guard dimensions >= 1, dimensions <= Self.maxDimensions else { throw .badShape(name) }
        var shape: [Int] = []
        var elements = 1
        for _ in 0..<dimensions {
            guard let size = Int(exactly: try reader.integer(UInt64.self)), size > 0 else { throw .badShape(name) }
            let (product, overflow) = elements.multipliedReportingOverflow(by: size)
            guard !overflow else { throw .badShape(name) }
            elements = product
            shape.append(size)
        }
        let rawType = try reader.integer(UInt32.self)
        let rawOffset = try reader.integer(UInt64.self)
        guard rawOffset % UInt64(alignment) == 0 else { throw .misalignedTensor(name) }
        guard let offset = Int(exactly: rawOffset) else { throw .truncatedTensorData(name) }

        // The size of an unknown type cannot be known, so it is only refused when someone asks for it.
        guard let type = TensorType(rawValue: rawType) else {
            unknownTypes[name] = rawType
            return
        }
        // A row is packed on its own, so it has to be whole blocks.
        guard shape[0] % type.blockElements == 0 else { throw .badShape(name) }
        let (byteCount, overflow) = (elements / type.blockElements).multipliedReportingOverflow(by: type.blockBytes)
        guard !overflow else { throw .badShape(name) }
        tensors[name] = TensorInfo(name: name, shape: shape, type: type, offset: offset, byteCount: byteCount)
    }

    private func checkDataFits(fileLength: Int) throws(GGUFError) {
        // In the order of the file, so that a shortened file names the same tensor every time.
        for info in tensors.values.sorted(by: { ($0.offset, $0.name) < ($1.offset, $1.name) }) {
            // Written as subtractions so that a huge offset cannot overflow.
            let available = fileLength - dataOffset
            guard available >= 0, info.offset <= available, info.byteCount <= available - info.offset else {
                throw .truncatedTensorData(info.name)
            }
        }
    }
}
