import Darwin
import Foundation
import Testing
@testable import DendriteGGUF

private let page = Int(getpagesize())

/// A file whose one tensor fills a few pages with bytes that differ from place to place.
private func largeFile(pages: Int = 8) throws -> URL {
    var b = Builder()
    let data = Data((0..<pages * page).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ $0 >> 8) })
    b.tensors = [Tensor(name: "a.weight", shape: [UInt64(data.count / 4)], type: 0, offset: 0)]
    b.tensorData = data
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
    try b.file.write(to: url)
    return url
}

/// The bytes in a new file, in whole pages from a page boundary and with the cache off, so that none of it is kept in
/// memory.
private func writtenPastTheCache(_ bytes: Data) throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
    let length = (bytes.count + page - 1) / page * page
    let block = UnsafeMutableRawBufferPointer.allocate(byteCount: length, alignment: page)
    defer { block.deallocate() }
    block.initializeMemory(as: UInt8.self, repeating: 0)
    block.copyBytes(from: bytes)
    let descriptor = open(url.path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
    try #require(descriptor >= 0)
    defer { close(descriptor) }
    try #require(fcntl(descriptor, F_NOCACHE, 1) == 0)
    try #require(write(descriptor, block.baseAddress, length) == length)
    return url
}

private func large() throws -> GGUFFile {
    let url = try largeFile()
    defer { try? FileManager.default.removeItem(at: url) }
    return try GGUFFile(url: url)
}

/// How many of this process's descriptors are open on the file.
private func descriptors(on url: URL) -> Int {
    guard let real = realpath(url.path, nil) else { return -1 }
    defer { free(real) }
    var path = [CChar](repeating: 0, count: Int(PATH_MAX))
    return (0..<1024).count { fcntl($0, F_GETPATH, &path) == 0 && strcmp(path, real) == 0 }
}

/// Stands for `pread` and notes what is asked of it.
private struct Reads {
    var ranges: [Range<Int>] = []
    var bytes: [Int: UInt8] = [:]
    var times: [Int: Int] = [:]

    mutating func read(_ file: GGUFFile, _ buffer: UnsafeMutableRawPointer, _ count: Int, _ offset: Int,
                       atMost: Int = .max) -> Int {
        let got = file.read(into: buffer, count: min(count, atMost), at: offset)
        guard got > 0 else { return got }
        ranges.append(offset..<offset + got)
        for i in 0..<got {
            bytes[offset + i] = buffer.load(fromByteOffset: i, as: UInt8.self)
            times[offset + i, default: 0] += 1
        }
        return got
    }
}

private func nothingThere(_ first: Int, _ count: Int) -> [Bool] { [Bool](repeating: false, count: count) }

struct PageInTests {
    @Test func allPiecesAreReportedAndRiseToTheWhole() throws {
        let file = try large()
        var reported: [(Int, Int)] = []
        let all = file.mappingLength
        #expect(try file.pageIn([0..<all], pieceBytes: page) { reported.append(($0, $1)); return true })
        #expect(reported.count == (all + page - 1) / page)
        #expect(reported.map(\.0) == reported.indices.map { min(($0 + 1) * page, all) })
        #expect(reported.allSatisfy { $0.1 == all })
    }

    @Test func aStopReturnsFalseAtTheFirstPieceAndAtTheLast() throws {
        let file = try large()
        var calls = 0
        #expect(try !file.pageIn([0..<3 * page], pieceBytes: page) { _, _ in calls += 1; return false })
        #expect(calls == 1)
        #expect(try !file.pageIn([0..<3 * page], pieceBytes: page) { done, total in done < total })
    }

    @Test func rangesAtTheEndOfTheFileStopThere() throws {
        let file = try large()
        let end = file.mappingLength
        var reads = Reads(), last = (0, 0)
        #expect(try file.pageIn([end - 10..<end + 3 * page], pieceBytes: page, residency: nothingThere) {
            reads.read(file, $0, $1, $2)
        } onPiece: { last = ($0, $1); return true })
        #expect(last == (10, 10))
        #expect(reads.ranges == [end - 10..<end])
        var calls = 0
        #expect(try file.pageIn([end + page..<end + 2 * page]) { _, _ in calls += 1; return true })
        #expect(calls == 0)
    }

    @Test func overlappingAndTouchingRangesAreReadOnce() throws {
        let file = try large()
        var reads = Reads(), last = (0, 0)
        let ranges = [page..<2 * page, 100..<page + 50, 2 * page..<3 * page, 100..<200, 5 * page..<5 * page + 7]
        #expect(try file.pageIn(ranges, pieceBytes: 1000, residency: nothingThere) {
            reads.read(file, $0, $1, $2)
        } onPiece: { last = ($0, $1); return true })
        let union = 3 * page - 100 + 7
        #expect(last == (union, union))
        #expect(reads.times.count == union && reads.times.values.allSatisfy { $0 == 1 })
        #expect(reads.bytes.allSatisfy { file.mappingBase.load(fromByteOffset: $0.key, as: UInt8.self) == $0.value })
    }

    @Test func onlyThePagesThatAreMissingAreRead() throws {
        let file = try large()
        var reads = Reads(), last = (0, 0)
        // The odd pages are there.
        let odd: (Int, Int) -> [Bool] = { first, count in (first..<first + count).map { $0 % 2 == 1 } }
        #expect(try file.pageIn([100..<4 * page + 100], pieceBytes: 3 * page, residency: odd) {
            reads.read(file, $0, $1, $2)
        } onPiece: { last = ($0, $1); return true })
        #expect(last == (4 * page, 4 * page))
        let missing = Set(100..<page).union(2 * page..<3 * page).union(4 * page..<4 * page + 100)
        #expect(Set(reads.times.keys) == missing)
    }

    /// Where every page is said to be in memory, the pieces run through without a read. The word is the test's own:
    /// macOS may drop a page of the file at any time.
    @Test func nothingIsReadWhenAllIsThere() throws {
        let file = try large()
        var reads = 0, last = (0, 0)
        let all = file.mappingLength
        #expect(try file.pageIn([0..<all], pieceBytes: page, residency: { _, count in
            [Bool](repeating: true, count: count)
        }) { _, count, _ in
            reads += 1
            return count
        } onPiece: { last = ($0, $1); return true })
        #expect(reads == 0 && last == (all, all))
    }

    /// A file written past the cache is not in memory. The header's pages are touched by opening it, and some behind
    /// them may come along, so the last ones of a long file are asked about.
    @Test func pagesThatAreNotInMemoryAreSaidToBeMissing() throws {
        let cached = try largeFile(pages: 1024)
        defer { try? FileManager.default.removeItem(at: cached) }
        let url = try writtenPastTheCache(Data(contentsOf: cached))
        defer { try? FileManager.default.removeItem(at: url) }
        let file = try GGUFFile(url: url)
        let last = file.mappingLength / page - 8
        #expect(file.residentPages(from: last, count: 8) == [Bool](repeating: false, count: 8))

        var reads = 0
        let range = last * page..<(last + 8) * page
        #expect(try file.pageIn([range], pieceBytes: 8 * page, residency: file.residentPages) {
            reads += 1
            return file.read(into: $0, count: $1, at: $2)
        } onPiece: { _, _ in true })
        #expect(reads > 0)
        #expect(file.residentPages(from: last, count: 8) == [Bool](repeating: true, count: 8))
    }

    @Test func aShortReadGoesOnAndAnInterruptedOneIsRepeated() throws {
        let file = try large()
        var reads = Reads(), calls = 0
        #expect(try file.pageIn([0..<2 * page], pieceBytes: page, residency: nothingThere) {
            calls += 1
            if calls % 3 == 0 {
                errno = EINTR
                return -1
            }
            return reads.read(file, $0, $1, $2, atMost: 1000)
        } onPiece: { _, _ in true })
        #expect(reads.times.count == 2 * page && reads.times.values.allSatisfy { $0 == 1 })
    }

    @Test(arguments: [(0, Int32(0)), (-1, EIO)])
    func aReadThatFailsIsAnError(result: Int, code: Int32) throws {
        let file = try large()
        #expect(throws: GGUFError.self) {
            _ = try file.pageIn([0..<page], pieceBytes: page, residency: nothingThere) { _, _, _ in
                errno = code
                return result
            } onPiece: { _, _ in true }
        }
    }

    @Test func readingARangeGivesItsBytesOrThrows() throws {
        let file = try large()
        let range = page - 3..<2 * page + 5
        var bytes = [UInt8](repeating: 0, count: range.count)
        try bytes.withUnsafeMutableBytes { try file.read(range, into: #require($0.baseAddress)) }
        #expect(bytes.elementsEqual(UnsafeRawBufferPointer(start: file.mappingBase + range.lowerBound, count: range.count)))
        // One byte more than the file has.
        var two: UInt16 = 0
        _ = withUnsafeMutableBytes(of: &two) { into in
            #expect(throws: GGUFError.self) {
                try file.read(file.mappingLength - 1..<file.mappingLength + 1, into: try #require(into.baseAddress))
            }
        }
    }

    @Test func theDescriptorIsKeptAsLongAsTheFile() throws {
        let url = try largeFile(pages: 1)
        defer { try? FileManager.default.removeItem(at: url) }
        var file: GGUFFile? = try GGUFFile(url: url)
        weak let gone = file
        #expect(descriptors(on: url) == 1)
        file = nil
        #expect(gone == nil && descriptors(on: url) == 0)
    }

    @Test func aFileThatIsRefusedLeavesNoDescriptor() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
        defer { try? FileManager.default.removeItem(at: url) }
        for bytes in [Data("not a model".utf8), Data()] {
            try bytes.write(to: url)
            #expect(throws: GGUFError.self) { try GGUFFile(url: url) }
            #expect(descriptors(on: url) == 0)
        }
    }
}
