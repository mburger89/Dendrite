import Foundation

/// `index.json` of one captured case (see CAPTURES.md).
struct CaseIndex: Codable {
    struct Entry: Codable { var shape: [Int] }
    var `case`: String
    var rows: Int
    var depth: Int
    var tokens: [Int32]
    var positions: [Int32]
    var logitRows: [Int]
    var tensors: [String: Entry]
    /// 1 when llama.cpp took every token by itself (`capture --rows 1`); nil for the cases taken in one step each.
    var atOnce: Int?
}

/// A captured case on disk.
struct CapturedCase {
    let directory: URL
    let index: CaseIndex

    init(_ directory: URL) throws {
        self.directory = directory
        index = try JSONDecoder().decode(CaseIndex.self, from: Data(contentsOf: directory.appendingPathComponent("index.json")))
    }

    func has(_ name: String) -> Bool { index.tensors[name] != nil }

    func shape(_ name: String) throws -> [Int] {
        guard let entry = index.tensors[name] else { throw CheckError("\(index.case) has no \(name)") }
        return entry.shape
    }

    func values(_ name: String) throws -> [Float] {
        let data = try Data(contentsOf: directory.appendingPathComponent("\(name).f32"))
        let count = try shape(name).reduce(1, *)
        guard data.count == count * 4 else { throw CheckError("\(name): \(data.count) bytes, expected \(count * 4)") }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}

extension CapturedCase {
    /// A case still being written, before its index is on disk.
    static func raw(_ directory: URL, _ index: CaseIndex) -> CapturedCase { CapturedCase(directory: directory, index: index) }

    private init(directory: URL, index: CaseIndex) {
        self.directory = directory
        self.index = index
    }
}
