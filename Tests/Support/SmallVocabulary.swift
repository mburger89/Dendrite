import DendriteGGUF
import Foundation

/// Made-up vocabularies, so that the file's mistakes and the merge order can be tried without the model.
/// `numbers` and `flags` are further settings of the header, such as a start token and whether it is added.
package func openVocabulary(pre: String, tokens: [String], types: [Int32], merges: [String],
                            numbers: [String: UInt32] = [:], flags: [String: Bool] = [:]) throws -> GGUFFile {
    var data = Data()
    func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
    func string(_ text: String) {
        put(UInt64(text.utf8.count))
        data.append(contentsOf: text.utf8)
    }
    func strings(_ key: String, _ values: [String]) {
        string(key)
        put(UInt32(9))
        put(UInt32(8))
        put(UInt64(values.count))
        values.forEach(string)
    }
    data.append(contentsOf: "GGUF".utf8)
    put(UInt32(3))
    put(UInt64(0))
    put(UInt64(4 + numbers.count + flags.count))
    string("tokenizer.ggml.pre")
    put(UInt32(8))
    string(pre)
    strings("tokenizer.ggml.tokens", tokens)
    strings("tokenizer.ggml.merges", merges)
    string("tokenizer.ggml.token_type")
    put(UInt32(9))
    put(UInt32(5))
    put(UInt64(types.count))
    types.forEach { put($0) }
    for (key, value) in numbers {
        string(key)
        put(UInt32(4))
        put(value)
    }
    for (key, value) in flags {
        string(key)
        put(UInt32(7))
        put(UInt8(value ? 1 : 0))
    }
    let url = FileManager.default.temporaryDirectory.appending(path: "dendrite-\(UUID().uuidString).gguf")
    try data.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    return try GGUFFile(url: url)
}
