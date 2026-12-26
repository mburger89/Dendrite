import Foundation
import Testing
@testable import DendriteGGUF

private func sample() -> Builder {
    var b = Builder()
    b.metadata = [("general.architecture", .string("qwen35"))]
    b.tensors = [
        Tensor(name: "a.weight", shape: [3, 2], type: 0, offset: 0),
        Tensor(name: "b.weight", shape: [512, 2], type: 23, offset: 32),
    ]
    var data = Data()
    for i in 0..<6 { withUnsafeBytes(of: Float(i).bitPattern.littleEndian) { data.append(contentsOf: $0) } }
    data.append(Data(count: 32 - data.count))
    data.append(Data((0..<(4 * 136)).map { UInt8(truncatingIfNeeded: $0) }))
    b.tensorData = data
    return b
}

@Suite struct ReadingTests {
    @Test func metadataOfEachKind() throws {
        var b = Builder()
        b.metadata = [
            ("u8", .u8(200)), ("i8", .i8(-5)), ("u16", .u16(60000)), ("i16", .i16(-300)),
            ("u32", .u32(4_000_000_000)), ("i32", .i32(-7)), ("u64", .u64(1 << 40)), ("i64", .i64(-(1 << 40))),
            ("f32", .f32(0.5)), ("f64", .f64(1e-300)), ("yes", .bool(1)), ("no", .bool(0)),
            ("text", .string("héllo")), ("empty", .string("")),
            ("sections", .array(5, [.i32(11), .i32(11), .i32(10), .i32(0)])),
            ("tags", .array(8, [.string("x"), .string("y")])),
            ("nested", .array(9, [.array(0, [.u8(1)]), .array(8, [.string("z")])])),
        ]
        let m = try open(b.file).metadata
        #expect(m["u8"] == .int(200))
        #expect(m["i8"] == .int(-5))
        #expect(m["u16"] == .int(60000))
        #expect(m["i16"] == .int(-300))
        #expect(m["u32"] == .int(4_000_000_000))
        #expect(m["i32"] == .int(-7))
        #expect(m["u64"] == .int(1 << 40))
        #expect(m["i64"] == .int(-(1 << 40)))
        #expect(m["f32"] == .float(0.5))
        #expect(m["f64"] == .float(1e-300))
        #expect(m["yes"] == .bool(true))
        #expect(m["no"] == .bool(false))
        #expect(m["text"] == .string("héllo"))
        #expect(m["empty"] == .string(""))
        #expect(m["sections"] == .array([.int(11), .int(11), .int(10), .int(0)]))
        #expect(m["tags"] == .array([.string("x"), .string("y")]))
        #expect(m["nested"] == .array([.array([.int(1)]), .array([.string("z")])]))
        #expect(m.count == b.metadata.count)
    }

    @Test func longListsAreOnlyLocated() throws {
        let tokens = (0..<2000).map { Value.string("t\($0)") }
        var b = Builder()
        b.metadata = [
            ("tokenizer.ggml.tokens", .array(8, tokens)),
            ("tokenizer.ggml.token_type", .array(5, (0..<2000).map { .i32($0) })),
            ("after", .u32(9)),
        ]
        let file = try open(b.file)
        #expect(file.metadata == ["after": .int(9)])
        let list = try #require(file.longArrays["tokenizer.ggml.tokens"])
        #expect(list.elementType == .string)
        #expect(list.count == 2000)
        #expect(list.byteCount == tokens.reduce(0) { $0 + $1.payload.count })
        // The first element starts where the list says: an 8-byte length, then "t0".
        let start = file.mappingBase + list.offset
        #expect(start.loadUnaligned(as: UInt64.self) == 2)
        #expect((start + 8).load(as: UInt8.self) == UInt8(ascii: "t"))
        #expect(file.longArrays["tokenizer.ggml.token_type"]?.byteCount == 8000)
    }

    @Test func shortAndLongSplitAtTheLimit() throws {
        var b = Builder()
        b.metadata = [
            ("short", .array(0, (0..<1024).map { _ in .u8(1) })),
            ("long", .array(0, (0..<1025).map { _ in .u8(1) })),
        ]
        let file = try open(b.file)
        #expect(file.metadata["short"] != nil)
        #expect(file.longArrays["long"]?.count == 1025)
        #expect(file.metadata["long"] == nil)
    }

    @Test func tensorShapeTypeOffsetAndBytes() throws {
        let b = sample()
        let file = try open(b.file)
        let a = try file.tensor("a.weight")
        #expect(a.shape == [3, 2])
        #expect(a.type == .f32)
        #expect(a.offset == 0)
        #expect(a.byteCount == 24)
        #expect(file.tensors["a.weight"]?.byteCount == 24)
        let floats = file.bytes(of: a).bindMemory(to: Float.self)
        #expect(Array(floats) == [0, 1, 2, 3, 4, 5])

        let q = try file.tensor("b.weight")
        #expect(q.type == .iq4_XS)
        #expect(q.offset == 32)
        #expect(q.byteCount == 4 * 136)
        #expect(Array(file.bytes(of: q)) == (0..<(4 * 136)).map { UInt8(truncatingIfNeeded: $0) })
        file.withBytes(of: q) { #expect($0.count == q.byteCount) }

        #expect(file.dataOffset % 32 == 0)
        #expect(file.absoluteOffset(of: q) == file.dataOffset + 32)
        #expect(file.mappingLength == b.file.count)
        #expect(file.bytes(of: q).baseAddress == file.mappingBase + file.absoluteOffset(of: q))
        #expect(Int(bitPattern: file.mappingBase) % Int(getpagesize()) == 0)
    }

    @Test func alignmentComesFromTheMetadata() throws {
        var b = Builder()
        b.alignment = 64
        b.metadata = [("general.alignment", .u32(64))]
        b.tensors = [Tensor(name: "a", shape: [16], type: 0, offset: 0), Tensor(name: "b", shape: [8], type: 0, offset: 64)]
        b.tensorData = Data(count: 96)
        let file = try open(b.file)
        #expect(file.dataOffset % 64 == 0)
        b.tensors[1].offset = 96
        b.tensorData = Data(count: 128)
        #expect(failure(b.file) == .misalignedTensor("b"))
    }

    @Test func sizesOfEveryType() {
        let expected: [(TensorType, Int, Int)] = [
            (.f32, 1, 4), (.f16, 1, 2), (.q4_K, 256, 144), (.q5_K, 256, 176), (.q6_K, 256, 210), (.q8_0, 32, 34),
            (.iq4_XS, 256, 136), (.bf16, 1, 2),
        ]
        for (type, elements, bytes) in expected {
            #expect(type.blockElements == elements)
            #expect(type.blockBytes == bytes)
        }
    }

    /// The number a BF16 tensor has in the file.
    @Test func bf16IsTypeThirty() {
        #expect(TensorType.bf16.rawValue == 30)
    }

    @Test func versionTwoReadsTheSame() throws {
        var b = sample()
        b.version = 2
        #expect(try open(b.file).tensors.count == 2)
    }
}

@Suite struct DamageTests {
    @Test func badMagic() {
        var b = sample()
        b.magic = "GGML"
        #expect(failure(b.file) == .badMagic)
    }

    @Test(arguments: [UInt32(0), 1, 4, 0x0300_0000])
    func unsupportedVersion(_ version: UInt32) {
        var b = sample()
        b.version = version
        #expect(failure(b.file) == .unsupportedVersion(version))
    }

    @Test func truncatedHeader() {
        let header = sample().header
        for length in 0..<header.count {
            #expect(failure(header.prefix(length)) == .truncatedHeader, "length \(length)")
        }
    }

    @Test func truncatedTensorData() {
        let b = sample()
        let file = b.file
        for length in b.header.count..<file.count {
            let error = failure(file.prefix(length))
            #expect(error == .truncatedTensorData("a.weight") || error == .truncatedTensorData("b.weight"), "length \(length)")
        }
    }

    @Test func offsetPastTheEnd() {
        var b = sample()
        b.tensors[1].offset = 1 << 40
        #expect(failure(b.file) == .truncatedTensorData("b.weight"))
        // Adding the start of the data to this offset would overflow.
        b.tensors[1].offset = UInt64(Int.max) - 31
        #expect(failure(b.file) == .truncatedTensorData("b.weight"))
        b.tensors[1].offset = UInt64.max - 31
        #expect(failure(b.file) == .truncatedTensorData("b.weight"))
    }

    @Test func misalignedOffset() {
        var b = sample()
        b.tensors[1].offset = 33
        #expect(failure(b.file) == .misalignedTensor("b.weight"))
    }

    @Test(arguments: [
        [UInt64(1) << 32, 1 << 32],
        [1 << 62, 4],
        [UInt64.max],
        [256, 1 << 31, 1 << 31, 1 << 31],
        [0, 4],
        [],
        [1, 1, 1, 1, 1],
    ])
    func impossibleShapes(_ shape: [UInt64]) {
        for type: UInt32 in [0, 23, 999] {
            var b = sample()
            b.tensors[1] = Tensor(name: "b.weight", shape: shape, type: type, offset: 32)
            #expect(failure(b.file) == .badShape("b.weight"))
        }
    }

    /// Elements fit in an Int but the bytes do not.
    @Test func byteCountThatOverflows() {
        var b = sample()
        b.tensors[1] = Tensor(name: "b.weight", shape: [1 << 62], type: 0, offset: 32)
        #expect(failure(b.file) == .badShape("b.weight"))
    }

    @Test func rowThatIsNotWholeBlocks() {
        var b = sample()
        b.tensors[1].shape = [255, 2]
        #expect(failure(b.file) == .badShape("b.weight"))
    }

    @Test func unknownTypeFailsOnlyWhenAsked() throws {
        var b = sample()
        b.tensors[1].type = 999
        let file = try open(b.file)
        #expect(file.tensors.keys.sorted() == ["a.weight"])
        #expect(try file.tensor("a.weight").byteCount == 24)
        #expect(throws: GGUFError.unknownTensorType(tensor: "b.weight", type: 999)) { try file.tensor("b.weight") }
        #expect(throws: GGUFError.missingTensor("c")) { try file.tensor("c") }
    }

    @Test func hugeCountsAreRefusedBeforeAnythingIsReserved() {
        for count: UInt64 in [1 << 30, 1 << 62, .max] {
            var b = sample()
            b.tensorCount = count
            #expect(failure(b.file) == .badCount)
            b = sample()
            b.metadataCount = count
            #expect(failure(b.file) == .badCount)
        }
    }

    @Test func hugeArraysAndStrings() {
        for type: UInt32 in [0, 4, 8, 9, 10] {
            for count: UInt64 in [1 << 30, 1 << 61, .max] {
                var b = Builder()
                b.metadata = [("k", .array(type, count: count, []))]
                #expect(failure(b.file) == .truncatedHeader, "type \(type) count \(count)")
            }
        }
        for length: UInt64 in [1 << 40, .max] {
            var bytes = Bytes()
            bytes.int(length)
            var b = Builder()
            b.metadata = [("k", Value(type: 8, payload: bytes.data))]
            #expect(failure(b.file) == .truncatedHeader)
        }
    }

    @Test func stringLongerThanWeKeep() {
        var b = Builder()
        b.metadata = [("k", .string(String(repeating: "a", count: (16 << 20) + 1)))]
        #expect(failure(b.file) == .headerTooLarge)
    }

    /// Short lists inside short lists multiply, so the total is capped too.
    @Test func tooManyValuesInAll() {
        let inner = Value.array(0, (0..<1024).map { _ in .u8(0) })
        var b = Builder()
        b.metadata = [("k", .array(9, Array(repeating: inner, count: 1024)))]
        b.metadata.append(("l", .array(9, Array(repeating: inner, count: 8))))
        #expect(failure(b.file) == .headerTooLarge)
    }

    @Test func nestingTooDeep() {
        var v = Value.u8(1)
        var type: UInt32 = 0
        for _ in 0..<50 {
            v = .array(type, [v])
            type = 9
        }
        var b = Builder()
        b.metadata = [("k", v)]
        #expect(failure(b.file) == .nestingTooDeep)
    }

    @Test func unknownValueType() {
        var b = Builder()
        b.metadata = [("k", Value(type: 13, payload: Data(count: 8)))]
        #expect(failure(b.file) == .badValueType(13))
        b.metadata = [("k", .array(13, [.u8(0)]))]
        #expect(failure(b.file) == .badValueType(13))
    }

    @Test func valuesThatDoNotFit() {
        var b = Builder()
        b.metadata = [("k", .u64(.max))]
        #expect(failure(b.file) == .badValue("k"))
        b.metadata = [("k", .bool(2))]
        #expect(failure(b.file) == .badValue("k"))
        b.metadata = [("k", Value(type: 8, payload: Data([1, 0, 0, 0, 0, 0, 0, 0, 0xFF])))]
        #expect(failure(b.file) == .badText)
    }

    @Test func repeatedNames() {
        var b = sample()
        b.metadata.append(("general.architecture", .u8(1)))
        #expect(failure(b.file) == .duplicateName("general.architecture"))
        b = sample()
        b.tensors[1].name = "a.weight"
        #expect(failure(b.file) == .duplicateName("a.weight"))
    }

    @Test(arguments: [Value.u32(0), .u32(1), .u32(2), .u32(4), .u32(3), .u32(24), .u32(1 << 31), .string("32"), .i32(-32)])
    func badAlignment(_ value: Value) {
        var b = sample()
        b.metadata.append(("general.alignment", value))
        #expect(failure(b.file) == .badAlignment)
    }

    /// The padding before the data may be missing only when there is no data to find.
    @Test func dataStartPastTheEnd() throws {
        var b = Builder()
        b.metadata = [("k", .u8(1))]
        #expect(b.header.count % 32 != 0)
        let empty = try open(b.header)
        #expect(empty.dataOffset == empty.mappingLength)

        // Only a tensor of a type we do not know, so no size check can notice the missing bytes.
        b.tensors = [Tensor(name: "t", shape: [8], type: 999, offset: 0)]
        #expect(b.header.count % 32 != 0)
        #expect(failure(b.header) == .truncatedHeader)
        #expect(try open(b.file).dataOffset == b.file.count)
    }

    @Test func longListOfListsIsSteppedOver() throws {
        var b = Builder()
        let inner = Value.array(8, [.string("ab"), .string("")])
        b.metadata = [("lists", .array(9, Array(repeating: inner, count: 1025))), ("after", .u32(7))]
        let file = try open(b.file)
        #expect(file.metadata == ["after": .int(7)])
        #expect(file.longArrays["lists"]?.byteCount == 1025 * inner.payload.count)
    }

    @Test func repeatedLongList() {
        var b = Builder()
        let list = Value.array(0, (0..<1025).map { _ in .u8(0) })
        b.metadata = [("k", list), ("k", list)]
        #expect(failure(b.file) == .duplicateName("k"))
    }

    @Test func alignmentThatIsALongList() {
        var b = Builder()
        b.metadata = [("general.alignment", .array(4, (0..<1025).map { _ in .u32(32) }))]
        #expect(failure(b.file) == .badAlignment)
    }

    @Test func notAFile() {
        let directory = FileManager.default.temporaryDirectory
        #expect(throws: GGUFError.self) { try GGUFFile(url: directory) }
        #expect(throws: GGUFError.self) { try GGUFFile(url: directory.appendingPathComponent("nothing-\(UUID())")) }
    }

    /// Damage in any one place gives a file or an error, never a crash.
    @Test func everyByteOverwritten() {
        var b = sample()
        b.metadata.append(("list", .array(8, [.string("x"), .string("y")])))
        b.metadata.append(("general.alignment", .u32(32)))
        let good = b.file
        for index in 0..<b.header.count {
            for byte: UInt8 in [0x00, 0x01, 0x09, 0x7F, 0x80, 0xFF] {
                var bad = good
                bad[index] = byte
                guard let file = try? open(bad) else { continue }
                for info in file.tensors.values {
                    #expect(file.absoluteOffset(of: info) + info.byteCount <= file.mappingLength)
                }
            }
        }
    }
}

private let modelPath = ProcessInfo.processInfo.environment["DENDRITE_MODEL"]
/// The 27B IQ4_XS file, told by its size: a fault in how types or shapes are read must fail its tests, not skip them.
/// Shapes, types and counts below are written down from it; other files are not held to them.
private let namesThe27BIQ4File: Bool = {
    guard let modelPath else { return false }
    let file = URL(fileURLWithPath: modelPath).resolvingSymlinksInPath()
    return (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize) == 15_309_039_200
}()

@Suite(.enabled(if: modelPath != nil, "DENDRITE_MODEL is not set"))
struct ModelTests {
    private func model() throws -> GGUFFile {
        try GGUFFile(url: URL(fileURLWithPath: try #require(modelPath)))
    }

    private func check(_ file: GGUFFile, _ name: String, _ shape: [Int], _ type: TensorType) throws {
        let t = try file.tensor(name)
        #expect(t.shape == shape, "\(name)")
        #expect(t.type == type, "\(name)")
    }

    /// Shapes are inputs first: the plan's "5120→6144" is [5120, 6144].
    @Test(.enabled(if: namesThe27BIQ4File, "written down from the 27B IQ4_XS file"))
    func shapesAndTypes() throws {
        let f = try model()
        #expect(f.metadata["general.architecture"] == .string("qwen35"))
        #expect(f.metadata["qwen35.block_count"] == .int(65))
        #expect(f.metadata["qwen35.nextn_predict_layers"] == .int(1))
        #expect(f.metadata["qwen35.embedding_length"] == .int(5120))
        #expect(f.metadata["qwen35.feed_forward_length"] == .int(17408))
        #expect(f.metadata["qwen35.attention.layer_norm_rms_epsilon"] == .float(Double(Float(1e-6))))
        #expect(f.metadata["qwen35.ssm.time_step_rank"] == .int(48))
        #expect(f.metadata["qwen35.ssm.group_count"] == .int(16))
        #expect(f.metadata["qwen35.ssm.state_size"] == .int(128))
        #expect(f.metadata["qwen35.attention.head_count"] == .int(24))
        #expect(f.metadata["qwen35.attention.head_count_kv"] == .int(4))
        #expect(f.metadata["qwen35.attention.key_length"] == .int(256))
        #expect(f.metadata["qwen35.rope.dimension_sections"] == .array([.int(11), .int(11), .int(10), .int(0)]))
        #expect(f.metadata["qwen35.rope.freq_base"] == .float(1e7))
        #expect(f.longArrays["tokenizer.ggml.tokens"]?.count == 248320)

        try check(f, "blk.0.attn_qkv.weight", [5120, 10240], .q5_K)
        try check(f, "blk.0.attn_gate.weight", [5120, 6144], .iq4_XS)
        try check(f, "blk.0.ssm_alpha.weight", [5120, 48], .iq4_XS)
        try check(f, "blk.0.ssm_beta.weight", [5120, 48], .iq4_XS)
        try check(f, "blk.0.ssm_out.weight", [6144, 5120], .iq4_XS)
        try check(f, "blk.0.ssm_conv1d.weight", [4, 10240], .f32)
        try check(f, "blk.0.ssm_a", [48], .f32)
        try check(f, "blk.0.ssm_dt.bias", [48], .f32)
        try check(f, "blk.0.ssm_norm.weight", [128], .f32)

        for layer in [3, 64] {
            try check(f, "blk.\(layer).attn_q.weight", [5120, 12288], .iq4_XS)
            try check(f, "blk.\(layer).attn_k.weight", [5120, 1024], .iq4_XS)
            try check(f, "blk.\(layer).attn_output.weight", [6144, 5120], .iq4_XS)
            try check(f, "blk.\(layer).attn_v.weight", [5120, 1024], .q5_K)
            try check(f, "blk.\(layer).attn_q_norm.weight", [256], .f32)
            try check(f, "blk.\(layer).attn_k_norm.weight", [256], .f32)
        }
        try check(f, "blk.64.nextn.eh_proj.weight", [10240, 5120], .iq4_XS)
        for name in ["enorm", "hnorm", "shared_head_norm"] {
            try check(f, "blk.64.nextn.\(name).weight", [5120], .f32)
        }
        for layer in 0..<65 {
            try check(f, "blk.\(layer).attn_norm.weight", [5120], .f32)
            try check(f, "blk.\(layer).post_attention_norm.weight", [5120], .f32)
            try check(f, "blk.\(layer).ffn_up.weight", [5120, 17408], .iq4_XS)
            try check(f, "blk.\(layer).ffn_gate.weight", [5120, 17408], .iq4_XS)
            try check(f, "blk.\(layer).ffn_down.weight", [17408, 5120], .iq4_XS)
        }
        try check(f, "output.weight", [5120, 248320], .q6_K)
    }

    /// A wrong block size would leave gaps or overlaps between neighbouring tensors.
    @Test func tensorsFillTheFileWithoutGaps() throws {
        let f = try model()
        let ordered = f.tensors.values.sorted { $0.offset < $1.offset }
        if namesThe27BIQ4File { #expect(ordered.count == 866) }
        var next = 0
        for t in ordered {
            #expect(t.offset == next, "\(t.name)")
            next = (t.offset + t.byteCount + 31) / 32 * 32
        }
        #expect(f.dataOffset + next == f.mappingLength)
    }
}
