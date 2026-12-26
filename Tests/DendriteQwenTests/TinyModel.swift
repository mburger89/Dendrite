import DendriteGGUF
import DendriteOps
import Foundation

/// A GGUF file of a made-up qwen35: two delta-net layers and one of attention, with a model's head sizes but narrow
/// rows and a small vocabulary, filled with random Float32. The vocabulary is over 4096, so that the search for the
/// best token takes more than one chunk.
struct TinyModel {
    static let width = 64, feedForward = 96, vocabulary = 9000
    /// This model's own widths, and whether its matrices are packed: the narrow Float32 one unless asked otherwise.
    let rowWidth: Int, tokenCount: Int
    private let packed: Bool
    let heads: HeadCounts

    struct Tensor {
        var shape: [Int]
        var type: TensorType = .f32
        var data: Data
        /// A type number written in place of `type`'s, for a type that `TensorType` does not list.
        var rawType: UInt32?
    }

    var tensors: [String: Tensor] = [:]
    var integers: [String: Int] = [
        "block_count": 3, "embedding_length": width, "feed_forward_length": feedForward,
        "full_attention_interval": 3, "attention.head_count_kv": 4,
        "attention.key_length": 256, "attention.value_length": 256, "rope.dimension_count": 64, "ssm.conv_kernel": 4,
        "ssm.state_size": 128, "ssm.group_count": 16,
    ]
    /// Metadata written as 64-bit integers, for values that 32 bits cannot hold. It wins over `integers`.
    var wideIntegers: [String: Int64] = [:]
    private var random: UInt64

    mutating func floats(_ count: Int, _ range: ClosedRange<Float>) -> [Float] {
        (0..<count).map { _ in
            random = random &* 6364136223846793005 &+ 1442695040888963407
            return range.lowerBound + Float(random >> 40) / Float(1 << 24) * (range.upperBound - range.lowerBound)
        }
    }

    mutating func add(_ name: String, _ shape: [Int], _ range: ClosedRange<Float>) {
        // The kernels read packed rows in blocks of 256 weights; the embedding is never packed this way.
        if packed, shape.count == 2, shape[0] % 256 == 0, name != "token_embd.weight" {
            tensors[name] = Tensor(shape: shape, type: .q6_K, data: blocks(shape.reduce(1, *) / 256, range.upperBound))
            return
        }
        let values = floats(shape.reduce(1, *), range)
        tensors[name] = Tensor(shape: shape, data: values.withUnsafeBytes { Data($0) })
    }

    /// `count` Q6_K blocks with weights of at most `bound`, drawn from a pool of random ones: making each weight by
    /// itself would take far longer than the tests that use them.
    private mutating func blocks(_ count: Int, _ bound: Float) -> Data {
        let d = Float16(bound / 3200).bitPattern
        let pool = (0..<1021).map { _ in
            floats(192, 0...255).map { UInt8($0) } + floats(16, -100...100).map { UInt8(bitPattern: Int8($0)) }
                + [UInt8(d & 255), UInt8(d >> 8)]
        }
        var data = Data(capacity: count * 210)
        for _ in 0..<count { data.append(contentsOf: pool[Int(floats(1, 0...1020)[0])]) }
        return data
    }

    /// With `guessing`, a fourth block as the guessing (MTP) layer: an attention layer with `nextn.*` tensors around it.
    init(seed: UInt64, guessing: Bool = false, width: Int = TinyModel.width, vocabulary: Int = TinyModel.vocabulary,
         packed: Bool = false, heads: HeadCounts = .qwen27B) {
        random = seed
        (rowWidth, tokenCount, self.packed, self.heads) = (width, vocabulary, packed, heads)
        integers["embedding_length"] = width
        integers["attention.head_count"] = heads.query
        integers["ssm.time_step_rank"] = heads.deltaValues
        let shape = DeltaNetShape(heads), queries = heads.query * 256
        integers["ssm.inner_size"] = shape.outputs
        let w = width, ff = Self.feedForward, v = vocabulary
        add("token_embd.weight", [w, v], -1...1)
        add("output_norm.weight", [w], 0.5...1.5)
        add("output.weight", [w, v], -1...1)
        for index in 0..<(guessing ? 4 : 3) {
            let prefix = "blk.\(index)."
            add(prefix + "attn_norm.weight", [w], 0.5...1.5)
            add(prefix + "post_attention_norm.weight", [w], 0.5...1.5)
            add(prefix + "ffn_gate.weight", [w, ff], -0.3...0.3)
            add(prefix + "ffn_up.weight", [w, ff], -0.3...0.3)
            add(prefix + "ffn_down.weight", [ff, w], -0.2...0.2)
            if index >= 2 {
                add(prefix + "attn_q_norm.weight", [256], 0.5...1.5)
                add(prefix + "attn_k_norm.weight", [256], 0.5...1.5)
                add(prefix + "attn_q.weight", [w, 2 * queries], -0.6...0.6)
                add(prefix + "attn_k.weight", [w, 1024], -0.6...0.6)
                add(prefix + "attn_v.weight", [w, 1024], -0.3...0.3)
                add(prefix + "attn_output.weight", [queries, w], -0.05...0.05)
            } else {
                add(prefix + "attn_qkv.weight", [w, shape.channels], -0.5...0.5)
                add(prefix + "attn_gate.weight", [w, shape.outputs], -0.5...0.5)
                add(prefix + "ssm_alpha.weight", [w, shape.valueHeads], -0.3...0.3)
                add(prefix + "ssm_beta.weight", [w, shape.valueHeads], -0.3...0.3)
                add(prefix + "ssm_conv1d.weight", [4, shape.channels], -0.7...0.7)
                add(prefix + "ssm_a", [shape.valueHeads], -0.5 ... -0.001)
                add(prefix + "ssm_dt.bias", [shape.valueHeads], -2...1)
                add(prefix + "ssm_norm.weight", [128], 0.5...1.5)
                add(prefix + "ssm_out.weight", [shape.outputs, w], -0.05...0.05)
            }
        }
        if guessing {
            integers["block_count"] = 4
            integers["nextn_predict_layers"] = 1
            add("blk.3.nextn.eh_proj.weight", [2 * w, w], -0.3...0.3)
            for name in ["enorm", "hnorm", "shared_head_norm"] { add("blk.3.nextn.\(name).weight", [w], 0.5...1.5) }
        }
    }

    func values(_ name: String) -> [Float] {
        tensors[name]?.data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } ?? []
    }

    func open() throws -> GGUFFile {
        let url = try write()
        defer { try? FileManager.default.removeItem(at: url) }
        return try GGUFFile(url: url)  // The mapping outlives the name.
    }

    /// The model as a file in the temporary folder, for the caller to remove.
    func write() throws -> URL {
        var header = Data(), data = Data()
        func put<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { header.append(contentsOf: $0) }
        }
        func put(_ text: String) {
            put(UInt64(text.utf8.count))
            header.append(contentsOf: text.utf8)
        }
        header.append(contentsOf: "GGUF".utf8)
        put(UInt32(3))
        put(UInt64(tensors.count))
        put(UInt64(Set(integers.keys).union(wideIntegers.keys).count + 2))
        for (key, value) in wideIntegers.sorted(by: { $0.key < $1.key }) {
            put("qwen35.\(key)")
            put(UInt32(11))  // i64
            put(value)
        }
        for (key, value) in integers.sorted(by: { $0.key < $1.key }) where wideIntegers[key] == nil {
            put("qwen35.\(key)")
            put(UInt32(4))  // u32
            put(UInt32(value))
        }
        for (key, value) in [("rope.freq_base", Float(1e7)), ("attention.layer_norm_rms_epsilon", Float(1e-6))] {
            put("qwen35.\(key)")
            put(UInt32(6))  // f32
            put(value.bitPattern)
        }
        for (name, tensor) in tensors.sorted(by: { $0.key < $1.key }) {
            put(name)
            put(UInt32(tensor.shape.count))
            for size in tensor.shape { put(UInt64(size)) }
            put(tensor.rawType ?? tensor.type.rawValue)
            put(UInt64(data.count))
            data.append(tensor.data)
            while data.count % 32 != 0 { data.append(0) }
        }
        while header.count % 32 != 0 { header.append(0) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("dendrite-\(UUID().uuidString).gguf")
        try (header + data).write(to: url)
        return url
    }
}
