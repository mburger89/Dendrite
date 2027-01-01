import Foundation
import llama

/// The model file's metadata and tensor table, read with ggml's GGUF reader; tensor data is read on demand.
final class ModelFile {
    private let gguf: OpaquePointer
    private var meta: OpaquePointer?
    private let handle: FileHandle

    init(_ path: String) throws {
        var context: OpaquePointer?
        let opened = withUnsafeMutablePointer(to: &context) {
            gguf_init_from_file(path, gguf_init_params(no_alloc: true, ctx: $0))
        }
        gguf = try require(opened, "could not read the model file")
        meta = context
        handle = try FileHandle(forReadingFrom: URL(fileURLWithPath: path))
    }

    deinit {
        gguf_free(gguf)
        if let meta { ggml_free(meta) }
    }

    func info(_ name: String) throws -> (type: ggml_type, ne: [Int], bytes: Int) {
        let t: Tensor = try require(ggml_get_tensor(meta, name), "the model has no \(name)")
        var ne = t.ne
        while ne.count > 1, ne.last == 1 { ne.removeLast() }
        return (t.pointee.type, ne, ggml_nbytes(t))
    }

    func data(_ name: String) throws -> Data {
        let id = gguf_find_tensor(gguf, name)
        guard id >= 0 else { throw CheckError("the model has no \(name)") }
        let bytes = try info(name).bytes
        try handle.seek(toOffset: UInt64(gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id)))
        var data = Data()
        data.reserveCapacity(bytes)
        while data.count < bytes {
            guard let part = try handle.read(upToCount: bytes - data.count), !part.isEmpty else { throw CheckError("\(name) is cut short") }
            data.append(part)
        }
        return data
    }

    /// The chosen rows of a quantised table as Float32, unpacked on the CPU.
    func floatRows(_ name: String, _ rows: [Int32]) throws -> [Float] {
        let info = try info(name)
        let width = info.ne[0], rowBytes = info.bytes / info.ne[1]
        let convert = try require(ggml_get_type_traits(info.type)?.pointee.to_float, "\(name): no way to read this type")
        let data = try data(name)
        var out = [Float](repeating: 0, count: width * rows.count)
        data.withUnsafeBytes { bytes in
            out.withUnsafeMutableBufferPointer { values in
                for (i, row) in rows.enumerated() {
                    convert(bytes.base + Int(row) * rowBytes, values.base + i * width, Int64(width))
                }
            }
        }
        return out
    }

    private func key(_ name: String) throws -> Int64 {
        let id = gguf_find_key(gguf, name)
        guard id >= 0 else { throw CheckError("the model has no \(name)") }
        return id
    }

    func uint(_ name: String) throws -> Int { Int(gguf_get_val_u32(gguf, try key(name))) }
    /// nil when the file does not have the key.
    func optionalUint(_ name: String) -> Int? {
        let id = gguf_find_key(gguf, name)
        return id < 0 ? nil : Int(gguf_get_val_u32(gguf, id))
    }
    func optionalString(_ name: String) -> String? {
        let id = gguf_find_key(gguf, name)
        guard id >= 0, gguf_get_kv_type(gguf, id) == GGUF_TYPE_STRING else { return nil }
        return String(cString: gguf_get_val_str(gguf, id))
    }
    /// The entries of an array; 0 when the file does not have it.
    func count(_ name: String) -> Int {
        let id = gguf_find_key(gguf, name)
        return id >= 0 && gguf_get_kv_type(gguf, id) == GGUF_TYPE_ARRAY ? gguf_get_arr_n(gguf, id) : 0
    }
    func has(_ name: String) -> Bool { ggml_get_tensor(meta, name) != nil }
    /// The tensor's type as ggml names it, in capitals where llama.cpp writes them so; nil when the file has no such tensor.
    func typeName(_ name: String) -> String? {
        has(name) ? (try? info(name)).map { String(cString: ggml_type_name($0.type)).uppercased() } : nil
    }
    func float(_ name: String) throws -> Float { gguf_get_val_f32(gguf, try key(name)) }

    func ints(_ name: String) throws -> [Int32] {
        let id = try key(name)
        let data = try require(gguf_get_arr_data(gguf, id), "\(name) is empty")
        return Array(UnsafeBufferPointer(start: data.assumingMemoryBound(to: Int32.self), count: gguf_get_arr_n(gguf, id)))
    }
}

/// One copy of a set of weight matrices on the GPU.
struct Weights {
    let tensors: [String: Tensor]
    subscript(name: String) -> Tensor {
        guard let tensor = tensors[name] else { preconditionFailure("no weight \(name)") }
        return tensor
    }

    /// `copies` separate copies of the named tensors, so that repeats of a timing read different memory.
    static func load(_ file: ModelFile, _ names: [String], copies: Int, into store: Store, _ metal: Metal) throws -> [Weights] {
        var sets: [[String: Tensor]] = []
        for _ in 0..<copies {
            var set: [String: Tensor] = [:]
            for name in names {
                let info = try file.info(name)
                set[name] = try store.tensor(info.type, info.ne)
            }
            sets.append(set)
        }
        try store.allocate(metal)
        for name in names {
            let data = try file.data(name)
            for set in sets {
                let tensor = try require(set[name], "no tensor \(name)")
                data.withUnsafeBytes { ggml_backend_tensor_set(tensor, $0.baseAddress, 0, $0.count) }
            }
        }
        return sets.map { Weights(tensors: $0) }
    }

    /// Copies so that together they hold at least 256 MB.
    static func copies(_ file: ModelFile, _ names: [String]) throws -> Int {
        let bytes = try names.reduce(0) { $0 + (try file.info($1).bytes) }
        return max(1, (256_000_000 + bytes - 1) / bytes)
    }
}
