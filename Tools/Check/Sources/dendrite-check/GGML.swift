import Foundation
import llama

/// A tensor as ggml's C API hands it out.
typealias Tensor = UnsafeMutablePointer<ggml_tensor>

struct CheckError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func require<T>(_ value: T?, _ what: String) throws -> T {
    guard let value else { throw CheckError(what) }
    return value
}

extension UnsafeMutablePointer where Pointee == ggml_tensor {
    /// Extents and byte strides, fastest axis first.
    var ne: [Int] { [Int(pointee.ne.0), Int(pointee.ne.1), Int(pointee.ne.2), Int(pointee.ne.3)] }
    var nb: [Int] { [Int(pointee.nb.0), Int(pointee.nb.1), Int(pointee.nb.2), Int(pointee.nb.3)] }
    var name: String { String(cString: ggml_get_name(self)) }
    var op: ggml_op { pointee.op }
    func src(_ i: Int) -> Tensor? {
        withUnsafeBytes(of: pointee.src) { $0.bindMemory(to: Tensor?.self)[i] }
    }
}

/// The elements of a strided F32 or F16 layout as Float, in order, fastest axis first. `bytes` starts at the first element.
func gather(bytes: UnsafeRawBufferPointer, ne: [Int], nb: [Int], half: Bool) -> [Float] {
    var out = [Float]()
    out.reserveCapacity(ne.reduce(1, *))
    // Contiguous F32, the usual case, needs no walk.
    if !half, nb[0] == 4, nb[1] == 4 * ne[0], nb[2] == nb[1] * ne[1], nb[3] == nb[2] * ne[2] {
        return Array(UnsafeRawBufferPointer(rebasing: bytes[0..<4 * ne.reduce(1, *)]).bindMemory(to: Float.self))
    }
    for i3 in 0..<ne[3] {
        for i2 in 0..<ne[2] {
            for i1 in 0..<ne[1] {
                let row = i3 * nb[3] + i2 * nb[2] + i1 * nb[1]
                for i0 in 0..<ne[0] {
                    let offset = row + i0 * nb[0]
                    if half {
                        out.append(Float(bytes.loadUnaligned(fromByteOffset: offset, as: Float16.self)))
                    } else {
                        out.append(bytes.loadUnaligned(fromByteOffset: offset, as: Float.self))
                    }
                }
            }
        }
    }
    return out
}

/// A tensor's elements, wherever its buffer is. Views are read through their strides.
func floats(_ t: Tensor) throws -> [Float] {
    guard t.pointee.type == GGML_TYPE_F32 || t.pointee.type == GGML_TYPE_F16 else {
        throw CheckError("\(t.name): cannot read type \(String(cString: ggml_type_name(t.pointee.type)))")
    }
    var bytes = [UInt8](repeating: 0, count: ggml_nbytes(t))
    bytes.withUnsafeMutableBytes { ggml_backend_tensor_get(t, $0.baseAddress, 0, $0.count) }
    return bytes.withUnsafeBytes { gather(bytes: $0, ne: t.ne, nb: t.nb, half: t.pointee.type == GGML_TYPE_F16) }
}

func upload<T>(_ values: [T], to t: Tensor) {
    values.withUnsafeBytes { ggml_backend_tensor_set(t, $0.baseAddress, 0, $0.count) }
}

/// ‖a − b‖ / ‖b‖.
func relativeError(_ a: [Float], _ b: [Float]) -> Double {
    precondition(a.count == b.count, "\(a.count) values against \(b.count)")
    var difference = 0.0, reference = 0.0
    for (x, y) in zip(a, b) {
        difference += Double(x - y) * Double(x - y)
        reference += Double(y) * Double(y)
    }
    return reference > 0 ? (difference / reference).squareRoot() : difference.squareRoot()
}

/// The number of threads Bismuth gives llama.cpp: the performance cores.
func threadCount() -> Int32 {
    var count: Int32 = 0
    var size = MemoryLayout<Int32>.size
    if sysctlbyname("hw.perflevel0.physicalcpu", &count, &size, nil, 0) == 0, count > 0 { return count }
    return Int32(max(1, ProcessInfo.processInfo.activeProcessorCount))
}

/// ggml's Metal backend, set up as llama.cpp sets it up.
final class Metal {
    let backend: OpaquePointer

    init() throws {
        backend = try require(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nil), "no GPU backend")
        let device = try require(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU), "no GPU device")
        // llama.cpp hands its thread count to every backend that takes one; Metal sets its command buffers by it.
        if let address = ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(device), "ggml_backend_set_n_threads") {
            unsafeBitCast(address, to: ggml_backend_set_n_threads_t.self)(backend, threadCount())
        }
    }

    deinit { ggml_backend_free(backend) }
}

/// Tensors that keep their contents between graphs: weights and caches, in one buffer.
final class Store {
    let context: OpaquePointer
    private var buffer: ggml_backend_buffer_t?

    init(maxTensors: Int = 4096) throws {
        let params = ggml_init_params(mem_size: ggml_tensor_overhead() * maxTensors, mem_buffer: nil, no_alloc: true)
        context = try require(ggml_init(params), "no ggml context")
    }

    func tensor(_ type: ggml_type, _ ne: [Int]) throws -> Tensor {
        var dims = ne.map(Int64.init)
        return try require(dims.withUnsafeMutableBufferPointer { ggml_new_tensor(context, type, Int32($0.count), $0.baseAddress) }, "no tensor")
    }

    /// Gives every tensor made so far its memory, zeroed.
    func allocate(_ metal: Metal) throws {
        buffer = try require(ggml_backend_alloc_ctx_tensors(context, metal.backend), "out of GPU memory")
        ggml_backend_buffer_clear(buffer, 0)
    }

    deinit {
        if let buffer { ggml_backend_buffer_free(buffer) }
        ggml_free(context)
    }
}

/// One compute graph and its intermediate tensors. Inputs are uploaded before every run, as llama.cpp does: ggml lends an
/// input's memory to later tensors, so it no longer holds its values after a run.
final class Graph {
    let context: OpaquePointer
    let graph: OpaquePointer
    private let allocator: ggml_gallocr_t
    private var uploads: [() -> Void] = []

    init(_ metal: Metal, maxNodes: Int = 16384) throws {
        let size = ggml_tensor_overhead() * maxNodes * 2 + ggml_graph_overhead_custom(maxNodes, false)
        let params = ggml_init_params(mem_size: size, mem_buffer: nil, no_alloc: true)
        context = try require(ggml_init(params), "no ggml context")
        graph = try require(ggml_new_graph_custom(context, maxNodes, false), "no graph")
        allocator = try require(ggml_gallocr_new(ggml_backend_get_default_buffer_type(metal.backend)), "no allocator")
    }

    deinit {
        ggml_gallocr_free(allocator)
        ggml_free(context)
    }

    func input<T: Sendable>(_ type: ggml_type, _ ne: [Int], _ values: [T]) throws -> Tensor {
        var dims = ne.map(Int64.init)
        let t: Tensor = try require(dims.withUnsafeMutableBufferPointer { ggml_new_tensor(context, type, Int32($0.count), $0.baseAddress) }, "no tensor")
        ggml_set_input(t)
        precondition(values.count * MemoryLayout<T>.stride == ggml_nbytes(t), "wrong input size")
        uploads.append { upload(values, to: t) }
        return t
    }

    /// Adds a node and everything it needs to the graph.
    func run(_ t: Tensor) { ggml_build_forward_expand(graph, t) }

    func keep(_ t: Tensor) {
        ggml_set_output(t)
        run(t)
    }

    func allocate() throws {
        guard ggml_gallocr_alloc_graph(allocator, graph) else { throw CheckError("out of GPU memory for the graph") }
    }

    /// Puts the inputs' values in place; needed before every `execute`.
    func load() { for set in uploads { set() } }

    /// Loads the inputs, computes the graph and waits for the GPU.
    func compute(_ metal: Metal) throws {
        load()
        try execute(metal)
    }

    /// The computation alone, for timing: `load` first.
    func execute(_ metal: Metal) throws {
        let status = watched("a graph") { ggml_backend_graph_compute(metal.backend, graph) }
        guard status == GGML_STATUS_SUCCESS else { throw CheckError("compute failed: \(status.rawValue)") }
    }
}

/// Runs `body`, and ends the process with an error if it takes longer than `limit` seconds. A command buffer that never
/// finishes cannot be taken back, and waiting for it would keep the GPU lock from everyone else.
func watched<T>(_ what: String, limit: Double = 30, _ body: () throws -> T) rethrows -> T {
    let alarm = DispatchSource.makeTimerSource(queue: .global())
    alarm.schedule(deadline: .now() + limit)
    alarm.setEventHandler {
        fputs("\(what) took more than \(limit) s; giving up\n", stderr)
        // Not exit(): ggml's exit handlers wait for the GPU.
        _exit(70)
    }
    alarm.resume()
    defer { alarm.cancel() }
    return try body()
}
