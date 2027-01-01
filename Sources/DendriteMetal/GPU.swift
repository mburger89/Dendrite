import Darwin
import Metal

public enum GPUError: Error, CustomStringConvertible {
    case noDevice
    case noCommandQueue
    case allocationFailed(bytes: Int)
    /// A no-copy buffer needs a start and a length that are whole pages.
    case notPageAligned(bytes: Int)
    case missingSource(String)
    case compilation(String)
    case missingKernel(String)
    case pipeline(String)
    case execution(String)

    public var description: String {
        switch self {
        case .noDevice: "this Mac has no Metal device"
        case .noCommandQueue: "Metal gave no command queue or buffer"
        case .allocationFailed(let bytes): "could not make a buffer of \(bytes) bytes"
        case .notPageAligned(let bytes): "a no-copy buffer of \(bytes) bytes must start and end on a page"
        case .missingSource(let name): "no kernel file named \(name)"
        case .compilation(let message): "the kernels do not compile: \(message)"
        case .missingKernel(let name): "no kernel named \(name)"
        case .pipeline(let message): "could not build the pipeline: \(message)"
        case .execution(let message): "the GPU reported an error: \(message)"
        }
    }
}

/// The machine's GPU and the buffers on it. All buffers are in shared memory, so the CPU sees what the GPU wrote.
public final class GPU {
    public let device: any MTLDevice

    /// Whether the GPU cores have neural accelerators for the tensor operations to run on.
    ///
    /// Metal has no property that says so. This rests on Apple's sample "Running inline ML operations in a shader
    /// with Metal 4": GPUs of family `apple10` (A19, M5) and later have a neural accelerator in each core. The tensor
    /// types also need Metal 4, which the system gives from macOS 26. Older GPUs run the same operations on their
    /// ordinary cores, so compiling a tensor kernel proves nothing about the hardware.
    public let hasAccelerators: Bool

    /// Every kernel file compiled with this object, by name. The self-test is held to all of them.
    package private(set) var kernelFiles: Set<String> = []

    func noteCompiled(_ files: [String]) {
        kernelFiles.formUnion(files)
    }

    /// Nil unless a test asks: weak references to the residency sets made for this GPU and to all that was put on them.
    package var residents: [Resident]?

    /// Nil unless a test asks: told of each buffer that can be noted for a residency set. What it throws is thrown in
    /// place of the buffer, so that a model can be made to fail half way.
    package var onBuffer: ((any MTLBuffer) throws(GPUError) -> Void)?

    /// The buffers made since `startCollecting`.
    private var collected: [any MTLBuffer]?

    public init() throws(GPUError) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw .noDevice }
        self.device = device
        if #available(macOS 26, *) {
            hasAccelerators = device.supportsFamily(.metal4) && device.supportsFamily(.apple10)
        } else {
            hasAccelerators = false
        }
    }

    /// From here on, every buffer made through this object is noted, for a residency set of all that something works
    /// with. `stopCollecting` gives them and forgets them.
    public func startCollecting() {
        collected = []
    }

    public func stopCollecting() -> [any MTLBuffer] {
        defer { collected = nil }
        return collected ?? []
    }

    /// Buffers keep Metal's hazard tracking. `dendrite-proof bandwidth` found no difference within one encoder;
    /// between encoders and command buffers it was not measured (see docs/proof-results.md).
    public func buffer(bytes: Int) throws(GPUError) -> any MTLBuffer {
        guard bytes > 0, let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw .allocationFailed(bytes: bytes)
        }
        try note(buffer)
        return buffer
    }

    /// How many `scratchBuffer` has made, which no collecting sees.
    public private(set) var scratchBuffersMade = 0

    /// A buffer for a moment's work, such as building a table: never noted for a residency set, which would keep it for
    /// as long as the set lives.
    public func scratchBuffer(bytes: Int) throws(GPUError) -> any MTLBuffer {
        guard bytes > 0, let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw .allocationFailed(bytes: bytes)
        }
        scratchBuffersMade += 1
        return buffer
    }

    public func buffer(copying bytes: UnsafeRawBufferPointer) throws(GPUError) -> any MTLBuffer {
        guard let start = bytes.baseAddress, !bytes.isEmpty,
              let buffer = device.makeBuffer(bytes: start, length: bytes.count, options: .storageModeShared) else {
            throw .allocationFailed(bytes: bytes.count)
        }
        try note(buffer)
        return buffer
    }

    /// A buffer that is the given memory itself, such as a mapped model file. Start and length must be whole pages
    /// (a file mapping can be rounded up: the rest of its last page reads as zero). The caller keeps the memory
    /// mapped for as long as the buffer is in use, and kernels must not write to memory that was mapped read-only.
    /// A command that binds the buffer makes all of it resident, so wrap only what will be read.
    public func buffer(noCopy memory: UnsafeRawBufferPointer) throws(GPUError) -> any MTLBuffer {
        let page = Int(getpagesize())
        guard let start = memory.baseAddress, !memory.isEmpty,
              Int(bitPattern: start) % page == 0, memory.count % page == 0 else {
            throw .notPageAligned(bytes: memory.count)
        }
        guard let buffer = device.makeBuffer(bytesNoCopy: UnsafeMutableRawPointer(mutating: start), length: memory.count,
                                             options: .storageModeShared, deallocator: nil) else {
            throw .allocationFailed(bytes: memory.count)
        }
        try note(buffer)
        return buffer
    }

    private func note(_ buffer: any MTLBuffer) throws(GPUError) {
        try onBuffer?(buffer)
        collected?.append(buffer)
    }
}
