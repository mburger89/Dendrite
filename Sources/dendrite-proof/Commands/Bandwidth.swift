import DendriteGGUF
import DendriteMetal
import Foundation
import Metal

/// How fast the GPU can read memory: the ceiling for every kernel that follows.
enum Bandwidth: ProofCommand {
    static let name = "bandwidth"
    static let usage = "bandwidth [--gb N] [--file PATH] [--no-search]   PATH (a GGUF file; default: $DENDRITE_MODEL) is mapped "
        + "and read in part; --no-search takes the best settings found before"

    static let valueOptions: Set<String> = ["--gb", "--file"]
    static let flags: Set<String> = ["--no-search"]

    static func run(_ arguments: [String]) throws {
        let asked = try option("gb", in: arguments).map { text in
            guard let number = Int(text), (1...64).contains(number) else {
                throw ProofFailure("--gb needs a whole number of GiB from 1 to 64, not '\(text)'")
            }
            return number
        }
        let gpu = try GPU()
        let probe = try Probe(gpu: gpu)
        let free = availableBytes()
        let gigabytes = asked ?? (free >= 12 << 30 ? 8 : 4)
        let bytes = gigabytes << 30
        printMachine(gpu, free: free)

        // What the search found on an M6. `--no-search` repeats the measurements around it in a few seconds.
        var best = Config(pattern: .group, width: 2, loads: 8, groupSize: 64, groups: 24)
        if !arguments.contains("--no-search") {
            best = try autoreleasepool {
                let big = try gpu.buffer(bytes: bytes)
                fillWithIndexes(big.contents(), bytes: bytes)
                try rampUp(probe, big, bytes: bytes)
                return try search(probe, big, bytes: bytes)
            }
        }
        try autoreleasepool {
            let small = try gpu.buffer(bytes: 1 << 30)
            fillWithIndexes(small.contents(), bytes: small.length)
            print("\n1 GiB buffer:")
            for _ in 0..<3 {
                let timed = try probe.measure(best, small, bytes: small.length, expected: nil)
                print("  \(rate(timed, best.bytesRead(of: small.length)))")
            }
        }
        try compareNoCopy(gpu, probe, best)
        if let path = try option("file", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] {
            try mappedFile(gpu, probe, best, path: path, bytes: bytes)
        } else {
            print("\nNo file named (--file or DENDRITE_MODEL): the mapped file was not measured.")
        }
        try hazards(gpu, probe)
        print("\nthermal state at the end: \(thermalState())")
    }

    // MARK: The parts

    private static func printMachine(_ gpu: GPU, free: Int) {
        let device = gpu.device
        print("""
        GPU: \(device.name), accelerators: \(gpu.hasAccelerators), unified memory: \(device.hasUnifiedMemory)
        memory: \(gib(Int(ProcessInfo.processInfo.physicalMemory))) GiB, available now \(gib(free)) GiB
        largest buffer: \(gib(device.maxBufferLength)) GiB, recommended working set: \
        \(gib(Int(device.recommendedMaxWorkingSetSize))) GiB
        low power mode: \(ProcessInfo.processInfo.isLowPowerModeEnabled), thermal state: \(thermalState())
        GB/s below means 1e9 bytes per second of GPU time; buffer sizes are in GiB (2^30 bytes).
        """)
    }

    /// Single passes after a pause, to show how long the GPU takes to reach its working clock.
    private static func rampUp(_ probe: Probe, _ buffer: any MTLBuffer, bytes: Int) throws {
        let config = Config(pattern: .group, width: 4, loads: 4, groupSize: 256, groups: 384)
        Thread.sleep(forTimeInterval: 5)
        let speeds = try (0..<20).map { _ in
            try Double(config.bytesRead(of: bytes)) / probe.run(config, buffer, bytes: bytes, passes: 1).gpuSeconds / 1e9
        }
        print("\n20 single passes over \(gib(bytes)) GiB after 5 s of rest, GB/s:")
        print(speeds.map { String(format: "%.0f", $0) }.joined(separator: " "))
    }

    /// Tries every mix of settings once on the first GiB, then times the best ones properly on the whole buffer.
    private static func search(_ probe: Probe, _ buffer: any MTLBuffer, bytes: Int) throws -> Config {
        let sample = 1 << 30
        var tried: [(config: Config, speed: Double)] = []
        for pattern in Pattern.allCases {
            for width in [1, 2, 4] {
                for loads in [1, 4, 8] {
                    for groupSize in [32, 64, 256, 1024] {
                        for groups in [24, 96, 384, 1536, 6144] {
                            let config = Config(pattern: pattern, width: width, loads: loads,
                                                groupSize: groupSize, groups: groups)
                            // Skip mixes that would leave much of the sample unread.
                            guard config.bytesRead(of: sample) >= sample / 100 * 99 else { continue }
                            let time = try probe.run(config, buffer, bytes: sample, passes: 2)
                            let speed = Double(config.bytesRead(of: sample)) * 2 / time.gpuSeconds / 1e9
                            tried.append((config, speed))
                        }
                    }
                }
            }
        }
        tried.sort { $0.speed > $1.speed }
        print("\nSearch: \(tried.count) settings, 2 passes over 1 GiB each. Best seen for each value:")
        summarise("pattern", tried) { $0.pattern.label }
        summarise("words per load", tried) { "\($0.width)" }
        summarise("loads per turn", tried) { "\($0.loads)" }
        summarise("threadgroup size", tried) { "\($0.groupSize)" }
        summarise("threadgroups", tried) { "\($0.groups)" }

        var finalists = tried.prefix(6).map(\.config)
        for pattern in Pattern.allCases {
            if let first = tried.first(where: { $0.config.pattern == pattern })?.config, !finalists.contains(first) {
                finalists.append(first)
            }
        }
        print("\nFinalists on the whole \(gib(bytes)) GiB, 7 runs of at least 100 ms:")
        var measured: [(config: Config, speed: Double, timed: TimedRuns)] = []
        for config in finalists {
            let timed = try probe.measure(config, buffer, bytes: bytes, expected: nil)
            let speed = Double(config.bytesRead(of: bytes)) / timed.gpu.medianMs / 1e6
            print("  \(config.label): \(rate(timed, config.bytesRead(of: bytes)))")
            measured.append((config, speed, timed))
        }
        measured.sort { $0.speed > $1.speed }
        // A noisy figure does not beat a clean one.
        let winner = measured.first { !$0.timed.noisy } ?? measured[0]
        print(String(format: "BEST on %d GiB: %.1f GB/s with %@%@", bytes >> 30, winner.speed, winner.config.label,
                     winner.timed.noisy ? "  NOISY: no setting gave a clean measurement" : ""))
        if let faster = measured.first, faster.speed > winner.speed {
            print(String(format: "  Passed over as NOISY, though faster: %.1f GB/s with %@", faster.speed,
                         faster.config.label))
        }
        print(winner.timed.jsonLine(piece: "bandwidth", rows: 1, depth: 1))
        return winner.config
    }

    private static func summarise(_ title: String, _ tried: [(config: Config, speed: Double)],
                                  _ value: (Config) -> String) {
        var seen: [String] = []
        var parts: [String] = []
        for entry in tried where !seen.contains(value(entry.config)) {
            seen.append(value(entry.config))
            parts.append(String(format: "%@ %.0f", value(entry.config), entry.speed))
        }
        print("  \(title): \(parts.joined(separator: ", ")) GB/s")
    }

    /// The same memory as a buffer Metal made and as our own page-aligned memory wrapped without a copy, turn about.
    private static func compareNoCopy(_ gpu: GPU, _ probe: Probe, _ config: Config) throws {
        // Two buffers are held at once, and 4 GiB is left for everything else.
        let gigabytes = min(4, (availableBytes() - (4 << 30)) / (2 << 30))
        guard gigabytes >= 1 else {
            print("\nToo little memory is free: the no-copy comparison was not measured.")
            return
        }
        let bytes = gigabytes << 30
        let made = try gpu.buffer(bytes: bytes)
        fillWithIndexes(made.contents(), bytes: bytes)
        guard let memory = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
              memory != MAP_FAILED else { throw ProofFailure("mmap of \(gib(bytes)) GiB failed") }
        defer { munmap(memory, bytes) }
        fillWithIndexes(memory, bytes: bytes)
        let wrapped = try gpu.buffer(noCopy: UnsafeRawBufferPointer(start: memory, count: bytes))
        print("\n\(gigabytes) GiB, buffer made by Metal against our own memory with no copy, turn about:")
        for _ in 0..<3 {
            for (label, buffer) in [("Metal's buffer", made), ("no-copy buffer", wrapped)] {
                let timed = try probe.measure(config, buffer, bytes: bytes, expected: nil)
                print("  \(label): \(rate(timed, config.bytesRead(of: bytes)))")
            }
        }
    }

    /// The front of a file, mapped read-only and given to the GPU as it is, the way the model's weights will be.
    private static func mappedFile(_ gpu: GPU, _ probe: Probe, _ config: Config, path: String, bytes: Int) throws {
        // The file is mapped the way the engine will map it, and stays mapped while `file` is alive.
        let file = try GGUFFile(url: URL(fileURLWithPath: path))
        defer { withExtendedLifetime(file) {} }
        let page = Int(getpagesize())
        let length = min(bytes, file.mappingLength / page * page)
        let memory = file.mappingBase
        var start = Date()
        let expected = sumOfWords(memory, count: config.bytesRead(of: length) / 4)
        print("\n\(gib(length)) GiB of a mapped file, no copy.")
        print(String(format: "  the CPU read it first in %.1f s", -start.timeIntervalSinceNow))
        start = Date()
        let buffer = try gpu.buffer(noCopy: UnsafeRawBufferPointer(start: memory, count: length))
        print(String(format: "  making the buffer took %.1f ms", -start.timeIntervalSinceNow * 1000))
        let first = try probe.run(config, buffer, bytes: length, passes: 1, expected: expected)
        print(String(format: "  first pass: %.0f ms of GPU time, %.0f ms in all", first.gpuSeconds * 1000,
                     first.wallSeconds * 1000))
        for _ in 0..<2 {
            let timed = try probe.measure(config, buffer, bytes: length, expected: expected)
            print("  \(rate(timed, config.bytesRead(of: length)))")
        }
    }

    /// What hazard tracking costs: many small dispatches that read one buffer and write another.
    private static func hazards(_ gpu: GPU, _ probe: Probe) throws {
        let dispatches = 4000
        let config = Config(pattern: .group, width: 4, loads: 1, groupSize: 32, groups: 1)
        let bytes = 32 * 16
        print("\n\(dispatches) small dispatches in one encoder, time per dispatch:")
        for _ in 0..<2 {
            for (label, options) in [("tracked", MTLResourceOptions.storageModeShared),
                                     ("untracked", [.storageModeShared, .hazardTrackingModeUntracked])] {
                guard let data = gpu.device.makeBuffer(length: bytes, options: options),
                      let out = gpu.device.makeBuffer(length: 4096, options: options) else {
                    throw ProofFailure("could not make the small buffers")
                }
                let timed = try TimedRuns.measure { repeats in
                    try probe.stream.run { encoder in
                        try probe.bind(encoder, config, data, out: out, bytes: bytes)
                        for _ in 0..<repeats * dispatches { probe.dispatch(encoder, config) }
                    }
                }
                print(String(format: "  %@: GPU %.2f µs, wall %.2f µs (spread %.0f %%)%@", label,
                             timed.gpu.medianMs * 1000 / Double(dispatches),
                             timed.wall.medianMs * 1000 / Double(dispatches), timed.wall.spread * 100,
                             timed.noisy ? " NOISY" : ""))
            }
        }
    }

    // MARK: Small helpers

    private static func rate(_ timed: TimedRuns, _ bytes: Int) -> String {
        func speed(_ ms: Double) -> Double { Double(bytes) / ms / 1e6 }
        return String(format: "%.1f GB/s (%.1f to %.1f, spread %.1f %%), wall %.1f GB/s (spread %.1f %%)%@",
                      speed(timed.gpu.medianMs), speed(timed.gpu.maxMs), speed(timed.gpu.minMs),
                      timed.gpu.spread * 100, speed(timed.wall.medianMs), timed.wall.spread * 100,
                      timed.noisy ? " NOISY" : "")
    }

    private static func gib(_ bytes: Int) -> String {
        String(format: "%.1f", Double(bytes) / Double(1 << 30))
    }

    private static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    /// Memory the system can give without swapping: free, inactive and purgeable pages.
    private static func availableBytes() -> Int {
        var statistics = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &statistics) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return 0 }
        let pages = Int(statistics.free_count) + Int(statistics.inactive_count) + Int(statistics.purgeable_count)
        return pages * Int(getpagesize())
    }

    /// Word i holds i, so the sum of any front part is known without reading it.
    private static func fillWithIndexes(_ memory: UnsafeMutableRawPointer, bytes: Int) {
        nonisolated(unsafe) let words = memory.assumingMemoryBound(to: UInt32.self)
        let count = bytes / 4
        let chunk = 1 << 22
        DispatchQueue.concurrentPerform(iterations: (count + chunk - 1) / chunk) { part in
            for index in part * chunk..<min(count, (part + 1) * chunk) {
                words[index] = UInt32(truncatingIfNeeded: index)
            }
        }
    }

    private static func sumOfWords(_ memory: UnsafeRawPointer, count: Int) -> UInt32 {
        let chunk = 1 << 22
        let parts = (count + chunk - 1) / chunk
        nonisolated(unsafe) let words = memory.assumingMemoryBound(to: UInt32.self)
        var sums = [UInt32](repeating: 0, count: parts)
        sums.withUnsafeMutableBufferPointer { buffer in
            nonisolated(unsafe) let sums = buffer
            DispatchQueue.concurrentPerform(iterations: parts) { part in
                var sum: UInt32 = 0
                for index in part * chunk..<min(count, (part + 1) * chunk) { sum &+= words[index] }
                sums[part] = sum
            }
        }
        return sums.reduce(0, &+)
    }
}

// MARK: - The probe kernel

private enum Pattern: UInt32, CaseIterable {
    case grid = 0, group = 1, thread = 2

    var label: String {
        switch self {
        case .grid: "interleaved over the grid"
        case .group: "a stretch per threadgroup"
        case .thread: "a stretch per thread"
        }
    }
}

private struct Config: Equatable {
    let pattern: Pattern
    let width: Int
    let loads: Int
    let groupSize: Int
    let groups: Int

    var threads: Int { groupSize * groups }

    /// Loop turns of each thread when the grid reads the front of `bytes` bytes.
    func turns(of bytes: Int) -> Int { bytes / (width * 4) / threads / loads }

    func bytesRead(of bytes: Int) -> Int { turns(of: bytes) * loads * threads * width * 4 }

    /// The distance between one thread's loads, in bytes.
    var stride: Int {
        switch pattern {
        case .grid: threads * width * 4
        case .group: groupSize * width * 4
        case .thread: width * 4
        }
    }

    var label: String {
        "\(pattern.label), uint\(width == 1 ? "" : "\(width)"), \(loads) loads per turn, "
            + "\(groups) threadgroups of \(groupSize), stride \(stride) B"
    }
}

private struct Probe {
    let gpu: GPU
    let stream: CommandStream
    private let library: KernelLibrary
    private let sums: any MTLBuffer

    init(gpu: GPU) throws {
        self.gpu = gpu
        stream = try CommandStream(gpu: gpu)
        library = try KernelLibrary(gpu: gpu, sources: ["probe.metal"], bundle: KernelLibrary.metalKernels())
        sums = try gpu.buffer(bytes: 1024 * 6144 * 4)
    }

    func bind(_ encoder: any MTLComputeCommandEncoder, _ config: Config, _ data: any MTLBuffer,
              out: any MTLBuffer, bytes: Int) throws {
        let pipeline = try library.pipeline("probe_read",
                                            constants: [0: Int32(config.width), 1: Int32(config.loads)])
        guard config.groupSize <= pipeline.maxTotalThreadsPerThreadgroup else {
            throw ProofFailure("a threadgroup of \(config.groupSize) is too large for the probe")
        }
        var shape = (UInt32(config.turns(of: bytes)), config.pattern.rawValue)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(data, offset: 0, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        encoder.setBytes(&shape, length: MemoryLayout.size(ofValue: shape), index: 2)
    }

    func dispatch(_ encoder: any MTLComputeCommandEncoder, _ config: Config) {
        encoder.dispatchThreadgroups(MTLSize(width: config.groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: config.groupSize, height: 1, depth: 1))
    }

    /// Reads the front of the buffer `passes` times and checks the sum of what was read.
    /// Without `expected`, the buffer holds indexes and the sum follows from the count.
    func run(_ config: Config, _ data: any MTLBuffer, bytes: Int, passes: Int,
             expected: UInt32? = nil) throws -> GPUTime {
        memset(sums.contents(), 0, config.threads * 4)
        let time = try stream.run { encoder in
            try bind(encoder, config, data, out: sums, bytes: bytes)
            for _ in 0..<passes { dispatch(encoder, config) }
        }
        let results = sums.contents().bindMemory(to: UInt32.self, capacity: config.threads)
        let sum = UnsafeBufferPointer(start: results, count: config.threads).reduce(0, &+)
        let words = UInt64(config.bytesRead(of: bytes) / 4)
        let wanted = expected ?? UInt32(truncatingIfNeeded: words * (words &- 1) / 2)
        guard sum == wanted else { throw ProofFailure("wrong sum \(sum), not \(wanted): \(config.label)") }
        return time
    }

    func measure(_ config: Config, _ data: any MTLBuffer, bytes: Int, expected: UInt32?) throws -> TimedRuns {
        try TimedRuns.measure { passes in
            try run(config, data, bytes: bytes, passes: passes, expected: expected)
        }
    }
}
