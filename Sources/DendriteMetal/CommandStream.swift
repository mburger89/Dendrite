import Foundation
import Metal

public struct GPUTime: Sendable {
    /// From the GPU's own timestamps: the time the command buffer ran.
    public let gpuSeconds: Double
    /// Encoding, handing over, running and waiting, as the CPU saw it.
    public let wallSeconds: Double

    public init(gpuSeconds: Double, wallSeconds: Double) {
        self.gpuSeconds = gpuSeconds
        self.wallSeconds = wallSeconds
    }
}

/// One queue to the GPU. Each `run` is one command buffer that is finished when it returns.
public final class CommandStream {
    private let queue: any MTLCommandQueue

    /// What `run` asks about each finished command buffer. Tests put their own in.
    private let check: (MTLCommandBufferStatus, (any Error)?) throws -> Void

    public convenience init(gpu: GPU) throws(GPUError) {
        try self.init(gpu: gpu) { status, error in try CommandStream.check(status, error: error) }
    }

    package init(gpu: GPU, check: @escaping (MTLCommandBufferStatus, (any Error)?) throws -> Void) throws(GPUError) {
        self.check = check
        guard let queue = gpu.device.makeCommandQueue() else { throw .noCommandQueue }
        self.queue = queue
    }

    /// A command buffer that did not complete has wrong or half-written results.
    static func check(_ status: MTLCommandBufferStatus, error: (any Error)?) throws(GPUError) {
        guard status == .completed else {
            throw .execution(error?.localizedDescription ?? "status \(status.rawValue)")
        }
    }

    /// How many residency sets the queue holds for us.
    private(set) var residencySets = 0

    /// For tests: called before a set is taken off the queue.
    var willStopKeepingResident: (() -> Void)?

    /// Keeps what is in `set` resident for this queue's command buffers.
    @available(macOS 15, *)
    public func keepResident(_ set: any MTLResidencySet) {
        queue.addResidencySet(set)
        residencySets += 1
    }

    /// Takes a set off the queue again, which otherwise holds it, and what is in it, for as long as the queue lives.
    @available(macOS 15, *)
    public func stopKeepingResident(_ set: any MTLResidencySet) {
        willStopKeepingResident?()
        queue.removeResidencySet(set)
        residencySets -= 1
    }

    /// The encoder runs its dispatches one after another, so each may read what the one before wrote. With
    /// `.concurrent` they run side by side unless `orderAfterEarlierDispatches` stands between them.
    public func run(dispatchType: MTLDispatchType = .serial,
                    _ body: (any MTLComputeCommandEncoder) throws -> Void) throws -> GPUTime {
        // Without a pool of its own, a command line tool keeps every command buffer, and the buffers it used, to the end.
        try autoreleasepool {
            let start = DispatchTime.now().uptimeNanoseconds
            guard let commands = queue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder(dispatchType: dispatchType) else {
                throw GPUError.noCommandQueue
            }
            do {
                try body(encoder)
            } catch {
                encoder.endEncoding()  // Metal stops the program if an encoder is dropped while open.
                throw error
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            let end = DispatchTime.now().uptimeNanoseconds
            try check(commands.status, commands.error)
            return GPUTime(gpuSeconds: commands.gpuEndTime - commands.gpuStartTime, wallSeconds: Double(end - start) * 1e-9)
        }
    }
}
