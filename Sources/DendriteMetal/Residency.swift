import Foundation
import Metal

/// What a `Residency` asks of its set. Tests put themselves between.
package protocol ResidencyRequests: Sendable {
    func request()
    func end()
}

/// A residency set on a stream's queue with all that a model works with, kept there for a while after the load and after
/// each step (see `KeepAlive`). The commands of a step keep it themselves.
@available(macOS 15, *)
public final class Residency {
    /// A set's methods are not thread-safe, and the protocol is not `Sendable`. After `init` it is called only by
    /// `KeepAlive`, under its lock, and by `deinit` once `KeepAlive` has stopped.
    private struct SetBox: ResidencyRequests, @unchecked Sendable {
        let set: any MTLResidencySet
        func request() { set.requestResidency() }
        func end() { set.endResidency() }
    }

    private let box: SetBox
    private let stream: CommandStream
    public let keepAlive: KeepAlive

    public convenience init(gpu: GPU, stream: CommandStream, allocations: [any MTLBuffer],
                            keepResidentSeconds: TimeInterval = 180) throws {
        try self.init(gpu: gpu, stream: stream, allocations: allocations, keepResidentSeconds: keepResidentSeconds,
                      underPressure: { KeepAlive.systemIsUnderPressure() }, requests: nil)
    }

    /// `requests`, where given, is handed the set (an `MTLResidencySet`, typed loosely for callers that build for older
    /// systems) and takes what is asked in its place.
    package init(gpu: GPU, stream: CommandStream, allocations: [any MTLBuffer], keepResidentSeconds: TimeInterval,
                 underPressure: @escaping @Sendable () -> Bool,
                 requests: ((AnyObject) -> any ResidencyRequests)?) throws {
        let made = try gpu.device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
        for buffer in allocations { made.addAllocation(buffer) }
        made.commit()
        let box = SetBox(set: made)
        self.box = box
        self.stream = stream
        let asked: any ResidencyRequests = requests?(made) ?? box
        keepAlive = KeepAlive(limit: keepResidentSeconds, underPressure: underPressure, renew: { asked.request() },
                              release: { asked.end() })
        stream.keepResident(made)
        keepAlive.start()
    }

    deinit {
        keepAlive.stop()
        // The queue would keep the set, and with it a buffer over a file that is about to be unmapped.
        stream.stopKeepingResident(box.set)
        box.end()
    }
}
