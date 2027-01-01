import Foundation
import os

/// Asks again and again for something to stay resident, from the end of a step until `limit` seconds have passed.
///
/// macOS takes memory off the GPU that no command has used for a second or two, though its residency set was asked to
/// keep it, and the next command buffer then waits while it is wired again: about 180 ms for the 27B model on an M6.
/// Asking again before that keeps it. It costs the rest of the Mac that memory, so it ends by itself, and at once when
/// the system reports memory pressure: then it goes as soon as no step has run for an interval.
public final class KeepAlive: Sendable {
    private struct State {
        var limit: TimeInterval
        /// When the last step ended (or the load), while there is something to renew and to give back. On the clock
        /// that goes on while the Mac sleeps, so that the limit counts sleep too.
        var idleSince: ContinuousClock.Instant?
        var running = false
        var stopped = false
        var renewals = 0
    }

    private let interval: TimeInterval
    private let underPressure: @Sendable () -> Bool
    private let renew, release: @Sendable () -> Void
    private let state: OSAllocatedUnfairLock<State>
    /// The handlers of both sources run on it.
    private let queue: DispatchQueue
    private let timer: any DispatchSourceTimer
    private let pressureSource: any DispatchSourceMemoryPressure

    /// `renew` and `release` are called under one lock, never both at once and never after `stop()` has returned, so
    /// they need no lock of their own. `release` gives the memory back; it is never called while a step runs.
    /// `underPressure` says how things are now.
    public convenience init(interval: TimeInterval = 0.5, limit: TimeInterval = 180,
                            underPressure: @escaping @Sendable () -> Bool = { KeepAlive.systemIsUnderPressure() },
                            renew: @escaping @Sendable () -> Void, release: @escaping @Sendable () -> Void) {
        self.init(interval: interval, limit: limit, underPressure: underPressure, renew: renew, release: release,
                  afterTick: {})
    }

    /// `afterTick` is for a test: it is called on the timer's queue when a tick has done its work and still holds
    /// this object.
    init(interval: TimeInterval, limit: TimeInterval, underPressure: @escaping @Sendable () -> Bool,
         renew: @escaping @Sendable () -> Void, release: @escaping @Sendable () -> Void,
         afterTick: @escaping @Sendable () -> Void) {
        self.interval = interval
        self.underPressure = underPressure
        self.renew = renew
        self.release = release
        state = OSAllocatedUnfairLock(initialState: State(limit: limit))
        queue = DispatchQueue(label: "dendrite.keep-alive", qos: .userInitiated)
        timer = DispatchSource.makeTimerSource(queue: queue)
        pressureSource = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: queue)
        // Neither handler holds on to this object, so that it goes when its owner lets go.
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            tick()
            afterTick()
        }
        // The source merges events that it could not deliver yet, so how things are now is asked, not read from them.
        pressureSource.setEventHandler { [weak self] in self?.memoryPressureChanged() }
        timer.schedule(deadline: .distantFuture)
        timer.activate()
        pressureSource.activate()
    }

    deinit {
        timer.cancel()
        pressureSource.cancel()
    }

    /// Seconds after a step's end during which it renews. 0 is off.
    public var limit: TimeInterval {
        get { state.withLock { $0.limit } }
        set {
            state.withLock { state in
                state.limit = newValue
                // While a step runs, its end gives the memory back.
                if newValue <= 0, !state.running { end(&state) }
            }
        }
    }

    /// How often `renew` has been called.
    public var renewals: Int { state.withLock { $0.renewals } }

    /// Whether it is renewing, or a step runs after which it may.
    var isRenewing: Bool { state.withLock { $0.idleSince != nil } }

    /// Asks once and renews from now on, as after a step: for what has just been loaded. Does nothing when off or under
    /// memory pressure.
    public func start() {
        state.withLock { state in
            guard !state.stopped, state.limit > 0, !underPressure() else { return }
            state.renewals += 1
            renew()
            arm(&state)
        }
    }

    /// A step's commands keep the memory themselves. Waits for a `renew` that is under way.
    public func stepBegan() {
        state.withLock { $0.running = true }
    }

    public func stepEnded() {
        state.withLock { state in
            state.running = false
            guard !state.stopped else { return }
            if state.limit <= 0 {
                end(&state)
                return
            }
            // Under memory pressure too: the next tick gives the memory back, if no step has come by then. Given back
            // at once, a model that is writing would wait hundreds of milliseconds for it at many of its steps.
            arm(&state)
        }
    }

    /// The system's memory pressure may have changed. Under it, what is idle then is given back at once.
    public func memoryPressureChanged() {
        state.withLock { state in
            if !state.running, underPressure() { end(&state) }
        }
    }

    /// The limit counts from now.
    private func arm(_ state: inout State) {
        state.idleSince = .now
        // Some leeway, so that the system may wake the CPU for other things at the same time.
        timer.schedule(deadline: .now() + interval, repeating: interval, leeway: .nanoseconds(Int(interval * 1e8)))
    }

    /// No call of `renew` or `release` runs after this has returned, and no tick holds this object any more, so that
    /// what `renew` and `release` hold goes with it.
    ///
    /// Not to be called from `renew`, `release` or `underPressure`: it would wait for itself. An owner whose `deinit`
    /// calls this therefore must not be held by those closures, or its last reference could go on the timer's queue.
    /// `Residency` hands them its set only.
    public func stop() {
        dispatchPrecondition(condition: .notOnQueue(queue))
        state.withLock { state in
            state.stopped = true
            state.idleSince = nil
        }
        timer.cancel()
        pressureSource.cancel()
        // A handler that was running when its source was cancelled runs on to its end. No lock is held while waiting
        // for it, as it may take the lock.
        queue.sync {}
    }

    /// Stops renewing and gives the memory back, if there is something to give back.
    private func end(_ state: inout State) {
        guard state.idleSince != nil, !state.stopped else { return }
        state.idleSince = nil
        timer.schedule(deadline: .distantFuture)
        release()
    }

    private func tick() {
        state.withLock { state in
            guard !state.stopped, !state.running, let since = state.idleSince else { return }
            let (seconds, attoseconds) = since.duration(to: .now).components
            if Double(seconds) + Double(attoseconds) * 1e-18 >= state.limit || underPressure() {
                end(&state)
            } else {
                state.renewals += 1
                renew()
            }
        }
    }

    /// The kernel's own level: 1 is normal, 2 a warning, 4 critical.
    public static func systemIsUnderPressure() -> Bool {
        var level: Int32 = 1
        var size = MemoryLayout<Int32>.size
        let status = sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0)
        return status == 0 && level > 1
    }
}
