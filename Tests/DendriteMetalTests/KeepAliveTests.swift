import Foundation
import os
import Testing
@testable import DendriteMetal

/// What a `KeepAlive` did, told from its own queue.
private final class Calls: Sendable {
    private struct State {
        var renewals = 0, releases = 0, pressed = false
    }
    private let state = OSAllocatedUnfairLock(initialState: State())
    var renewals: Int { state.withLock { $0.renewals } }
    var releases: Int { state.withLock { $0.releases } }
    var pressed: Bool {
        get { state.withLock { $0.pressed } }
        set { state.withLock { $0.pressed = newValue } }
    }
    func renew() { state.withLock { $0.renewals += 1 } }
    func release() { state.withLock { $0.releases += 1 } }

    func keepAlive(limit: TimeInterval, interval: TimeInterval = 0.01) -> KeepAlive {
        KeepAlive(interval: interval, limit: limit, underPressure: { [self] in pressed }, renew: { [self] in renew() },
                  release: { [self] in release() })
    }
}

private func wait(_ seconds: TimeInterval) { Thread.sleep(forTimeInterval: seconds) }

/// Waits until it is so, for at most 5 s: a busy machine fires timers late.
private func eventually(_ condition: () -> Bool) -> Bool {
    for _ in 0..<500 where !condition() { wait(0.01) }
    return condition()
}

@Suite(.serialized) struct KeepAliveTests {
    @Test func renewsFromTheEndOfAStepAndNotBefore() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 60)
        wait(0.05)
        #expect(calls.renewals == 0, "nothing has run yet")
        keepAlive.stepBegan()
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals >= 3 })
        #expect(keepAlive.renewals >= 3)
    }

    @Test func doesNotRenewWhileAStepRuns() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 60)
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > 0 })
        keepAlive.stepBegan()
        let before = calls.renewals
        wait(0.1)
        #expect(calls.renewals == before)
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > before })
    }

    @Test func endsAfterTheLimitAndGivesTheMemoryBack() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 0.1)
        keepAlive.stepEnded()
        #expect(eventually { calls.releases == 1 })
        let renewals = calls.renewals
        #expect(renewals > 0)
        wait(0.1)
        #expect(calls.renewals == renewals && calls.releases == 1)
        // The next step starts it again.
        keepAlive.stepBegan()
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > renewals })
    }

    @Test func aLimitOfZeroIsOff() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 0)
        keepAlive.stepEnded()
        wait(0.1)
        #expect(calls.renewals == 0 && calls.releases == 0)
        keepAlive.limit = 60
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > 0 })
        keepAlive.limit = 0
        let renewals = calls.renewals
        wait(0.1)
        #expect(calls.renewals == renewals && calls.releases == 1)
    }

    /// The system's memory is short: what is wired for an idle model is memory someone else is waiting for.
    @Test func stopsAtOnceUnderMemoryPressure() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 60)
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > 0 })
        calls.pressed = true
        keepAlive.memoryPressureChanged()
        #expect(calls.releases == 1, "at once, not at the next tick")
        let renewals = calls.renewals
        wait(0.1)
        #expect(calls.renewals == renewals)
        // Once it is over, the next step starts it again, and not before.
        calls.pressed = false
        keepAlive.memoryPressureChanged()
        wait(0.05)
        #expect(calls.renewals == renewals)
        keepAlive.stepBegan()
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > renewals })
    }

    /// Pressure that arrives during a step releases after it, not under the running commands.
    @Test func pressureDuringAStepReleasesAfterIt() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 60)
        keepAlive.stepBegan()
        calls.pressed = true
        keepAlive.memoryPressureChanged()
        #expect(calls.releases == 0)
        keepAlive.stepEnded()
        #expect(eventually { calls.releases == 1 })
        wait(0.1)
        #expect(calls.renewals == 0)
    }

    /// Giving the memory back costs the next step hundreds of milliseconds, so a model that is writing keeps it: under
    /// pressure a step's end gives it back only after an interval without another step.
    @Test func underPressureStepsThatFollowEachOtherKeepTheMemory() {
        let calls = Calls()
        calls.pressed = true
        let keepAlive = calls.keepAlive(limit: 60, interval: 1)
        for _ in 0..<5 {
            keepAlive.stepBegan()
            keepAlive.stepEnded()
            wait(0.02)
        }
        #expect(calls.releases == 0)
        #expect(eventually { calls.releases == 1 })
        #expect(calls.renewals == 0)
    }

    /// The source only tells of changes, so pressure that was there before is asked for.
    @Test func doesNotStartUnderPressure() {
        let calls = Calls()
        calls.pressed = true
        let keepAlive = calls.keepAlive(limit: 60)
        keepAlive.stepEnded()
        #expect(eventually { calls.releases == 1 })
        wait(0.1)
        #expect(calls.renewals == 0 && calls.releases == 1)
    }

    /// An event can be lost or merged, so every renewal looks for itself.
    @Test func aTickAloneSeesPressure() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 60)
        keepAlive.stepEnded()
        #expect(eventually { calls.renewals > 0 })
        calls.pressed = true
        #expect(eventually { calls.releases == 1 })
        let renewals = calls.renewals
        wait(0.1)
        #expect(calls.renewals == renewals && calls.releases == 1)
    }

    @Test func startAsksAtOnceAndRenews() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 0.1)
        keepAlive.start()
        #expect(calls.renewals >= 1, "at once")
        #expect(eventually { calls.releases == 1 })
    }

    @Test func startDoesNothingWhenOffOrUnderPressure() {
        let off = Calls(), pressed = Calls()
        pressed.pressed = true
        let first = off.keepAlive(limit: 0), second = pressed.keepAlive(limit: 60)
        first.start()
        second.start()
        wait(0.1)
        #expect(off.renewals == 0 && off.releases == 0 && pressed.renewals == 0 && pressed.releases == 0)
    }

    @Test func aLimitOfZeroDuringAStepReleasesAfterIt() {
        let calls = Calls()
        let keepAlive = calls.keepAlive(limit: 60)
        keepAlive.stepEnded()
        keepAlive.stepBegan()
        keepAlive.limit = 0
        #expect(calls.releases == 0)
        keepAlive.stepEnded()
        #expect(calls.releases == 1)
    }

    @Test func nothingIsCalledAfterStopOrAfterItIsGone() {
        let calls = Calls()
        let stoppedOne = calls.keepAlive(limit: 60)
        stoppedOne.stepEnded()
        #expect(eventually { calls.renewals > 0 })
        stoppedOne.stop()
        let stopped = calls.renewals
        stoppedOne.stepEnded()
        wait(0.1)
        #expect(calls.renewals == stopped && calls.releases == 0)

        var other: KeepAlive? = calls.keepAlive(limit: 60)
        weak let gone = other
        other?.stepEnded()
        #expect(eventually { calls.renewals > stopped })
        other = nil
        #expect(eventually { gone == nil })
        let renewals = calls.renewals
        wait(0.1)
        #expect(calls.renewals == renewals)
    }

    /// What `renew` and `release` hold can be let go of as soon as `stop` has returned: a tick that was running then
    /// has returned too, and no longer holds the object.
    @Test func stopWaitsUntilARunningTickHasReturned() {
        final class Held: Sendable {}
        let running = DispatchSemaphore(value: 0)
        var held: Held? = Held()
        weak let gone = held
        var keepAlive: KeepAlive? = KeepAlive(
            interval: 0.01, limit: 60, underPressure: { false },
            renew: { [held] in
                _ = held
                running.signal()
                wait(0.2)
            },
            release: {},
            afterTick: { wait(0.2) })
        held = nil
        keepAlive?.stepEnded()
        running.wait()
        keepAlive?.stop()
        keepAlive = nil
        #expect(gone == nil)
    }
}
