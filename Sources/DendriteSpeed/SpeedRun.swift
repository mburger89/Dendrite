import Darwin
import DendriteMetal
import Foundation
import Metal

/// What one step of an engine took and picked. The engine times its own work.
public struct SpeedStep: Sendable {
    /// From handing the tokens over until the scores are there.
    public var wallMs: Double
    public var gpuMs: Double?
    /// See `SpeedRecord.extraMs`.
    public var extraMs: Double
    /// The best token of each scored row.
    public var picks: [Int32]

    public init(wallMs: Double, gpuMs: Double?, extraMs: Double, picks: [Int32]) {
        (self.wallMs, self.gpuMs, self.extraMs, self.picks) = (wallMs, gpuMs, extraMs, picks)
    }
}

public protocol SpeedEngine {
    /// Reads `tokens` and scores the last row, or every row.
    func step(_ tokens: [Int32], allScored: Bool) throws -> SpeedStep
    /// Keeps the first `kept` of the last step's `rows` tokens.
    func keep(_ kept: Int, of rows: Int) throws
    /// Back to an empty sequence.
    func reset() throws
}

public func milliseconds(_ body: () throws -> Void) rethrows -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    try body()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
}

/// What Metal holds for this process, and the memory the system counts to it.
public func memoryHeld() -> (allocated: Int, footprint: Int) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return (MTLCreateSystemDefaultDevice()?.currentAllocatedSize ?? 0,
            result == KERN_SUCCESS ? Int(info.phys_footprint) : 0)
}

/// The measurement itself: the same calls in the same order whichever engine answers them.
public struct SpeedRun {
    let engine: any SpeedEngine
    let name: String
    let turn: Int
    let plan: SpeedPlan
    /// Seconds of rest before every timed reading, so that each starts from a GPU as cool as the others'.
    let rest: Double
    let pause: (Double) -> Void
    let emit: (SpeedRecord) -> Void

    public init(engine: any SpeedEngine, name: String, turn: Int, plan: SpeedPlan, rest: Double = 15,
                pause: @escaping (Double) -> Void = { Thread.sleep(forTimeInterval: $0) },
                emit: @escaping (SpeedRecord) -> Void) {
        (self.engine, self.name, self.turn, self.plan, self.emit) = (engine, name, turn, plan, emit)
        (self.rest, self.pause) = (rest, pause)
    }

    private func record(_ part: SpeedPart, _ kind: SpeedRecord.Kind, _ label: String) -> SpeedRecord {
        var record = SpeedRecord(engine: name, part: part, turn: turn, kind: kind, label: label)
        record.quick = plan.quick
        record.thermal = ProcessInfo.processInfo.thermalState.rawValue
        return record
    }

    /// The cases of one part. The load is recorded by whoever loaded, with `memory`.
    public func run(_ part: SpeedPart) throws {
        switch part {
        case .write: try write()
        case .check: try check()
        case .read512, .read2000, .read8000: try read(part)
        case .pause: try pauseCost()
        case .steady: try diagnose()
        }
    }

    public func memory(_ part: SpeedPart, kind: SpeedRecord.Kind, seconds: Double? = nil) {
        var record = record(part, kind, kind == .load ? "load" : "memory")
        record.seconds = seconds
        (record.allocatedBytes, record.footprintBytes) = memoryHeld()
        emit(record)
    }

    /// One step and then the keep, with the keep's time beside the step's.
    private func sample(_ tokens: [Int32], allScored: Bool, kept: Int) throws -> (step: SpeedStep, keepMs: Double) {
        let step = try engine.step(tokens, allScored: allScored)
        let keepMs = try milliseconds { try engine.keep(kept, of: tokens.count) }
        return (step, keepMs)
    }

    /// (max − min) / median, the worse of wall and GPU time, as `TimedRuns` judges its runs.
    private func spread(_ record: SpeedRecord, block: Int = 1) -> Double {
        func of(_ values: [Double]) -> Double {
            let means = stride(from: 0, to: values.count, by: block).map { start in
                let part = values[start..<min(start + block, values.count)]
                return part.reduce(0, +) / Double(part.count)
            }
            return TimedRuns.Summary(milliseconds: means).spread
        }
        let wall = record.keepMs.isEmpty ? record.wallMs : zip(record.wallMs, record.keepMs).map(+)
        return max(of(wall), of(record.gpuMs))
    }

    /// Times the sets of `measure` once more when one is spread over 5 %, and keeps the quietest of each. The other
    /// timing commands go on to a third time; here the holds are long enough as they are.
    private func steady(block: Int = 1, _ measure: () throws -> [SpeedRecord]) rethrows {
        var best: [SpeedRecord] = []
        var attempts = 0
        repeat {
            attempts += 1
            var sets = try measure()
            for i in sets.indices { sets[i].spread = spread(sets[i], block: block) }
            if best.isEmpty { best = sets }
            for i in sets.indices where (sets[i].spread ?? 0) < (best[i].spread ?? 0) { best[i] = sets[i] }
        } while best.contains { ($0.spread ?? 0) > TimedRuns.largestCleanSpread } && attempts < plan.maxAttempts
        for var record in best {
            record.attempts = attempts
            record.noisy = (record.spread ?? 0) > TimedRuns.largestCleanSpread
            emit(record)
        }
    }

    /// An empty sequence with the prompt read in one step. Returns the model's pick after it.
    private func prompt(_ tokens: [Int32]) throws -> Int32 {
        try engine.reset()
        let step = try engine.step(Array(tokens[0..<plan.promptTokens]), allScored: false)
        guard let pick = step.picks.last else { throw SpeedError.noPick }
        return pick
    }

    /// Greedy writing: each step reads the token the one before picked.
    private func write() throws {
        let tokens = plan.tokens()
        try steady(block: plan.writeBlock) {
            var record = record(.write, .write, "write")
            var next = try prompt(tokens)
            for i in 0..<plan.writeWarmUps + plan.writeTokens {
                let step = try engine.step([next], allScored: false)
                if i >= plan.writeWarmUps {
                    record.written.append(next)
                    add(step, to: &record)
                }
                guard let pick = step.picks.last else { throw SpeedError.noPick }
                next = pick
            }
            return [record]
        }
    }

    private func add(_ step: SpeedStep, to record: inout SpeedRecord) {
        record.wallMs.append(step.wallMs)
        if let gpu = step.gpuMs { record.gpuMs.append(gpu) }
        record.extraMs.append(step.extraMs)
    }

    /// The cases take turns sample by sample, so that a drift of the machine meets all of them. Each sample is an
    /// untimed step and then the timed one, which so meets the state a step of its own kind leaves.
    private func check() throws {
        let tokens = plan.tokens()
        try steady {
            var records = plan.checks.map { check in
                var record = record(.check, .check, check.label)
                (record.rows, record.kept) = (check.rows, check.kept)
                return record
            }
            _ = try prompt(tokens)
            var position = plan.promptTokens
            for turn in 0..<plan.checkWarmUps + plan.checkRuns {
                for (i, check) in plan.checks.enumerated() {
                    for timed in [false, true] {
                        let batch = (0..<check.rows).map { tokens[(position + $0) % tokens.count] }
                        let (step, keepMs) = try sample(batch, allScored: true, kept: check.kept)
                        position += check.kept
                        if timed, turn >= plan.checkWarmUps {
                            add(step, to: &records[i])
                            records[i].keepMs.append(keepMs)
                        }
                    }
                }
            }
            return records
        }
    }

    /// Reads `total` tokens from an empty sequence in steps of 512, resting first if asked. After a rest a token is
    /// read and thrown away: a GPU that has been idle may first have to take the weights in again, which is not reading
    /// (the pause part measures it). Neither is in any step's time.
    private func reading(_ total: Int, _ tokens: [Int32], rest: Double) throws -> [SpeedStep] {
        try engine.reset()
        if rest > 0 {
            pause(rest)
            _ = try engine.step([tokens[0]], allScored: false)
            try engine.reset()
        }
        var start = 0
        return try plan.readSteps(total).map { count in
            defer { start += count }
            return try engine.step(Array(tokens[start..<start + count]), allScored: false)
        }
    }

    /// One reading as one sample of `record`: the sums over its steps, and the steps.
    private func add(_ steps: [SpeedStep], to record: inout SpeedRecord) {
        let gpu = steps.compactMap(\.gpuMs)
        record.wallMs.append(steps.reduce(0) { $0 + $1.wallMs })
        if !gpu.isEmpty { record.gpuMs.append(gpu.reduce(0, +)) }
        record.extraMs.append(steps.reduce(0) { $0 + $1.extraMs })
        record.stepWallMs += steps.map(\.wallMs)
        record.stepGpuMs += gpu
        record.thermals.append(ProcessInfo.processInfo.thermalState.rawValue)
    }

    /// The last row of each step scored. A set of runs spread over 5 % is run again, but every run stays in the
    /// figure: keeping the quietest set would keep the coolest.
    private func read(_ part: SpeedPart) throws {
        let tokens = plan.tokens()
        _ = try reading(plan.stepTokens, tokens, rest: 0)  // The warm-up.
        for read in plan.reads(part) {
            var record = record(part, .read, "read \(read.tokens)")
            (record.tokens, record.rest) = (read.tokens, rest)
            var attempts = 0, latest = 0.0
            repeat {
                attempts += 1
                let before = record.wallMs.count
                for _ in 0..<read.runs { add(try reading(read.tokens, tokens, rest: rest), to: &record) }
                var set = record
                set.wallMs = Array(record.wallMs.dropFirst(before))
                set.gpuMs = Array(record.gpuMs.dropFirst(before))
                latest = spread(set)
            } while latest > TimedRuns.largestCleanSpread && attempts < read.attempts
            record.attempts = attempts
            record.spread = spread(record)
            record.noisy = (record.spread ?? 0) > TimedRuns.largestCleanSpread
            emit(record)
        }
    }

    /// One token at position 512, straight after the prompt's step and after the GPU has been idle: what a user waits
    /// for at the start of a reply.
    private func pauseCost() throws {
        let tokens = plan.tokens()
        func oneToken(idle: Double) throws -> SpeedStep {
            _ = try prompt(tokens)
            if idle > 0 { pause(idle) }
            return try engine.step([tokens[plan.promptTokens]], allScored: false)
        }
        _ = try oneToken(idle: 0)  // The warm-up.
        var sets = [("straight", 0.0), ("after idle", plan.pauseSeconds)].map { label, idle in
            var record = record(.pause, .pause, label)
            record.rest = idle
            return record
        }
        for _ in 0..<plan.pauseSamples {
            for i in sets.indices { add(try oneToken(idle: sets[i].rest ?? 0), to: &sets[i]) }
        }
        sets.forEach(emit)
    }

    /// The same 512 tokens read at once and then with rests, every run's steps in the order they ran.
    private func diagnose() throws {
        let tokens = plan.tokens()
        for i in 0..<plan.steadyRuns + plan.restedRuns {
            let rested = i >= plan.steadyRuns
            var record = record(.steady, .steady, rested ? "rested" : "back to back")
            (record.tokens, record.rest) = (plan.stepTokens, rested ? rest : 0)
            add(try reading(plan.stepTokens, tokens, rest: rested ? rest : 0), to: &record)
            emit(record)
        }
    }
}

/// The same refusal as our other timing commands', for `dendrite-check`, which knows only this module.
public func requireGPULock() throws {
    try TimedRuns.requireGPULock()
}

public enum SpeedError: Error, CustomStringConvertible {
    case noPick
    public var description: String { "a step gave no pick" }
}
