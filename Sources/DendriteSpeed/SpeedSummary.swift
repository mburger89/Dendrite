import DendriteMetal
import Foundation

/// The raw file of `scripts/speed-compare.sh`, turned into ratios. "ratio" is our tokens per second over llama.cpp's:
/// above 1 we are faster. No ratio is given unless both engines have every one of their turns.
public enum SpeedSummary {
    /// What a figure includes. llama.cpp copies the scores out to the CPU and leaves the pick to the caller; ours picks
    /// on the GPU and leaves the scores in shared memory. Each way of making the two equal is given.
    private enum Definition: CaseIterable {
        case host, pick
        var title: String {
            switch self {
            case .host: "scores on the host"
            case .pick: "to the picked token"
            }
        }
        func values(_ record: SpeedRecord) -> [Double] {
            // Ours has to add the copy for the first, llama.cpp the pick for the second.
            let extra = (record.engine == "ours") == (self == .host)
            return record.wallMs.indices.map { i in
                record.wallMs[i] + (extra && i < record.extraMs.count ? record.extraMs[i] : 0)
                    + (i < record.keepMs.count ? record.keepMs[i] : 0)
            }
        }
    }

    private static let engines = ["ours", "llama"]

    public static func lines(_ raw: String) -> [String] {
        // The latest run of each hold, in the order the holds were first run.
        var order: [String] = [], holds: [String: [Substring]] = [:], key = ""
        for line in raw.split(separator: "\n") {
            // The scripts' note of which model the file is of. It belongs to no part.
            if line.hasPrefix("## model ") { continue }
            if line.hasPrefix("## part ") {
                // "## part NAME [hold X] TIME"
                let words = line.dropFirst(8).split(separator: " ")
                key = words.count > 2 && words[1] == "hold" ? "\(words[0]) \(words[2])" : String(words.first ?? "")
                if !order.contains(key) { order.append(key) }
                holds[key] = []
            } else {
                if !order.contains(key) { order.append(key) }
                holds[key, default: []].append(line)
            }
        }
        var parts: [String] = [], blocks: [String: [Substring]] = [:]
        for key in order {
            let part = String(key.prefix { $0 != " " })
            if !parts.contains(part) { parts.append(part) }
            blocks[part, default: []] += holds[key] ?? []
        }
        var out = [
            "ratio = our tokens per second / llama.cpp's; above 1 we are faster. Writing and checking: the mean of the",
            "turns' medians (or means). Reading: the median of every run of every turn and attempt. \"turns\" is how far",
            "apart the turns' medians were, ours / llama.cpp's.",
            "Our last step leaves up to 8 rows of delta-net state to the next step, so a reading's clock lacks that for its",
            "last step: about 2 ms at most (the first proof timed 5 rows pending in 48 layers at 1.4 ms): about 0.1 % of 512.",
            "A noisy set of writing, checking or reading up to 2,000 is run once more at most; of 8,000 never. Each timed",
            "reading comes after a rest and then a one-token step that is thrown away.",
        ]
        for part in parts { out += section(part, blocks[part] ?? []) }
        return out
    }

    private static func section(_ part: String, _ lines: [Substring]) -> [String] {
        var records: [SpeedRecord] = [], notes: [String] = []
        for line in lines {
            if line.hasPrefix("{") {
                if let record = try? JSONDecoder().decode(SpeedRecord.self, from: Data(line.utf8)) {
                    records.append(record)
                } else {
                    notes.append("UNREADABLE line: \(line.prefix(60))")
                }
            } else if line.contains("NOISY") || line.contains("STOPPED") {
                notes.append(String(line))
            }
        }
        var out = ["", "== \(part.isEmpty ? "(no part)" : part)"] + notes
        guard !records.isEmpty else { return out + ["NO RECORDS"] }
        if records.contains(where: \.quick) { out.append("QUICK RUN: to see that it works, not to be quoted") }
        // A build beside a timing spoils whatever was timed then, and which case that was is not known.
        let building = notes.contains { $0.contains("gpu.sh: NOISY") }
        return out + cases(records, building: building) + pauses(records, building: building) + written(records)
            + loads(records) + memory(records) + diagnosis(records)
    }

    private static func cases(_ records: [SpeedRecord], building: Bool) -> [String] {
        let sets = records.filter { $0.kind == .write || $0.kind == .check || $0.kind == .read }
        var labels: [String] = []
        for set in sets where !labels.contains(set.label) { labels.append(set.label) }
        return labels.flatMap { label in
            let ofCase = sets.filter { $0.label == label }
            var out: [String] = []
            let statistics = ofCase[0].kind == .write ? ["median", "mean"] : [""]
            for statistic in statistics {
                for definition in Definition.allCases {
                    let name = [label, statistic, definition.title].filter { !$0.isEmpty }.joined(separator: ", ")
                    out.append(row(name, ofCase, definition, mean: statistic == "mean", building: building))
                }
            }
            return out + detail(label, ofCase)
        }
    }

    private static func median(_ values: [Double]) -> Double {
        TimedRuns.Summary(milliseconds: values).medianMs
    }

    private static func mean(_ values: [Double]) -> Double {
        values.reduce(0, +) / Double(max(1, values.count))
    }

    private static func row(_ name: String, _ sets: [SpeedRecord], _ definition: Definition, mean asMean: Bool,
                            building: Bool) -> String {
        let reading = sets[0].kind == .read
        var figures: [Double] = [], spreads: [Double] = [], missing = false
        for engine in engines {
            let own = sets.filter { $0.engine == engine }
            missing = missing || own.map(\.turn).sorted() != sets[0].part.turns(engine)
            let perTurn = own.map { set in asMean ? mean(definition.values(set)) : median(definition.values(set)) }
            let figure = reading ? median(own.flatMap(definition.values)) : mean(perTurn)
            figures.append(figure)
            spreads.append(figure > 0 ? ((perTurn.max() ?? 0) - (perTurn.min() ?? 0)) / figure : 0)
        }
        let (ours, llama) = (figures[0], figures[1])
        func shown(_ ms: Double) -> String {
            guard ms > 0 else { return "-" }
            guard reading else { return String(format: "%.2f ms", ms) }
            return String(format: "%.1f tok/s", Double(sets[0].tokens ?? 0) * 1000 / ms)
        }
        var line = "\(name): ours \(shown(ours)), llama.cpp \(shown(llama)), ratio "
        if !missing, ours > 0, llama > 0 {
            let ratio = llama / ours
            line += String(format: "%.3f (%.1f %% %@ tokens per second)", ratio, abs(ratio - 1) * 100,
                           ratio >= 1 ? "more" : "fewer")
        } else {
            line += "-"
        }
        line += String(format: ", turns %.1f %% / %.1f %%", spreads[0] * 100, spreads[1] * 100)
        if missing { line += "  TURNS MISSING" }
        if building || sets.contains(where: \.noisy) || spreads.contains(where: { $0 > TimedRuns.largestCleanSpread }) {
            line += "  NOISY"
        }
        return line
    }

    /// Our GPU time beside our wall time, how far single samples lay apart, and how the sets were run.
    private static func detail(_ label: String, _ sets: [SpeedRecord]) -> [String] {
        engines.compactMap { engine in
            let own = sets.filter { $0.engine == engine }.sorted { $0.turn < $1.turn }
            let wall = TimedRuns.Summary(milliseconds: own.flatMap(\.wallMs))
            guard !own.isEmpty, wall.medianMs > 0 else { return nil }
            let what = own[0].kind == .read ? "reading" : "step"
            var line = String(format: "  %@ %@: %@ wall median %.2f ms (%.2f to %.2f)", label, engine, what,
                              wall.medianMs, wall.minMs, wall.maxMs)
            let gpu = TimedRuns.Summary(milliseconds: own.flatMap(\.gpuMs))
            if gpu.medianMs > 0 {
                line += String(format: ", GPU %.2f ms, gap %.2f ms", gpu.medianMs, wall.medianMs - gpu.medianMs)
            }
            line += String(format: ", extra %.3f ms", median(own.flatMap(\.extraMs)))
            line += ", \(own.map(\.wallMs.count).reduce(0, +)) samples, attempts by turn "
            line += own.map { "\($0.attempts ?? 1)" }.joined(separator: "/")
            let thermals = own.flatMap { $0.thermals + [$0.thermal].compactMap { $0 } }
            if let low = thermals.min(), let high = thermals.max() {
                line += low == high ? ", thermal state \(low)" : ", thermal state \(low) to \(high)"
            }
            if let rest = own[0].rest { line += String(format: ", rest %.0f s before each", rest) }
            return line
        }
    }

    /// What a user waits for at the start of a reply: one token to the picked token, straight after a step and after
    /// the GPU has been idle, and the difference.
    private static func pauses(_ records: [SpeedRecord], building: Bool) -> [String] {
        let sets = records.filter { $0.kind == .pause }
        guard !sets.isEmpty else { return [] }
        /// The mean of the turns' medians, or nil without all of an engine's turns.
        func figure(_ engine: String, _ label: String) -> (ms: Double, spread: Double)? {
            let own = sets.filter { $0.engine == engine && $0.label == label }
            guard own.map(\.turn).sorted() == SpeedPart.pause.turns(engine) else { return nil }
            let perTurn = own.map { median(Definition.pick.values($0)) }
            let ms = mean(perTurn)
            return (ms, ms > 0 ? ((perTurn.max() ?? 0) - (perTurn.min() ?? 0)) / ms : 0)
        }
        func shown(_ ms: Double?) -> String { ms.map { String(format: "%.2f ms", $0) } ?? "-" }
        let labels = [("straight", "one token straight after a step"), ("after idle", "one token after 15 s idle")]
        var out = labels.map { label, name in
            let figures = engines.map { figure($0, label) }
            var line = "\(name), at position 512, to the picked token: ours \(shown(figures[0]?.ms)), "
            line += "llama.cpp \(shown(figures[1]?.ms))"
            line += ", turns " + figures.map { $0.map { String(format: "%.1f %%", $0.spread * 100) } ?? "-" }
                .joined(separator: " / ")
            if figures.contains(where: { $0 == nil }) { line += "  TURNS MISSING" }
            if building || figures.contains(where: { ($0?.spread ?? 0) > TimedRuns.largestCleanSpread }) { line += "  NOISY" }
            return line
        }
        let extra = engines.map { engine -> Double? in
            guard let after = figure(engine, "after idle"), let straight = figure(engine, "straight") else { return nil }
            return after.ms - straight.ms
        }
        out.append("extra after the pause: ours \(shown(extra[0])), llama.cpp \(shown(extra[1]))")
        for engine in engines {
            let gpu = sets.filter { $0.engine == engine && $0.label == "after idle" }.flatMap(\.gpuMs)
            if !gpu.isEmpty { out.append(String(format: "  %@ after idle: GPU median %.2f ms", engine, median(gpu))) }
        }
        return out
    }

    private static func written(_ records: [SpeedRecord]) -> [String] {
        let written = records.filter { $0.kind == .write }
        guard let first = written.first else { return [] }
        for other in written where other.written != first.written {
            let at = zip(first.written, other.written).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                ?? min(first.written.count, other.written.count)
            return ["DIFFERENT TOKENS: \(first.engine) turn \(first.turn) and \(other.engine) turn \(other.turn) "
                    + "part at written token \(at)"]
        }
        guard written.map(\.turn).sorted() == [1, 2, 3, 4] else {
            return ["tokens not compared: not all four turns have records"]
        }
        return ["every turn wrote the same \(first.written.count) tokens"]
    }

    /// The time of every load as it was.
    private static func loads(_ records: [SpeedRecord]) -> [String] {
        let loads = records.filter { $0.kind == .load }
        guard !loads.isEmpty else { return [] }
        func seconds(_ engine: String, _ turn: Int) -> Double? {
            loads.first { $0.engine == engine && $0.turn == turn }?.seconds
        }
        var out = engines.map { engine in
            "\(engine): file opened to first step done (warm file cache), by turn "
                + loads.filter { $0.engine == engine }.sorted { $0.turn < $1.turn }
                .map { String(format: "%d: %.2f s", $0.turn, $0.seconds ?? 0) }.joined(separator: ", ")
        }
        // Only a part of one hold has turns to compare: each engine's second load, side by side at the hold's end.
        guard records[0].part.turns("ours") == [1, 4] else { return out }
        let ratio = seconds("llama", 3).flatMap { llama in seconds("ours", 4).map { llama / $0 } }
        out.append("load, llama.cpp's time / ours (above 1: ours loads sooner), turns 3 and 4: "
                   + (ratio.map { String(format: "%.3f", $0) } ?? "-"))
        if let ours = seconds("ours", 1), let llama = seconds("llama", 2) {
            out.append(String(format: "  first loads, not in the ratio: ours %.2f s, llama.cpp %.2f s", ours, llama))
        }
        return out
    }

    private static func memory(_ records: [SpeedRecord]) -> [String] {
        let measured: [(String, KeyPath<SpeedRecord, Int?>)] =
            [("Metal allocated", \.allocatedBytes), ("footprint", \.footprintBytes)]
        let moments: [(String, SpeedRecord.Kind)] = [("after load", .load), ("after the cases", .memory)]
        return measured.flatMap { what, path in
            moments.compactMap { when, kind -> String? in
                let own = records.filter { $0.kind == kind }
                guard !own.isEmpty else { return nil }
                let figures = engines.map { engine in
                    own.filter { $0.engine == engine }.sorted { $0.turn < $1.turn }.compactMap { $0[keyPath: path] }
                        .map(Double.init)
                }
                let shown = figures.map { $0.map { String(format: "%.2f", $0 / 1e9) }.joined(separator: " / ") + " GB" }
                let complete = engines.allSatisfy { engine in
                    own.filter { $0.engine == engine }.map(\.turn).sorted() == own[0].part.turns(engine)
                }
                let ratio = complete && mean(figures[1]) > 0 ? String(format: "%.3f", mean(figures[0]) / mean(figures[1])) : "-"
                return "\(what) \(when), ours / llama.cpp's (above 1: ours holds more), ours \(shown[0]), "
                    + "llama.cpp \(shown[1]): \(ratio)"
            }
        }
    }

    /// The runs of the diagnosis in the order they ran, one line each.
    private static func diagnosis(_ records: [SpeedRecord]) -> [String] {
        records.filter { $0.kind == .steady }.enumerated().map { i, record in
            let gpu = record.stepGpuMs.first.map { String(format: ", GPU %.1f ms", $0) } ?? ""
            return String(format: "%2d %@ %@: wall %.1f ms%@, thermal state %d", i + 1, record.engine, record.label,
                          record.wallMs.first ?? 0, gpu, record.thermals.first ?? -1)
        }
    }
}
