import DendriteMetal

/// The raw files of the tuning prompts, one for each model and way of copying, turned into a choice. Ours is one setting
/// for all the files: the least total time, and within 1 % the smaller round and then the further look near the last copy. llama.cpp gets
/// its fastest method for each file.
public enum SettingsSummary {
    private struct Key: Hashable { let engine, setting: String }

    /// The seconds of each turn in which every prompt of the model was written without noise.
    private struct Figure {
        var turns: [Double] = []
        /// The turns that have records, and those of them that are clean.
        var tried: Set<Int> = []
        var clean: Set<Int> = []
        var leftOut = 0
        var seconds: Double { TimedRuns.Summary(milliseconds: turns).medianMs }
        var spread: Double {
            guard let low = turns.min(), let high = turns.max(), seconds > 0 else { return 0 }
            return (high - low) / seconds
        }
    }

    public static func lines(_ files: [String]) -> [String] {
        var records: [String: [GuessRecord]] = [:]
        for raw in files {
            let words = raw.split(separator: "\n").first { $0.hasPrefix("## model ") }?.split(separator: " ") ?? []
            let model = words.count > 2 ? String(words[2]) : "unnamed"
            // A unit, and so what is run again, has the setting as it was given; llama.cpp writes its own out in full.
            let asked = given(raw, model: model)
            records[model, default: []] += GuessSummary.latest(raw).filter { $0.kind == .reply }.map { record in
                var record = record
                record.copying = asked ?? record.copying
                return record
            }
        }
        let models = records.keys.sorted()
        var figures: [Key: [String: Figure]] = [:]
        for model in models {
            let ofModel = records[model] ?? []
            let prompts = Set(ofModel.compactMap(\.prompt))
            let bySetting = Dictionary(grouping: ofModel) { Key(engine: $0.engine, setting: $0.copying ?? "off") }
            for (key, own) in bySetting {
                var figure = Figure()
                for turn in Set(own.map(\.turn)).sorted() {
                    let replies = own.filter { $0.turn == turn }
                    figure.tried.insert(turn)
                    if Set(replies.compactMap(\.prompt)) == prompts, !replies.contains(where: \.noisy) {
                        figure.turns.append(replies.reduce(0) { $0 + ($1.seconds ?? 0) })
                        figure.clean.insert(turn)
                    } else {
                        figure.leftOut += 1
                    }
                }
                figures[key, default: [:]][model] = figure
            }
        }
        var out = [
            "seconds of all tuning replies, the median of the turns; a turn with a reply missing or noisy is left out.",
        ]
        let keys = figures.keys.sorted { ($0.engine, $0.setting) < ($1.engine, $1.setting) }
        out += keys.map { line($0, figures[$0] ?? [:], models) }
        return out + ours(figures, models) + theirs(figures, models)
    }

    /// The setting in the name of the raw file's units, `tune[-llama].MODEL.SETTING.tN`.
    private static func given(_ raw: String, model: String) -> String? {
        guard let line = raw.split(separator: "\n").first(where: { $0.hasPrefix("## hold tune") }) else { return nil }
        let words = line.split(separator: " ")
        guard words.count > 2, let start = words[2].range(of: ".\(model)."), let end = words[2].lastIndex(of: "."),
              start.upperBound < end else { return nil }
        return String(words[2][start.upperBound..<end])
    }

    private static func turns(_ count: Int) -> String { count == 1 ? "1 turn" : "\(count) turns" }

    private static func line(_ key: Key, _ own: [String: Figure], _ models: [String]) -> String {
        let found = models.compactMap { model in own[model].map { (model, $0) } }.filter { !$0.1.turns.isEmpty }
        let count = found.map(\.1.turns.count).min() ?? 0
        var line = String(format: "%@ %@: %.2f s over %@", key.engine == "ours" ? "ours" : "llama.cpp", key.setting,
                          found.reduce(0) { $0 + $1.1.seconds }, turns(count))
        line += " (" + found.map { String(format: "%@ %.2f s, turns %.1f %% apart", $0.0, $0.1.seconds, $0.1.spread * 100) }
            .joined(separator: "; ") + ")"
        let leftOut = own.values.reduce(0) { $0 + $1.leftOut }
        if leftOut > 0 { line += ", \(turns(leftOut)) left out" }
        if found.count < models.count, key.engine == "ours" { line += "  MISSING for some files" }
        return line
    }

    /// The rows and the look near the last copy of a way of planned copying; other names sort last.
    private static func shape(_ setting: String) -> (rows: Int, near: Int) {
        PlannedSetting(setting).map { ($0.rows, $0.near) } ?? (.max, 0)
    }

    /// The units still wanted, of every one of `models`. A setting with a turn after the first was confirmed, and has to
    /// have every turn that the confirmed ones have; one seen only in screening has to have been seen at all. Without
    /// that either could drop out of the choice unseen.
    private static func lacking(_ figures: [Key: [String: Figure]], engine: String, _ models: [String]) -> [String] {
        let own = figures.filter { $0.key.engine == engine }
        let confirmed = own.filter { _, byModel in
            models.contains { !(byModel[$0]?.tried ?? []).subtracting([1]).isEmpty }
        }
        let expected = confirmed.values.reduce(into: Set<Int>()) { turns, byModel in
            for model in models { turns.formUnion(byModel[model]?.tried ?? []) }
        }
        let prefix = engine == "ours" ? "tune" : "tune-llama"
        return own.flatMap { key, byModel in
            models.flatMap { model -> [String] in
                let wanted: Set<Int>
                if confirmed[key] != nil {
                    wanted = expected.subtracting(byModel[model]?.clean ?? [])
                } else {
                    wanted = byModel[model].map { $0.clean.isEmpty ? $0.tried : [] } ?? []
                }
                return wanted.map { "\(prefix).\(model).\(key.setting).t\($0)" }
            }
        }.sorted()
    }

    private static func refusal(_ whose: String, _ units: [String]) -> String {
        "NOT CHOSEN for \(whose): a setting lacks a clean turn. Run again, with the same TUNE_SETTINGS and TUNE_TURNS: "
            + "COMPARE_REPEAT=" + units.joined(separator: ",")
    }

    private static func ours(_ figures: [Key: [String: Figure]], _ models: [String]) -> [String] {
        let wanted = lacking(figures, engine: "ours", models)
        if !wanted.isEmpty { return [refusal("ours", wanted)] }
        let complete = figures.compactMap { key, own -> (setting: String, seconds: Double, turns: Int)? in
            let found = models.compactMap { own[$0] }.filter { !$0.turns.isEmpty }
            guard key.engine == "ours", found.count == models.count else { return nil }
            return (key.setting, found.reduce(0) { $0 + $1.seconds }, found.map(\.turns.count).min() ?? 0)
        }
        // A setting measured in fewer turns is one that screening put aside.
        let most = complete.map(\.turns).max() ?? 0
        let measured = complete.filter { $0.turns == most }
        guard let least = measured.map(\.seconds).min() else { return [] }
        let near = measured.filter { $0.seconds <= least * 1.01 }.sorted { a, b in
            let (first, second) = (shape(a.setting), shape(b.setting))
            return (first.rows, -first.near, a.seconds, a.setting) < (second.rows, -second.near, b.seconds, b.setting)
        }
        return ["chosen for ours, over \(models.count) files and \(turns(most)): \(near[0].setting) "
                + String(format: "(%.2f s; the least is %.2f s)", near[0].seconds, least)]
    }

    private static func theirs(_ figures: [Key: [String: Figure]], _ models: [String]) -> [String] {
        models.compactMap { model in
            let wanted = lacking(figures, engine: "llama", [model])
            if !wanted.isEmpty { return refusal("llama.cpp, \(model)", wanted) }
            let own = figures.compactMap { key, byModel -> (setting: String, figure: Figure)? in
                guard key.engine == "llama", let figure = byModel[model], !figure.turns.isEmpty else { return nil }
                return (key.setting, figure)
            }
            let most = own.map(\.figure.turns.count).max() ?? 0
            let best = own.filter { $0.figure.turns.count == most }
                .min { ($0.figure.seconds, $0.setting) < ($1.figure.seconds, $1.setting) }
            return best.map {
                String(format: "chosen for llama.cpp, %@: %@ (%.2f s over %@)", model, $0.setting, $0.figure.seconds,
                       turns(most))
            }
        }
    }
}
