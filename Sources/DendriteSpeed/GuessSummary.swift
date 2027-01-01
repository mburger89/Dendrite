import DendriteMetal
import Foundation

/// The raw file of `scripts/guess-compare.sh`, turned into ratios. "ratio" is our tokens per second over llama.cpp's:
/// above 1 we are faster. A reply's figure pools its turns, total tokens over total seconds; the figure over all replies
/// is llama.cpp's total time over ours. No ratio is given unless both engines have every one of their turns. A pair of
/// turns with a noisy one is in no time, and the line says how many were left out.
public enum GuessSummary {
    private static let engines = ["ours", "llama"]

    public static func lines(_ raw: String) -> [String] {
        var records = latest(raw)
        // A quick run appended to the file of a series says nothing about the series.
        if records.contains(where: { !$0.quick }) { records.removeAll(where: \.quick) }
        var out = [
            "ratio = our tokens per second / llama.cpp's; above 1 we are faster. Turns of a reply are pooled, total tokens",
            "over total seconds; over all replies it is total time. Time runs from the first token's pick to the last:",
            "drafting, checking, picking, following and taking back, but not reading the prompt. \"turns\" is how far apart",
            "an engine's two turns were in time, ours / llama.cpp's; above 5 % the line is marked NOISY.",
        ]
        guard !records.isEmpty else { return out + ["NO RECORDS"] }
        if records.contains(where: \.quick) { out.append("QUICK RUN: to see that it works, not to be quoted") }
        let plan = GuessPlan(quick: records.contains(where: \.quick))
        for arm in GuessArm.allCases {
            let ofArm = records.filter { $0.arm == arm }
            let replies = ofArm.filter { $0.kind == .reply }
            guard !ofArm.isEmpty else { continue }
            out.append("")
            if arm == .four { out.append("four: llama.cpp asks for at most \(plan.fourGuesses) guesses, ours for 7") }
            out += copying(arm, replies)
            var modes = 0
            for mode in ReplyMode.allCases {
                let ofMode = replies.filter { $0.mode == mode }
                guard !ofMode.isEmpty else { continue }
                modes += 1
                let name = "\(arm.rawValue) \(mode.rawValue)"
                out += plan.prompts(arm).map { prompt in
                    let cell = ofMode.filter { $0.prompt == prompt }
                    // The copying arm's prompts are in a file that only the run had: its records carry their names.
                    let kind = cell.compactMap(\.text).first
                        ?? (arm == .copy ? "prompt \(prompt)" : ReplyPrompt.all[prompt].kind)
                    return "\(name), \(kind): " + replyLine(cell)
                }
                out.append("\(name), all \(plan.prompts(arm).count) replies: "
                           + overallLine(ofMode, plan.prompts(arm).map { (mode, $0) }))
            }
            if arm == .copy { out += copyPairs(replies, plan.prompts(arm)) }
            if modes > 1 {
                let expected = ReplyMode.allCases.flatMap { mode in plan.prompts(arm).map { (mode, $0) } }
                out.append("\(arm.rawValue), both modes, all \(expected.count) replies: " + overallLine(replies, expected))
            }
            out += rounds(arm, replies) + reading(arm, replies)
        }
        return out + memory(records)
    }

    /// The records of the latest run of each hold. A build beside a hold, or a stop, spoils whatever ran then, and which
    /// reply that was is not known: all of the hold's records are marked.
    static func latest(_ raw: String) -> [GuessRecord] {
        var order: [String] = [], holds: [String: [Substring]] = [:], key = ""
        for line in raw.split(separator: "\n") {
            if line.hasPrefix("## hold ") {
                key = String(line.dropFirst(8).prefix { $0 != " " })
                if !order.contains(key) { order.append(key) }
                holds[key] = []
            } else {
                if !order.contains(key) { order.append(key) }
                holds[key, default: []].append(line)
            }
        }
        return order.flatMap { key -> [GuessRecord] in
            let lines = holds[key] ?? []
            let spoilt = lines.contains { $0.contains("gpu.sh: NOISY") || $0.contains("STOPPED") }
            return lines.compactMap { line in
                guard line.hasPrefix("{"),
                      var record = try? JSONDecoder().decode(GuessRecord.self, from: Data(line.utf8)) else { return nil }
                record.noisy = record.noisy || spoilt || (record.thermal ?? 0) > 0
                return record
            }
        }
    }

    private struct Sums {
        var tokens = 0, seconds = 0.0
        /// The seconds of each turn.
        var turns: [Int: Double] = [:]
        var made = 0, kept = 0, differing = 0

        init(_ records: [GuessRecord]) {
            for record in records {
                tokens += record.tokens ?? 0
                seconds += record.seconds ?? 0
                turns[record.turn, default: 0] += record.seconds ?? 0
                made += record.guessesMade ?? 0
                kept += record.guessesKept ?? 0
                differing += record.differing ?? 0
            }
        }

        var spread: Double {
            guard let low = turns.values.min(), let high = turns.values.max(), seconds > 0 else { return 0 }
            return (high - low) / (seconds / Double(turns.count))
        }
    }

    /// Both engines' replies to one prompt in one mode have each turn once.
    private static func complete(_ cell: [GuessRecord]) -> Bool {
        engines.allSatisfy { engine in
            cell.filter { $0.engine == engine }.map(\.turn).sorted() == GuessPlan.turns(engine, arm: cell.first?.arm ?? .guess)
        }
    }

    /// Replies whose guesses were scored with different heads are not one measurement.
    private static func mixedHeads(_ replies: [GuessRecord]) -> Bool {
        Set(replies.filter { $0.engine == "ours" }.map { $0.head ?? "" }).count > 1
    }

    /// Nor are replies of which an engine copied in more than one way.
    private static func mixedCopying(_ replies: [GuessRecord]) -> Bool {
        engines.contains { engine in Set(replies.filter { $0.engine == engine }.map { $0.copying ?? "" }).count > 1 }
    }

    private static func copying(_ arm: GuessArm, _ replies: [GuessRecord]) -> [String] {
        engines.compactMap { engine in
            let ways = Set(replies.filter { $0.engine == engine }.compactMap(\.copying)).sorted()
            return ways.isEmpty ? nil : "\(arm.rawValue) \(engine) copies by \(ways.joined(separator: " and "))"
        }
    }

    private static func sameWork(_ cell: [GuessRecord]) -> Bool { Set(cell.map { $0.tokens ?? 0 }).count <= 1 }

    private static func percent(_ part: Int, _ whole: Int) -> String {
        whole > 0 ? String(format: "%.1f %%", Double(part) * 100 / Double(whole)) : "-"
    }

    private static func ratio(_ ratio: Double) -> String {
        String(format: "ratio %.3f (%.1f %% %@ tokens per second)", ratio, abs(ratio - 1) * 100,
               ratio >= 1 ? "more" : "fewer")
    }

    /// What the times are taken from: the records of the pairs of turns in which none is noisy. With no such pair all
    /// are kept to be shown, and no ratio is given.
    private static func timed(_ records: [GuessRecord]) -> (records: [GuessRecord], left: Int, clean: Bool) {
        func isOf(_ pair: (Int, Int), _ record: GuessRecord) -> Bool {
            record.turn == (record.engine == "ours" ? pair.0 : pair.1)
        }
        let spoilt = Paired.turns.filter { pair in records.contains { isOf(pair, $0) && $0.noisy } }
        let rest = records.filter { record in !spoilt.contains { isOf($0, record) } }
        return rest.isEmpty ? (records, spoilt.count, spoilt.isEmpty) : (rest, spoilt.count, true)
    }

    private static func leftOut(_ count: Int) -> String {
        count == 0 ? "" : ", \(count) noisy \(count == 1 ? "pair" : "pairs") left out"
    }

    private static func replyLine(_ cell: [GuessRecord]) -> String {
        let timed = timed(cell)
        // What was picked and kept does not depend on the time it took: counted over every turn.
        let all = engines.map { engine in Sums(cell.filter { $0.engine == engine }) }
        let sums = engines.map { engine in Sums(timed.records.filter { $0.engine == engine }) }
        let (ours, llama) = (sums[0], sums[1])
        func speed(_ sum: Sums) -> String {
            sum.seconds > 0 ? String(format: "%.2f tok/s", Double(sum.tokens) / sum.seconds) : "-"
        }
        var line = "ours \(speed(ours)), llama.cpp \(speed(llama)), "
        if complete(cell), sameWork(cell), !mixedHeads(cell), !mixedCopying(cell), timed.clean, ours.seconds > 0,
           llama.seconds > 0 {
            line += ratio((Double(ours.tokens) / ours.seconds) / (Double(llama.tokens) / llama.seconds))
        } else {
            line += "ratio -"
        }
        line += String(format: ", turns %.1f %% / %.1f %%", ours.spread * 100, llama.spread * 100)
        line += ", kept \(percent(all[0].kept, all[0].made)) / \(percent(all[1].kept, all[1].made))"
        line += ", own picks differing \(all[0].differing)/\(all[0].tokens) / \(all[1].differing)/\(all[1].tokens)"
        if !complete(cell) { line += "  TURNS MISSING" }
        if !sameWork(cell) { line += "  DIFFERENT WORK: the replies are not equally long" }
        if mixedHeads(cell) { line += "  MIXED HEADS" }
        if mixedCopying(cell) { line += "  MIXED COPYING" }
        if cell.first?.arm == .copy {
            line += ", copied \(percent(all[0].kept, all[0].tokens)) / \(percent(all[1].kept, all[1].tokens)) of the tokens"
        }
        if cell.contains(where: \.noisy) || sums.contains(where: { $0.spread > TimedRuns.largestCleanSpread }) {
            line += "  NOISY"
        }
        line += leftOut(timed.left)
        return line
    }

    private static func overallLine(_ replies: [GuessRecord], _ expected: [(ReplyMode, Int)]) -> String {
        let cells = expected.map { mode, prompt in replies.filter { $0.mode == mode && $0.prompt == prompt } }
        let missing = !cells.allSatisfy(complete), different = !cells.allSatisfy(sameWork)
        let mixed = mixedHeads(replies), copiers = mixedCopying(replies)
        let timed = timed(replies)
        let all = engines.map { engine in Sums(replies.filter { $0.engine == engine }) }
        let sums = engines.map { engine in Sums(timed.records.filter { $0.engine == engine }) }
        let (ours, llama) = (sums[0], sums[1])
        var line = String(format: "ours %.1f s, llama.cpp %.1f s, ", ours.seconds, llama.seconds)
        let comparable = !missing && !different && !mixed && !copiers && timed.clean && ours.seconds > 0
        line += comparable ? ratio(llama.seconds / ours.seconds) : "ratio -"
        line += String(format: ", turns %.1f %% / %.1f %%", ours.spread * 100, llama.spread * 100)
        line += ", kept \(percent(all[0].kept, all[0].made)) / \(percent(all[1].kept, all[1].made))"
        if missing { line += "  TURNS MISSING" }
        if different { line += "  DIFFERENT WORK" }
        if mixed { line += "  MIXED HEADS" }
        if copiers { line += "  MIXED COPYING" }
        if replies.contains(where: \.noisy) || sums.contains(where: { $0.spread > TimedRuns.largestCleanSpread }) {
            line += "  NOISY"
        }
        line += leftOut(timed.left)
        return line
    }

    /// Total time over the replies, llama.cpp's over ours, in each pair of turns; and what the comparison rests on.
    private static func copyPairs(_ replies: [GuessRecord], _ prompts: [Int]) -> [String] {
        var pairs = Paired(ratios: [])
        for (ourTurn, llamaTurn) in Paired.turns {
            let sides = [("ours", ourTurn), ("llama", llamaTurn)].map { engine, turn in
                replies.filter { $0.engine == engine && $0.turn == turn }
            }
            guard sides.allSatisfy({ Set($0.compactMap(\.prompt)) == Set(prompts) }) else { continue }
            let (mine, theirs) = (Sums(sides[0]), Sums(sides[1]))
            if sides.joined().contains(where: \.noisy) {
                pairs.noisy += 1
            } else if mine.seconds > 0 {
                pairs.ratios.append(theirs.seconds / mine.seconds)
            }
        }
        return [
            "copy greedy, paired (all replies, ratio by the two turns of a hold): " + pairs.line,
            "  llama.cpp copies by a single method (it can chain several), the fastest tried for this file. Both engines",
            "  follow the same fixed greedy text, and neither pays for guesses past its end.",
        ]
    }

    private static func median(_ values: [Double]) -> Double { TimedRuns.Summary(milliseconds: values).medianMs }

    /// Over every round of the arm, by the number of guesses it made.
    private static func rounds(_ arm: GuessArm, _ replies: [GuessRecord]) -> [String] {
        engines.flatMap { (engine: String) -> [String] in
            let all: [[Double]] = replies.filter { $0.engine == engine }.flatMap { $0.roundList ?? [] }
            let byCount: [Int: [[Double]]] = Dictionary(grouping: all.filter { $0.count == 5 }) { Int($0[0]) }
            return byCount.keys.sorted().map { (count: Int) -> String in
                let rounds: [[Double]] = byCount[count] ?? []
                let draft = median(rounds.map { $0[2] }), check = median(rounds.map { $0[3] })
                let whole = median(rounds.map { $0[4] })
                return String(format: "  %@ %@, %d guesses: %d rounds, median draft %.2f ms, check %.2f ms, round %.2f ms",
                              arm.rawValue, engine, count, rounds.count, draft, check, whole)
            }
        }
    }

    private static func reading(_ arm: GuessArm, _ replies: [GuessRecord]) -> [String] {
        engines.compactMap { engine in
            let own = replies.filter { $0.engine == engine }
            guard !own.isEmpty else { return nil }
            return String(format: "  %@ %@: prompts to the first token in %.2f s over %d replies (not in the ratios)",
                          arm.rawValue, engine, own.reduce(0) { $0 + ($1.readSeconds ?? 0) }, own.count)
        }
    }

    private static func memory(_ records: [GuessRecord]) -> [String] {
        var out = ["", "memory after a process's last reply. Footprint: the memory the system counts to the process, GPU",
                   "buffers included; pages of the model file that are only mapped and clean are likely not in it."]
        for arm in GuessArm.allCases {
            for engine in engines {
                let own = records.filter { $0.arm == arm && $0.engine == engine }
                let after = own.filter { $0.kind == .memory }
                guard !after.isEmpty else { continue }
                func shown(_ bytes: [Int]) -> String {
                    bytes.map { String(format: "%.2f", Double($0) / 1e9) }.joined(separator: " / ") + " GB"
                }
                let footprint = shown(after.compactMap(\.footprintBytes))
                let allocated = shown(after.compactMap(\.allocatedBytes))
                let loads = own.filter { $0.kind == .load }.compactMap(\.seconds)
                let loaded: String = loads.map { String(format: "%.1f", $0) }.joined(separator: " / ")
                out.append("\(arm.rawValue) \(engine): footprint \(footprint), Metal allocated \(allocated), loaded in \(loaded) s")
            }
        }
        return out
    }
}
