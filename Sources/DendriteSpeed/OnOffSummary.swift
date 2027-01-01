import DendriteMetal

/// Our ordinary replies with copying on beside the same with it off, from a raw file of each. Turn `n` of both was run
/// in the same hold, one after the other, so each pair is judged by itself.
public enum OnOffSummary {
    public static func lines(off: String, on: String) -> [String] {
        let sides = [off, on].map { GuessSummary.latest($0).filter { $0.kind == .reply } }
        let noisy = sides.map { $0.filter(\.noisy).count }.reduce(0, +)
        let clean = sides.map { $0.filter { !$0.noisy } }
        let prompts = Set(clean[0].compactMap(\.prompt)).intersection(clean[1].compactMap(\.prompt)).sorted()
        let turns = Set(clean[0].map(\.turn)).intersection(clean[1].map(\.turn)).sorted()
        func text(_ prompt: Int) -> String {
            sides.joined().first { $0.prompt == prompt }?.text ?? "prompt \(prompt)"
        }
        // Run, but with no clean reply on one of the sides: "all replies" and the verdict are without them.
        let lacking = Set(sides.joined().compactMap(\.prompt)).subtracting(prompts).sorted()
        let without = lacking.isEmpty ? ""
            : "; without \(lacking.map(text).joined(separator: ", ")) (no clean reply on both sides)"

        /// On's time over off's for each turn that has all of `prompts` in both.
        func pairs(_ prompts: [Int]) -> Paired {
            Paired(ratios: turns.compactMap { turn in
                let times = clean.map { side -> Double? in
                    let own = side.filter { $0.turn == turn && prompts.contains($0.prompt ?? -1) }
                    guard Set(own.compactMap(\.prompt)) == Set(prompts) else { return nil }
                    return own.reduce(0) { $0 + ($1.seconds ?? 0) }
                }
                guard let without = times[0], let with = times[1], without > 0 else { return nil }
                return with / without
            })
        }
        var out = ["ordinary replies, ours: time with copying on over time with it off, turn by turn; above 1 it costs."]
        out += prompts.map { "on / off, time, \(text($0)): \(pairs([$0]).line)" }
        let all = pairs(prompts)
        out.append("on / off, time, all replies: \(all.line)")
        if noisy > 0 { out.append("\(noisy) noisy replies left out") }
        // Replies of two ways of copying are not one side of a comparison.
        let ways = clean.map { Set($0.map { $0.copying ?? "off" }) }
        if ways.contains(where: { $0.count > 1 }) {
            return out + ["verdict: none, MIXED COPYING: " + ways.map { $0.sorted().joined(separator: " and ") }
                .joined(separator: " against ")]
        }
        guard all.ratios.count >= 2 else { return out + ["verdict: too few pairs" + without] }
        var verdict = "verdict: copying on is at most 1 % slower: \(all.median <= 1.01 ? "yes" : "NO") (by the median)"
        if let low = all.ratios.min(), let high = all.ratios.max(), low <= 1.01, high > 1.01 {
            verdict += "; the pairs lie on both sides of the limit"
        }
        if all.ratios.count < 6 { verdict += "; fewer than 6 pairs" }
        return out + [verdict + without]
    }
}
