import DendriteMetal

/// Ratios of turns that share a hold, and so whatever the machine did then. Their median with its spread is what a
/// figure that hangs on 1 % is judged by.
struct Paired {
    var ratios: [Double]
    /// Pairs with a noisy turn: they are not among the ratios.
    var noisy = 0

    var median: Double { TimedRuns.Summary(milliseconds: ratios).medianMs }

    var line: String {
        let left = noisy == 0 ? "" : ", \(noisy) noisy \(noisy == 1 ? "pair" : "pairs") left out"
        guard let low = ratios.min(), let high = ratios.max() else { return "no pairs" + left }
        return String(format: "median %.3f (%.3f to %.3f) over %d pairs", median, low, high, ratios.count) + left
    }

    /// The two turns of each pair, as `scripts/speed-compare.sh` and `guess-compare.sh` run them: one of each engine.
    static let turns = [(1, 2), (4, 3), (6, 5), (7, 8)]
}
