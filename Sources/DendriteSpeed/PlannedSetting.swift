/// The name of a way of our planned copying, as commands take it and records keep it: `planned`, the rule as it is, or
/// `planned:NEAR:ROWS` with a part of it left out or cut short. The one reading of these names, for every tool that runs,
/// counts or compares them. Which values there are is for the engine to say (`CopyTrial`).
public struct PlannedSetting: Equatable, Sendable {
    /// The tokens after the last copy that are looked at, and the most rows of a round.
    public let near, rows: Int

    /// Nil for a name that is not one of planned copying, or not of this form.
    public init?(_ name: String) {
        let words = name.split(separator: ":", omittingEmptySubsequences: false)
        switch (words.first, words.count) {
        case ("planned", 1):
            (near, rows) = (16, 64)
        case ("planned", 3):
            guard let near = Int(words[1]), let rows = Int(words[2]) else { return nil }
            (self.near, self.rows) = (near, rows)
        default:
            return nil
        }
    }
}
