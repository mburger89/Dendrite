/// The rounds of copying on followed replies, counted without a model, for both engines' ways of copying: what is
/// guessed depends on the text alone, so two ways with the same rounds cannot differ in time.
public enum CopyRoundsReport {
    /// A line for each setting and file, and at the end one setting of each group whose rounds are the same on every
    /// reply. `rounds` gives a setting's rounds on a reply, each as guesses made and kept.
    public static func lines(settings: [String], files: [(path: String, texts: GivenTexts)], prompts: [Int],
                             rounds: (String, GivenReply) throws -> [[Int]]) throws -> [String] {
        var out: [String] = [], signatures: [String: [[Int]]] = [:]
        for setting in settings {
            for file in files {
                var made: [[Int]] = [], tokens = 0
                for number in prompts {
                    guard let reply = file.texts.replies.first(where: { $0.prompt == number }) else {
                        throw GuessSpeedError.wrongTexts("\(file.path) has no reply for prompt \(number)")
                    }
                    let own = try rounds(setting, reply)
                    made += own
                    tokens += reply.tokens.count
                    // The reply is marked, so that two settings cannot be equal by rounds that fell into other replies.
                    signatures[setting, default: []] += [[-1, number]] + own
                }
                let kept = made.reduce(0) { $0 + $1[1] }
                let tenths = kept * 1000 / max(1, tokens)
                out.append("\(setting) \(file.path): \(made.count) rounds for \(tokens) tokens, "
                           + "\(tenths / 10).\(tenths % 10) % copied, " + sizes(made.map { $0[0] }))
            }
        }
        return out + ["distinct: " + distinct(signatures).joined(separator: ",")]
    }

    /// How many rounds had how many rows: the guesses and the token they follow.
    public static func sizes(_ guesses: [Int]) -> String {
        [(0...0, "1 row"), (1...15, "2-16"), (16...31, "17-32"), (32...63, "33-64")].map { range, rows in
            "\(guesses.filter(range.contains).count) of \(rows)"
        }.joined(separator: ", ")
    }

    /// Of each group with the same rounds, the setting with the smallest round and then the further look near the last
    /// copy: the one the choice takes among equals. Settings that are not of planned copying go by their names.
    public static func distinct(_ rounds: [String: [[Int]]]) -> [String] {
        func order(_ setting: String) -> (Int, Int, String) {
            guard let parts = PlannedSetting(setting) else { return (.max, 0, setting) }
            return (parts.rows, -parts.near, setting)
        }
        return Dictionary(grouping: rounds.keys) { rounds[$0] ?? [] }.values
            .compactMap { $0.min { order($0) < order($1) } }.sorted()
    }
}
