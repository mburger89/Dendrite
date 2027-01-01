import DendriteInterface
import DendriteSpeed
import Foundation

/// The judging of `chat-check` and the made-up chat it writes. Nothing here touches the GPU or a file.

enum ChatLimits {
    /// How far the estimate of `check` may be from what is held.
    static let sizeShare = 0.10
    static let replyTokens = 120
    /// How many tokens the chat of `same` comes to about, replies included.
    static let chatTokens = 2000
}

// MARK: - Where two replies part

/// A position where a reply's pick is not the reference's, and how far from the best score the two are.
struct Parting: Equatable {
    let position: Int
    /// Nil where that reply has no token here.
    let own, reference: Int32?
    /// The larger of the two tokens' distances from the best score of the reference's row, over the size of that score.
    /// Infinite where one of the replies has no token here.
    let gap: Double
    var isNearTie: Bool { gap <= CompareLimits.nearTie }
}

/// The partings of two replies that were written after the same text, in order. `row(at)` gives the scores that follow
/// the reference's first `at` tokens, read anew. Stops behind the first that is no near tie: the answer is known then.
func judgeReplies(own: [Int32], reference: [Int32], row: (Int) throws -> [Float]) throws -> [Parting] {
    var found: [Parting] = []
    for (position, pair) in zip(own, reference).enumerated() where pair.0 != pair.1 {
        let scores = try row(position)
        guard let best = scores.max(), best.isFinite else {
            throw ProofFailure("the row at position \(position) has no best score")
        }
        let gaps = try [pair.0, pair.1].map { token in
            guard scores.indices.contains(Int(token)), !scores[Int(token)].isNaN else {
                throw ProofFailure("the row at position \(position) has no score for token \(token)")
            }
            return (Double(best) - Double(scores[Int(token)])) / abs(Double(best))
        }
        let parting = Parting(position: position, own: pair.0, reference: pair.1, gap: gaps.max() ?? .infinity)
        found.append(parting)
        if !parting.isNearTie { return found }
    }
    let shorter = min(own.count, reference.count)
    if own.count != reference.count {
        found.append(Parting(position: shorter, own: own.dropFirst(shorter).first,
                             reference: reference.dropFirst(shorter).first, gap: .infinity))
    }
    return found
}

/// Follows a reply that is already known: the model's own pick is kept, and the known token is written in its place, so
/// that a chat goes on from the same text whichever way it is written. The session asks `allows` first with the pick it
/// would have written.
final class FollowingFilter: DendriteTokenFilter {
    let reference: [Int32]
    /// What the model itself would have written at each position.
    private(set) var own: [Int32] = []
    private var position = 0

    init(_ reference: [Int32]) { self.reference = reference }

    var isActive: Bool { true }

    func allows(_ token: Int32) -> Bool {
        if own.count == position { own.append(token) }
        return !reference.indices.contains(position) || token == reference[position]
    }

    func mask(_ scores: UnsafeMutableBufferPointer<Float>) {
        guard reference.indices.contains(position) else { return }
        for token in scores.indices where token != Int(reference[position]) { scores[token] = -.infinity }
    }

    func accept(_ token: Int32) { position += 1 }
}

/// Keeps the row that follows what was read: it refuses the first pick, and the whole row comes to `mask`.
final class RowKeeper: DendriteTokenFilter {
    private(set) var scores: [Float] = []
    var isActive: Bool { scores.isEmpty }
    func allows(_ token: Int32) -> Bool { false }
    func mask(_ row: UnsafeMutableBufferPointer<Float>) { scores = Array(row) }
    func accept(_ token: Int32) {}
}

// MARK: - Sizes and times

func isWithin(_ share: Double, _ estimate: Int, of held: Int) -> Bool {
    held > 0 && abs(Double(estimate - held)) <= share * Double(held)
}

func median(_ values: [Double]) -> Double {
    let sorted = values.sorted(), middle = sorted.count / 2
    guard !sorted.isEmpty else { return 0 }
    return sorted.count.isMultiple(of: 2) ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle]
}

/// The control's damage: the first layer's part of every row is zeroed. A row holds `layers` parts of one size.
func zeroFirstLayer(of rows: inout [UInt8], rowBytes: Int, layers: Int) throws {
    guard layers > 0, rowBytes > 0, rowBytes.isMultiple(of: layers) else {
        throw ProofFailure("a row of \(rowBytes) bytes does not hold \(layers) layers of one size")
    }
    for start in stride(from: 0, to: rows.count, by: rowBytes) {
        for at in start..<min(start + rowBytes / layers, rows.count) { rows[at] = 0 }
    }
}

// MARK: - The made-up chat

/// Made-up notes, one to a line.
func madeUpNotes(_ lines: Range<Int>) -> String {
    let rooms = ["Larch", "Alder", "Birch", "Cedar", "Maple", "Rowan", "Hazel"]
    let things = ["chairs", "lamps", "screens", "cables", "cups", "whiteboards", "plants", "keys"]
    return lines.map { line in
        "Note \(line + 1): room \(rooms[line % rooms.count]) has \(3 + line % 17) \(things[line % things.count]), "
            + "checked on day \(1 + line % 28) of month \(1 + line % 12).\n"
    }.joined()
}

/// The three messages of the chat as a family's format writes them: a request, the result of a tool and a further
/// request. The second and third begin by closing the reply before them.
func chatMessages(_ format: ChatFormat, notes: String) -> [String] {
    let system = "You help with the rooms of a made-up office."
    let first = "Here are the notes about the rooms:\n\n\(notes)\nWhich room suits a meeting of nine people? Look up the "
        + "bookings of the rooms Larch and Alder first, and say what you need them for."
    let result = #"{"bookings": [{"room": "Larch", "from": "09:00", "to": "10:30"}, "#
        + #"{"room": "Alder", "from": "13:00", "to": "14:00"}]}"#
    let last = "Write the plan for the day as a short list, and give a reason for each line."

    switch format {
    case .qwen35, .qwen3, .qwen25:
        let think = format == .qwen25 ? "" : "<think>\n\n</think>\n\n"
        let reply = "<|im_start|>assistant\n" + think, end = "<|im_end|>\n"
        func user(_ text: String) -> String { "<|im_start|>user\n\(text)\(end)\(reply)" }
        return ["<|im_start|>system\n\(system)\(end)" + user(first),
                end + user("<tool_response>\n\(result)\n</tool_response>"), end + user(last)]
    case .llama31:
        func header(_ role: String) -> String { "<|start_header_id|>\(role)<|end_header_id|>\n\n" }
        let end = "<|eot_id|>"
        func turn(_ role: String, _ text: String) -> String { header(role) + text + end + header("assistant") }
        return [header("system") + system + end + turn("user", first), end + turn("ipython", result),
                end + turn("user", last)]
    case .mistral:
        return ["[SYSTEM_PROMPT]\(system)[/SYSTEM_PROMPT][INST]\(first)[/INST]",
                "</s>[TOOL_RESULTS]\(result)[/TOOL_RESULTS]", "</s>[INST]\(last)[/INST]"]
    }
}
