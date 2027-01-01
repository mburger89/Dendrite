/// The sizes and choices of a model's attention, which the attention and preparing kernels are compiled for. Only the
/// shapes that have been tried can be made.
public struct AttentionShape: Sendable, Equatable {
    /// Which two values of a head turn together: (2i, 2i + 1), or i and i + half of the rotated part.
    public enum Pairs: Sendable { case neighbours, halves }

    public let queryHeads, kvHeads, headWidth: Int
    /// How many of a head's values turn with the position.
    public let rotated: Int
    public let pairs: Pairs
    /// RMS norms of each query and key head.
    public let hasNorms: Bool
    /// A sigmoid gate on attention's output, whose values come with the queries.
    public let hasGate: Bool

    private init(tried queryHeads: Int, _ kvHeads: Int, _ headWidth: Int, _ rotated: Int, _ pairs: Pairs,
                 norms: Bool, gate: Bool) {
        self.queryHeads = queryHeads
        self.kvHeads = kvHeads
        self.headWidth = headWidth
        self.rotated = rotated
        self.pairs = pairs
        hasNorms = norms
        hasGate = gate
    }

    /// Qwen3.5's two sizes.
    static let qwen27B = AttentionShape(tried: 24, 4, 256, 64, .halves, norms: true, gate: true)
    static let qwen9B = AttentionShape(tried: 16, 4, 256, 64, .halves, norms: true, gate: true)
    /// Llama 3.1 and Devstral.
    static let plain32 = AttentionShape(tried: 32, 8, 128, 128, .neighbours, norms: false, gate: false)
    static let qwen3 = AttentionShape(tried: 32, 8, 128, 128, .halves, norms: true, gate: false)
    /// Qwen2.5 Coder 7B.
    static let qwen25 = AttentionShape(tried: 28, 4, 128, 128, .halves, norms: false, gate: false)
    /// Every shape that has been tried.
    public static let tried = [qwen27B, qwen9B, plain32, qwen3, qwen25]

    /// Nil for a shape that has not been tried.
    public init?(queryHeads: Int, kvHeads: Int, headWidth: Int, rotated: Int, pairs: Pairs, hasNorms: Bool,
                 hasGate: Bool) {
        let wanted = AttentionShape(tried: queryHeads, kvHeads, headWidth, rotated, pairs, norms: hasNorms,
                                    gate: hasGate)
        guard Self.tried.contains(wanted) else { return nil }
        self = wanted
    }

    /// How many query heads read each key/value head.
    var queriesPerKVHead: Int { queryHeads / kvHeads }

    /// The most query rows of one block of the kernel without accelerators: a block's queries, rounded up to 8, have
    /// to fit the 32 of its memory.
    public var maxRowsPerBlock: Int { min(5, 32 / queriesPerKVHead) }

    /// What the kernels that depend on the shape are compiled with.
    var macros: [String: Int] {
        ["DNR_QUERY_HEADS": queryHeads, "DNR_KV_HEADS": kvHeads, "DNR_HEAD_WIDTH": headWidth, "DNR_ROTATED": rotated,
         "DNR_NEIGHBOUR_PAIRS": pairs == .neighbours ? 1 : 0, "DNR_NORMS": hasNorms ? 1 : 0,
         "DNR_GATE": hasGate ? 1 : 0]
    }
}
