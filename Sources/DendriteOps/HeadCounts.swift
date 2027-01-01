/// The head counts a Qwen3.5 model's kernels are compiled for. Everything else about the heads is the same in each:
/// 4 key/value heads of 256 and 16 delta-net key heads of 128.
public struct HeadCounts: Sendable, Equatable {
    /// Attention heads.
    public let query: Int
    /// Delta-net value heads.
    public let deltaValues: Int
    /// The attention layers' shape, whose query heads are `query`.
    public let attention: AttentionShape

    private init(tried attention: AttentionShape, _ deltaValues: Int) {
        query = attention.queryHeads
        self.deltaValues = deltaValues
        self.attention = attention
    }

    public static let qwen27B = HeadCounts(tried: .qwen27B, 48)
    /// The 9B and the 4B.
    public static let qwen9B = HeadCounts(tried: .qwen9B, 32)
    /// Every pair that has been tried.
    public static let tried = [qwen27B, qwen9B]

    /// Nil for a pair that has not been tried.
    public init?(query: Int, deltaValues: Int) {
        guard let pair = Self.tried.first(where: { $0.query == query && $0.deltaValues == deltaValues }) else {
            return nil
        }
        self = pair
    }

    /// What the delta-net's kernels, which depend on the counts, are compiled with.
    var macros: [String: Int] { ["DNR_QUERY_HEADS": query, "DNR_DELTA_VALUE_HEADS": deltaValues] }
}
