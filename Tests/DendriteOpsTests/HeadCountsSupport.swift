@testable import DendriteOps
import Testing

/// Every pair that has been tried, for tests that run for each.
let bothSizes = HeadCounts.tried
/// Every attention shape that has been tried, and those of them that are not Qwen3.5's.
let allShapes = AttentionShape.tried
let newShapes = [AttentionShape.plain32, .qwen3, .qwen25]

extension HeadCounts: CustomTestStringConvertible {
    public var testDescription: String { "\(query) query and \(deltaValues) delta value heads" }
}

extension AttentionShape: CustomTestStringConvertible {
    public var testDescription: String {
        "\(queryHeads)/\(kvHeads) heads of \(headWidth), \(pairs), norms \(hasNorms), gate \(hasGate)"
    }
}
