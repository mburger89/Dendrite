import DendriteOps
import Testing

/// Every pair that has been tried, for tests that run for each.
let bothSizes = HeadCounts.tried

extension HeadCounts: CustomTestStringConvertible {
    public var testDescription: String { "\(query) query and \(deltaValues) delta value heads" }
}
