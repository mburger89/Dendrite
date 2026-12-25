import DendriteSpeed
import Foundation

/// The ratios from the raw file of `scripts/speed-compare.sh`.
enum SpeedReport: ProofCommand {
    static let name = "speed-summary"
    static let usage = "speed-summary --file RAW"
    static let valueOptions: Set<String> = ["--file"]
    static let flags: Set<String> = []
    static let measuresSpeed = false

    static func run(_ arguments: [String]) throws {
        guard let path = try option("file", in: arguments) else { throw ProofFailure("--file is needed") }
        for line in SpeedSummary.lines(try String(contentsOf: URL(filePath: path), encoding: .utf8)) { print(line) }
    }
}
