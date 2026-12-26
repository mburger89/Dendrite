import DendriteGGUF
import DendriteOps
import DendriteTestSupport
import Foundation
import Testing

/// The step against what llama.cpp computed for layer 0 (see Tools/Check/CAPTURES.md), fed with its captured
/// projections. Needs the model for the small weights, and the captured values.
@Suite(.serialized, .enabled(if: Capture.available, "DENDRITE_MODEL and DENDRITE_CAPTURES are not both set"))
struct DeltaNetCaptureTests {
    static let limit: Float = 1e-3

    @Test func promptFromEmpty() throws {
        let capture = try Capture("c512")
        let input = try capture.input()
        let weights = try Capture.weights()
        let rig = try DeltaNetRig(heads: Capture.heads(), weights: weights)
        try compare(rig.step(input), capture)
        // llama.cpp writes the state after the last row here; without rollback, so do we.
        let whole = try DeltaNetRig(heads: Capture.heads(), weights: weights, maxRollback: 0)
        try compare(whole.step(input), capture)
        try compareState(whole, capture)
    }

    @Test(arguments: ["c5", "c1"])
    func shortStep(name: String) throws {
        let capture = try Capture(name)
        let rig = try DeltaNetRig(heads: Capture.heads(), weights: Capture.weights(), maxRollback: name == "c1" ? 0 : 5)
        rig.state.load(recurrent: try capture.floats("state_recurrent"), history: try capture.floats("state_conv"))
        try compare(rig.step(capture.input()), capture)
        try compareState(rig, capture)
    }

    /// `c5`, all five kept, then `r5`, which applies those five first.
    @Test func keptRowsAreAppliedByTheNextStep() throws {
        let first = try Capture("c5"), second = try Capture("r5")
        let rig = try DeltaNetRig(heads: Capture.heads(), weights: Capture.weights())
        rig.state.load(recurrent: try first.floats("state_recurrent"), history: try first.floats("state_conv"))
        try compare(rig.step(first.input()), first)
        rig.state.keep(5)
        try compare(rig.step(second.input()), second)
        try compareState(rig, second)
    }

    private func compare(_ ours: DeltaNetReference.Outputs, _ capture: Capture,
                         sourceLocation: SourceLocation = #_sourceLocation) throws {
        let delta = deltaError(ours.delta, try capture.floats("gdn_out"))
        let gated = deltaError(ours.normGated, try capture.floats("norm_gated"))
        #expect(delta < Self.limit, "\(capture.name) gdn_out: \(delta)", sourceLocation: sourceLocation)
        #expect(gated < Self.limit, "\(capture.name) norm_gated: \(gated)", sourceLocation: sourceLocation)
    }

    private func compareState(_ rig: DeltaNetRig, _ capture: Capture,
                              sourceLocation: SourceLocation = #_sourceLocation) throws {
        let error = deltaError(rig.committed, try capture.floats("state_out"))
        #expect(error < Self.limit, "\(capture.name) state_out: \(error)", sourceLocation: sourceLocation)
    }
}

/// One captured case of layer 0.
struct Capture {
    static var available: Bool { path("DENDRITE_MODEL") != nil && path("DENDRITE_CAPTURES") != nil }

    private static func path(_ variable: String) -> URL? {
        ProcessInfo.processInfo.environment[variable].map { URL(fileURLWithPath: $0) }
    }

    /// The head counts of the file the run names, whose captures these have to be.
    static func heads() throws -> HeadCounts {
        let file = try GGUFFile(url: #require(path("DENDRITE_MODEL")))
        guard case .int(let query) = file.metadata["qwen35.attention.head_count"],
              case .int(let values) = file.metadata["qwen35.ssm.time_step_rank"] else {
            throw MissingHeadCounts()
        }
        return try #require(HeadCounts(query: query, deltaValues: values))
    }

    private struct MissingHeadCounts: Error {}

    static func weights() throws -> DeltaNetWeights {
        let url = try #require(path("DENDRITE_MODEL"))
        return try DeltaNetWeights(file: GGUFFile(url: url), index: 0, heads: heads())
    }

    let name: String
    private let folder: URL

    init(_ name: String) throws {
        self.name = name
        folder = try #require(Self.path("DENDRITE_CAPTURES")).appendingPathComponent(name)
        try requireFittingCaptures(folder)
    }

    func floats(_ tensor: String) throws -> [Float] {
        let data = try Data(contentsOf: folder.appendingPathComponent("0.\(tensor).f32"))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    func input() throws -> DeltaNetInput {
        DeltaNetInput(qkv: try floats("qkv"), z: try floats("z"), alpha: try floats("alpha"),
                      beta: try floats("beta_raw"),
                      rows: try floats("alpha").count / DeltaNetShape(try Self.heads()).valueHeads)
    }
}
