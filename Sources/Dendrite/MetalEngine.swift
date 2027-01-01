import DendriteGGUF
@_exported import DendriteInterface
import DendriteMetal
import DendriteModel
import Foundation

/// Dendrite's own version.
let dendriteVersion = "0.1.0"

/// Dendrite behind the calls of `DendriteInterface`.
public struct MetalEngine: DendriteEngine {
    public init() {}

    public var version: String { dendriteVersion }

    /// Whether the file can be run with these options and how much memory it then takes, from its header: no weights
    /// are read and no buffer is made.
    public func check(_ file: URL, _ options: DendriteOptions) -> DendriteCheck {
        check(file, options, workingSetLimit: nil)
    }

    /// With a limit of the caller's in place of this GPU's.
    func check(_ file: URL, _ options: DendriteOptions, workingSetLimit: Int?) -> DendriteCheck {
        do {
            // On a Mac that cannot run Dendrite, the answer does not depend on the file.
            let gpu = try GPU()
            guard gpu.hasAccelerators else { throw ModelError.needsNewerSystem }
            let support = try Support(file: GGUFFile(url: file), options: options, gpu: gpu,
                                      workingSetLimit: workingSetLimit)
            return .runs(memoryBytes: Int64(support.memoryBytes), canGuess: support.canGuess)
        } catch {
            return .refused(problem(error))
        }
    }

    /// Compiles every kernel and multiplies a small matrix on the GPU. Loads no model file.
    public func selfTest() throws(DendriteProblem) {
        try selfTest(expecting: SelfTest.products)
    }

    /// With other results to expect, for the test of a GPU that computes wrongly.
    func selfTest(expecting: (Int) -> [Float]) throws(DendriteProblem) {
        do {
            try SelfTest.run(gpu: GPU(), expecting: expecting)
        } catch {
            throw selfTestProblem(error)
        }
    }
}
