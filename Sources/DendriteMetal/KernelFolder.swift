import Foundation

/// Where the kernel files are. SwiftPM's own accessor for a target's resources ends the process when it finds
/// nothing, which no app that uses this package can answer, so the bundles are looked for here.
package enum KernelFolder {
    /// For `Bundle(for:)`, which wants a class of this module.
    private final class Anchor {}

    /// The bundle of a target's resources, from the places an app, a command line program or a test run has it in.
    package static func bundle(ofTarget target: String) throws(GPUError) -> Bundle {
        let own = Bundle(for: Anchor.self)
        return try bundle(ofTarget: target,
                          in: folders(mainResources: Bundle.main.resourceURL, main: Bundle.main.bundleURL,
                                      program: Bundle.main.executableURL, ownResources: own.resourceURL,
                                      own: own.bundleURL))
    }

    /// The bundle in the first of `folders` that has one.
    package static func bundle(ofTarget target: String, in folders: [URL]) throws(GPUError) -> Bundle {
        for folder in folders {
            if let bundle = Bundle(url: folder.appendingPathComponent("Dendrite_\(target).bundle")) { return bundle }
        }
        throw .missingSource(target)
    }

    /// The places to look in, in order. `main` and `mainResources` are the program's bundle, `own` and `ownResources`
    /// the one that holds this module's code, which in a test run is not the program's.
    static func folders(mainResources: URL?, main: URL, program: URL?, ownResources: URL?, own: URL) -> [URL] {
        // A program started through a link lies somewhere else than the link.
        let beside = program?.resolvingSymlinksInPath().deletingLastPathComponent()
        return [mainResources, main, beside, beside?.deletingLastPathComponent().appendingPathComponent("Resources"),
                ownResources, own, own.deletingLastPathComponent()].compactMap { $0 }
    }
}
