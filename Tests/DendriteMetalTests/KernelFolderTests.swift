import Foundation
import Testing
@testable import DendriteMetal

/// A folder of its own, gone after `body`, with its links resolved, as the program's folder is.
private func inFolder(_ body: (URL) throws -> Void) throws {
    let folder = FileManager.default.temporaryDirectory.resolvingSymlinksInPath()
        .appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    try body(folder)
}

private func makeKernelBundle(in folder: URL) throws {
    let kernels = folder.appendingPathComponent("Dendrite_Made.bundle/Kernels")
    try FileManager.default.createDirectory(at: kernels, withIntermediateDirectories: true)
    try Data("// made".utf8).write(to: kernels.appendingPathComponent("made.metal"))
}

/// Every place a bundle can lie in, each a folder of its own.
private func places(in root: URL) -> [URL] {
    KernelFolder.folders(mainResources: root.appendingPathComponent("main-resources"),
                         main: root.appendingPathComponent("main"),
                         program: root.appendingPathComponent("program/bin/tool"),
                         ownResources: root.appendingPathComponent("own/holder/own-resources"),
                         own: root.appendingPathComponent("own/holder/own.xctest"))
}

@Test func theFoldersAreLookedInInThisOrder() throws {
    try inFolder { root in
        let expected = ["main-resources", "main", "program/bin", "program/Resources", "own/holder/own-resources",
                        "own/holder/own.xctest", "own/holder"]
        #expect(places(in: root).map(\.path) == expected.map { root.appendingPathComponent($0).path })
    }
}

@Test(arguments: 0..<7)
func theBundleIsFoundInAnyOfTheFolders(place: Int) throws {
    try inFolder { root in
        let folders = places(in: root)
        try makeKernelBundle(in: folders[place])
        let bundle = try KernelFolder.bundle(ofTarget: "Made", in: folders)
        #expect(bundle.url(forResource: "made.metal", withExtension: nil, subdirectory: "Kernels") != nil)
    }
}

@Test func theFirstFolderThatHasOneWins() throws {
    try inFolder { root in
        let folders = places(in: root)
        try makeKernelBundle(in: folders[5])
        try makeKernelBundle(in: folders[2])
        let bundle = try KernelFolder.bundle(ofTarget: "Made", in: folders)
        #expect(bundle.bundleURL.deletingLastPathComponent().path == folders[2].path)
    }
}

/// A program started through a link finds what lies beside the program, not beside the link.
@Test func theProgramsLinkIsResolved() throws {
    try inFolder { root in
        let real = root.appendingPathComponent("real"), link = root.appendingPathComponent("link")
        try FileManager.default.createDirectory(at: real, withIntermediateDirectories: true)
        try Data().write(to: real.appendingPathComponent("tool"))
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: real.appendingPathComponent("tool"))
        let folders = KernelFolder.folders(mainResources: nil, main: root.appendingPathComponent("main"), program: link,
                                           ownResources: nil, own: root.appendingPathComponent("own/x"))
        #expect(folders.map(\.lastPathComponent) == ["main", "real", "Resources", "x", "own"])
    }
}

@Test func noFolderIsAnError() throws {
    try inFolder { root in
        let thrown = #expect(throws: GPUError.self) { try KernelFolder.bundle(ofTarget: "Made", in: places(in: root)) }
        guard case .missingSource("Made") = thrown else {
            Issue.record("\(String(describing: thrown))")
            return
        }
    }
}

@Test func theKernelsOfThisTargetAreFoundInATestRun() throws {
    let bundle = try KernelFolder.bundle(ofTarget: "DendriteMetal")
    #expect(bundle.url(forResource: "probe.metal", withExtension: nil, subdirectory: "Kernels") != nil)
}
