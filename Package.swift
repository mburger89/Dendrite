// swift-tools-version: 6.2
import PackageDescription

// Only Apple's frameworks. Everything that needs llama.cpp lives in the nested package Tools/Check.
let package = Package(
    name: "Dendrite",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "DendriteGGUF", targets: ["DendriteGGUF"]),
        .library(name: "DendriteMetal", targets: ["DendriteMetal"]),
        .library(name: "DendriteOps", targets: ["DendriteOps"]),
        .library(name: "DendriteQwen", targets: ["DendriteQwen"]),
        // The definitions of the speed comparison, which Tools/Check uses too. No product needs it.
        .library(name: "DendriteSpeed", targets: ["DendriteSpeed"]),
    ],
    targets: [
        .target(name: "DendriteGGUF"),
        // Kernels are text, compiled at run time.
        .target(name: "DendriteMetal", resources: [.copy("Kernels")]),
        .target(name: "DendriteOps", dependencies: ["DendriteGGUF", "DendriteMetal"], resources: [.copy("Kernels")]),
        // The Qwen3.8 model. The only target that knows about language models.
        .target(name: "DendriteQwen", dependencies: ["DendriteGGUF", "DendriteMetal", "DendriteOps"]),
        // What is measured when our speed is put beside llama.cpp's, the same code for both. Knows no engine.
        .target(name: "DendriteSpeed", dependencies: ["DendriteMetal"]),
        .executableTarget(name: "dendrite-proof", dependencies: ["DendriteQwen", "DendriteSpeed"]),
        // What the tests of more than one target need to know about the model files. No product has it.
        .target(name: "DendriteTestSupport", path: "Tests/Support"),
        .testTarget(name: "DendriteSpeedTests", dependencies: ["DendriteSpeed"]),
        .testTarget(name: "DendriteGGUFTests", dependencies: ["DendriteGGUF"]),
        .testTarget(name: "DendriteMetalTests", dependencies: ["DendriteMetal"]),
        .testTarget(name: "DendriteOpsTests", dependencies: ["DendriteOps", "DendriteTestSupport"]),
        // The command line is a dependency for the judging of `compare`, which is tested without a GPU.
        .testTarget(name: "DendriteQwenTests", dependencies: ["DendriteQwen", "dendrite-proof", "DendriteTestSupport"]),
    ]
)
