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
        .library(name: "DendriteModel", targets: ["DendriteModel"]),
        .library(name: "DendriteQwen", targets: ["DendriteQwen"]),
        .library(name: "DendriteLlama", targets: ["DendriteLlama"]),
        // Opens any supported file, with the model type its architecture calls for.
        .library(name: "Dendrite", targets: ["Dendrite"]),
        // The calls an app makes, without any of the engine. `Dendrite` passes it on.
        .library(name: "DendriteInterface", targets: ["DendriteInterface"]),
        // The definitions of the speed comparison, which Tools/Check uses too. No product needs it.
        .library(name: "DendriteSpeed", targets: ["DendriteSpeed"]),
    ],
    targets: [
        .target(name: "DendriteGGUF"),
        // Kernels are text, compiled at run time.
        .target(name: "DendriteMetal", resources: [.copy("Kernels")]),
        .target(name: "DendriteOps", dependencies: ["DendriteGGUF", "DendriteMetal"], resources: [.copy("Kernels")]),
        // What every language model needs and no one architecture owns: tokenizer, sampler, the writing loop, the word
        // and output tables.
        .target(name: "DendriteModel", dependencies: ["DendriteGGUF", "DendriteMetal", "DendriteOps"]),
        // The Qwen3.5 and 3.8 models. Passes `DendriteModel` on to whoever imports it.
        .target(name: "DendriteQwen", dependencies: ["DendriteGGUF", "DendriteMetal", "DendriteOps", "DendriteModel"]),
        // The plain models: every layer is attention and a feed-forward part (Llama, Mistral, Qwen2.5 and Qwen3).
        .target(name: "DendriteLlama", dependencies: ["DendriteGGUF", "DendriteMetal", "DendriteOps", "DendriteModel"]),
        // One file, a copy of the one in docs/dendrite-interface.md; a test holds the two together.
        .target(name: "DendriteInterface"),
        .target(name: "Dendrite", dependencies: ["DendriteInterface", "DendriteGGUF", "DendriteMetal", "DendriteOps",
                                                 "DendriteModel", "DendriteQwen", "DendriteLlama"]),
        // What is measured when our speed is put beside llama.cpp's, the same code for both. Knows no engine.
        .target(name: "DendriteSpeed", dependencies: ["DendriteMetal"]),
        .executableTarget(name: "dendrite-proof",
                          dependencies: ["Dendrite", "DendriteInterface", "DendriteLlama", "DendriteQwen", "DendriteSpeed"]),
        // What the tests of more than one target need to know about the model files, and the tiny models. No product
        // has it.
        .target(name: "DendriteTestSupport", dependencies: ["DendriteGGUF", "DendriteOps"], path: "Tests/Support"),
        .testTarget(name: "DendriteSpeedTests", dependencies: ["DendriteSpeed"]),
        .testTarget(name: "DendriteTests", dependencies: ["Dendrite", "DendriteInterface", "DendriteTestSupport"]),
        .testTarget(name: "DendriteGGUFTests", dependencies: ["DendriteGGUF"]),
        .testTarget(name: "DendriteMetalTests", dependencies: ["DendriteMetal"]),
        .testTarget(name: "DendriteOpsTests", dependencies: ["DendriteOps", "DendriteTestSupport"]),
        .testTarget(name: "DendriteModelTests", dependencies: ["DendriteModel", "DendriteTestSupport"]),
        // The command line is a dependency for the judging of `compare`, which is tested without a GPU.
        .testTarget(name: "DendriteQwenTests",
                    dependencies: ["DendriteQwen", "DendriteLlama", "Dendrite", "dendrite-proof",
                                   "DendriteTestSupport"]),
        .testTarget(name: "DendriteLlamaTests", dependencies: ["DendriteLlama", "Dendrite", "DendriteTestSupport"]),
    ]
)
