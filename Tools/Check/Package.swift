// swift-tools-version: 6.2
import PackageDescription

// The development-only reference tool: it runs pieces of the model through llama.cpp's ggml. Nothing in the product depends
// on it, and it is the only place llama.cpp is linked.
let package = Package(
    name: "DendriteCheck",
    platforms: [.macOS(.v14)],
    // Only for the speed comparisons, so that both engines are asked the same and written by the same loop.
    dependencies: [.package(name: "Dendrite", path: "../..")],
    targets: [
        // The same build Bismuth uses, so values and timings are those of the real thing.
        .binaryTarget(name: "llama", url: "https://github.com/ggml-org/llama.cpp/releases/download/b13468/llama-b13468-xcframework.zip", checksum: "e7f42256e21bedeb8d2a8f98c20147c274bcd1f35f97641eb7eef7ccf63a6152"),
        // llama.cpp's ways of copying from earlier text, its own source files compiled in: the framework has none of them.
        .target(name: "LlamaCopying", exclude: ["llama.cpp/LICENSE"],
                // The copied files stay as they are, so their narrowing conversions are not ours to fix.
                cxxSettings: [.unsafeFlags(["-Wno-shorten-64-to-32"])]),
        // The framework is copied beside the program.
        .executableTarget(name: "dendrite-check", dependencies: ["llama", "LlamaCopying", .product(name: "DendriteSpeed", package: "Dendrite"),
                                                              // For the writing loop that guess-speed drives llama.cpp through.
                                                              .product(name: "DendriteQwen", package: "Dendrite")],
                          // For quick-eval's matrix work: Accelerate's current BLAS and LAPACK declarations.
                          swiftSettings: [.unsafeFlags(["-Xcc", "-DACCELERATE_NEW_LAPACK"])],
                          linkerSettings: [.unsafeFlags(["-Xlinker", "-rpath", "-Xlinker", "@executable_path"])]),
        .testTarget(name: "CheckTests", dependencies: ["dendrite-check"]),
    ],
    swiftLanguageModes: [.v6],
    cxxLanguageStandard: .cxx17
)
