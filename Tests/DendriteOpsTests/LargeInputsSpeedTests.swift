// What `largeInputs` costs. Runs only on request, in a release build and under the GPU lock:
// swift build -c release --build-tests -Xswiftc -enable-testing
// DENDRITE_SPEED=1 scripts/gpu.sh --timed swift test -c release --skip-build --filter theCostOfLargeInputs
// With DENDRITE_SPEED=512 only the products of 512 rows are timed.
import DendriteGGUF
import DendriteMetal
import Foundation
import Metal
import Testing
@testable import DendriteOps

private let request = ProcessInfo.processInfo.environment["DENDRITE_SPEED"]

/// What a multiply is asked and given.
private enum Arm: String, CaseIterable {
    case plain = "without the flag"
    case flagged = "with it, no row large"
    case oneLarge = "with it, one row large"
    case allLarge = "with it, every row large"
}

@Test(.enabled(if: request != nil, "DENDRITE_SPEED is not set"))
func theCostOfLargeInputs() throws {
    let gpu = try GPU()
    let matmul = try MatMul(gpu: gpu), stream = try CommandStream(gpu: gpu)
    var random = Random(53)
    for (inputs, outputs) in [(12288, 4096), (32768, 5120)] {
        for type in [TensorType.q6_K, .q4_K] {
            let file = try matrixFile(type, inputs: inputs, outputs: outputs,
                                      bytes: randomBytes(type, elements: inputs * outputs, using: &random))
            let w = try WeightMatrix(gpu: gpu, file: file, name: "w", storage: .copied)
            try matmul.prepare([w], maxRows: 512, largeInputs: true)
            let ordinary = (0..<512 * inputs).map { _ in Float.random(in: -1...1, using: &random) }
            var large = ordinary
            for row in 0..<512 { large[row * inputs + row] = 1.5e7 }
            var one = ordinary
            one[0] = 1.5e7
            let buffers: [Arm: any MTLBuffer] = [
                .plain: try floatBuffer(gpu, ordinary), .flagged: try floatBuffer(gpu, ordinary),
                .oneLarge: try floatBuffer(gpu, one), .allLarge: try floatBuffer(gpu, large),
            ]
            let output = try gpu.buffer(bytes: 512 * outputs * 4)
            for rows in request == "512" ? [512] : [8, 512] {
                // There and back again, so that no arm always comes first.
                for (round, arms) in [Arm.allCases, Arm.allCases.reversed()].enumerated() {
                    for arm in arms {
                        let input = try #require(buffers[arm])
                        let times = try TimedRuns.measure { repeats in
                            try stream.run { e in
                                for _ in 0..<repeats {
                                    try matmul.encode(e, w, input: input, inputOffset: 0,
                                                      output: output, outputOffset: 0, rows: rows, path: nil,
                                                      largeInputs: arm != .plain)
                                }
                            }
                        }
                        print(String(format: "cost %d->%d %@ %3d rows, round %d, %@: %.4f ms GPU (spread %.1f %%), %.4f ms wall%@",
                                     inputs, outputs, "\(type)", rows, round + 1, arm.rawValue, times.gpu.medianMs,
                                     times.gpu.spread * 100, times.wall.medianMs, times.noisy ? " NOISY" : ""))
                    }
                }
            }
        }
    }
}
