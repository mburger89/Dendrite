import DendriteGGUF
import DendriteMetal
@_spi(Timing) import DendriteOps
import DendriteQwen
import Foundation
import Metal

/// A whole delta-net layer, from its input to its output, and beside it its eight multiplies alone.
enum LayerTiming: ProofCommand {
    static let name = "layer"
    static let usage = """
        layer [--rows N,N] [--path row|acceleratorFew|accelerator] [--captures DIR (default: $DENDRITE_CAPTURES)]
              [--model PATH (default: $DENDRITE_MODEL)]
          Times delta-net layer 0 with 0 and 5 rows pending, and its multiplies alone. Without captures the inputs
          are random and the state starts empty.
        """

    static let valueOptions: Set<String> = ["--rows", "--path", "--captures", "--model"]
    static let flags: Set<String> = []

    /// The rows one check can take back, and so how many can be pending.
    private static let guesses = 5

    static func run(_ arguments: [String]) throws {
        let rowList = try option("rows", in: arguments) ?? "1,5,512"
        let rowCounts = try rowList.split(separator: ",", omittingEmptySubsequences: false).map {
            guard let rows = Int($0), (1...512).contains(rows) else { throw ProofFailure("--rows takes numbers from 1 to 512") }
            return rows
        }
        let chosen = try option("path", in: arguments).map {
            guard let path = MatMulPath(rawValue: $0) else { throw ProofFailure("--path takes row, acceleratorFew or accelerator") }
            return path
        }
        let environment = ProcessInfo.processInfo.environment
        guard let model = try option("model", in: arguments) ?? environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let captures = (try option("captures", in: arguments) ?? environment["DENDRITE_CAPTURES"])
            .map { URL(fileURLWithPath: $0) }

        let file = try GGUFFile(url: URL(fileURLWithPath: model))
        try requireQwen35(file, for: name)
        let gpu = try GPU()
        let stream = try CommandStream(gpu: gpu)
        let layer = try DeltaNetLayer(gpu: gpu, file: file, index: 0, heads: QwenConfiguration(file: file).heads,
                                      maxGuesses: guesses)
        layer.path = chosen
        let width = layer.workspace.width
        let bytes = layer.workspace.maxRows * width * 4
        let input = try gpu.buffer(bytes: bytes), output = try gpu.buffer(bytes: bytes)

        print("""
        GPU: \(gpu.device.name), layer 0, \(captures == nil ? "random inputs" : "captured inputs and states"), \
        thermal state \(ProcessInfo.processInfo.thermalState.rawValue)
        Wall time is what llama.cpp's figures are. "rest" is the layer less its multiplies.
        """)
        for rows in rowCounts {
            try fill(input, layer: layer, rows: rows, captures: captures)
            func step(_ encoder: any MTLComputeCommandEncoder, _ count: Int) throws {
                try layer.encode(encoder, input: input, output: output, rows: count)
            }
            // Two steps, so that both of the state's pending buffers hold real rows. The rows of the second are the
            // ones that stay in the workspace, which the multiplies alone then read.
            _ = try stream.run(advancing: [layer.state]) { encoder in
                try step(encoder, max(rows, guesses))
                try step(encoder, max(rows, guesses))
            }
            var layerTimes: [(pending: Int, timed: TimedRuns)] = []
            for pending in [0, guesses] {
                let timed = try TimedRuns.measure { repeats in
                    try stream.run(advancing: [layer.state]) { encoder in
                        for _ in 0..<repeats {
                            layer.state.assumePending(pending)
                            try step(encoder, rows)
                        }
                    }
                }
                layerTimes.append((pending, timed))
            }
            // All eight in turn, so that no matrix is still in the chip's cache when its turn comes again.
            let multiplies = try TimedRuns.measure { repeats in
                try stream.run { encoder in
                    for _ in 0..<repeats { try layer.encodeMultiplies(encoder, rows: rows) }
                }
            }
            let path = chosen.map(\.rawValue) ?? "\(layer.workspace.fastestPath(rows: rows).rawValue) (chosen)"
            for (pending, timed) in layerTimes {
                print(String(format: "rows %3d, %d pending, path %@: layer %.3f ms wall (GPU %.3f), "
                             + "multiplies %.3f ms (GPU %.3f), rest %.3f ms (GPU %.3f)%@",
                             rows, pending, path, timed.wall.medianMs, timed.gpu.medianMs,
                             multiplies.wall.medianMs, multiplies.gpu.medianMs,
                             timed.wall.medianMs - multiplies.wall.medianMs, timed.gpu.medianMs - multiplies.gpu.medianMs,
                             timed.noisy || multiplies.noisy ? " NOISY" : ""))
                print(timed.jsonLine(piece: "deltanet-layer, \(pending) pending", rows: rows, depth: 0))
            }
            print(multiplies.jsonLine(piece: "deltanet-layer multiplies", rows: rows, depth: 0))
        }
    }

    /// Writes the step's input, and puts the state where that step started from.
    private static func fill(_ input: any MTLBuffer, layer: DeltaNetLayer, rows: Int, captures: URL?) throws {
        let count = rows * layer.workspace.width
        let numbers = input.contents().bindMemory(to: Float.self, capacity: count)
        layer.state.reset()
        guard let captures else {
            var random = SystemRandomNumberGenerator()
            for i in 0..<count { numbers[i] = Float.random(in: -1...1, using: &random) }
            return
        }
        func read(_ name: String) throws -> [Float] {
            try Data(contentsOf: captures.appendingPathComponent(name)).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        // The smallest case with rows enough; any other count takes its first rows.
        let folder = rows == 1 ? "c1" : (rows <= 5 ? "c5" : "c512")
        let values = try read("\(folder)/0.input.f32")
        guard values.count >= count else { throw ProofFailure("\(folder) has too few rows") }
        for i in 0..<count { numbers[i] = values[i] }
        if folder != "c512" {  // c512 starts from an empty state.
            layer.state.load(recurrent: try read("\(folder)/0.state_recurrent.f32"),
                             history: try read("\(folder)/0.state_conv.f32"))
        }
    }
}
