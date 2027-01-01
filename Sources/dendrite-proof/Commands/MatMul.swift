import DendriteGGUF
import DendriteMetal
import DendriteOps
import DendriteQwen
import Foundation
import Metal

/// Times one weight matrix, or all matrices of the proof's layers, on one path.
enum MatMulCommand: ProofCommand {
    static let name = "matmul"
    static let usage = """
    matmul --tensor NAME | --all   [--rows N] [--path row|acceleratorFew|accelerator] [--copies MB] [--mapped]
           [--simdgroups 3,8,...] [--model PATH (default: $DENDRITE_MODEL)]
      --mapped multiplies by the file's mapping, one copy only, so it cannot be given with --copies. A matrix that fits
      the chip's cache is then timed from the cache, not from memory.
      --simdgroups times the row path with each of these splits of a row in turn, in place of the table's; a split
      named twice is timed twice. --all is for Qwen3.5 files, --tensor for any.
    """

    static let valueOptions: Set<String> = ["--tensor", "--rows", "--path", "--copies", "--model", "--simdgroups"]
    static let flags: Set<String> = ["--all", "--mapped"]

    static func run(_ arguments: [String]) throws {
        if arguments.contains("--mapped") && arguments.contains("--copies") {
            throw ProofFailure("--mapped uses the file's one copy of a matrix: leave out --copies")
        }
        guard let path = try option("model", in: arguments) ?? ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("no model: give --model or set DENDRITE_MODEL")
        }
        let file = try GGUFFile(url: URL(fileURLWithPath: path))
        if try option("tensor", in: arguments) == nil || arguments.contains("--all") { try requireQwen35(file, for: name) }
        let rows = try option("rows", in: arguments).map { try number($0, "--rows") } ?? 1
        let chosen = try option("path", in: arguments).map {
            guard let path = MatMulPath(rawValue: $0) else { throw ProofFailure("--path takes row, acceleratorFew or accelerator") }
            return path
        }
        let megabytes = try option("copies", in: arguments).map { try number($0, "--copies") } ?? 256
        let gpu = try GPU()
        let splits: [Int?] = try option("simdgroups", in: arguments)?.split(separator: ",").map {
            try number(String($0), "--simdgroups")
        } ?? [nil]
        if splits != [nil], chosen != .row { throw ProofFailure("--simdgroups goes with --path row") }
        let matmuls = try splits.map { try MatMul(gpu: gpu, rowSimdgroups: $0) }
        let stream = try CommandStream(gpu: gpu)

        let names: [String]
        if arguments.contains("--all") {
            names = try proofMatrices(file)
        } else if let one = try option("tensor", in: arguments) {
            names = [one]
        } else {
            throw ProofFailure("give --tensor NAME or --all")
        }

        for name in names {
            try autoreleasepool {
                let info = try file.tensor(name)
                // Repeats take turns on separate copies, so that the chip's cache cannot serve the weights.
                let mapped = arguments.contains("--mapped")
                let copies = mapped ? 1 : max(1, (megabytes * 1_000_000 + info.byteCount - 1) / info.byteCount)
                let weights = try (0..<copies).map { _ in
                    try WeightMatrix(gpu: gpu, file: file, name: name, storage: mapped ? .mapped : .copied)
                }
                let w = weights[0]
                let input = try gpu.buffer(bytes: rows * w.inputs * 4)
                let x = input.contents().bindMemory(to: Float.self, capacity: rows * w.inputs)
                var random = SystemRandomNumberGenerator()
                for i in 0..<rows * w.inputs { x[i] = Float.random(in: -1...1, using: &random) }
                let output = try gpu.buffer(bytes: rows * w.outputs * 4)

                for (split, matmul) in zip(splits, matmuls) {
                    var next = 0
                    let timed = try TimedRuns.measure { repeats in
                        try stream.run { e in
                            for _ in 0..<repeats {
                                try matmul.encode(e, weights[next % copies], input: input, inputOffset: 0, output: output,
                                                  outputOffset: 0, rows: rows, path: chosen)
                                next += 1
                            }
                        }
                    }
                    let shared = try split.map { _ in ",\"simdgroups\":\(try matmul.rowSplit(w))" } ?? ""
                    let line = timed.jsonLine(piece: "matmul:\(name)", rows: rows, depth: 0)
                    let used = (chosen ?? matmul.fastestPath(rows: rows)).rawValue
                    // Bytes per millisecond over a million is GB/s.
                    let wall = Double(w.byteCount) / timed.wall.medianMs / 1e6
                    let device = Double(w.byteCount) / timed.gpu.medianMs / 1e6
                    print(line.dropLast() + shared + ",\"path\":\"\(used)\",\"copies\":\(copies),\"weightBytes\":\(w.byteCount),"
                          + String(format: "\"gbPerS\":%.1f,\"gpuGbPerS\":%.1f}", wall, device))
                }
            }
        }
    }

    /// Every matrix but the Float32 ones of the first delta-net layer, the first attention layer, the guessing (MTP)
    /// layer where the file has one, and the output table.
    static func proofMatrices(_ file: GGUFFile) throws -> [String] {
        let model = try QwenConfiguration(file: file)
        // The guessing layer comes after the model's own, so its index is their number.
        let prefixes = [0, model.attentionInterval - 1, model.layers].map { "blk.\($0)." }
        let names = file.tensors.values.filter { info in
            info.shape.count == 2 && [.bf16, .q8_0, .q4_K, .q5_K, .q6_K, .iq4_XS].contains(info.type)
                && (prefixes.contains { info.name.hasPrefix($0) } || info.name == model.outputTensor)
        }.map(\.name).sorted()
        guard !names.isEmpty else { throw ProofFailure("--all found no matrix to time in this file") }
        return names
    }

    private static func number(_ text: String, _ flag: String) throws -> Int {
        guard let value = Int(text), value > 0 else { throw ProofFailure("\(flag) takes a positive number") }
        return value
    }
}
