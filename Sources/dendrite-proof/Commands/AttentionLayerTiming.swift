import DendriteGGUF
import DendriteMetal
import DendriteOps
import DendriteQwen
import Foundation
import Metal

/// A whole attention layer with the model's weights, the piece `dendrite-check time --piece attention` times for
/// llama.cpp, or the attention step alone on made-up queries, which needs no model and takes any tried shape. Repeats take turns between two
/// caches, so that no weights or cache stay warm in the chip's cache. Several row counts and depths run in one go,
/// one line of JSON each.
enum AttentionLayerTiming: ProofCommand {
    static let name = "attention-layer"
    static let usage = """
        attention-layer [--piece layer|step] [--rows N,N] [--depth D,D] [--layers 3,7] [--path row|acceleratorFew|accelerator]
          [--shape HEADS/KVHEADS/WIDTH] [--rows-per-block N] [--keys-per-step N] [--min-keys N] [--threads N]
          [--accelerator-from ROWS]
          (layer: weights from $DENDRITE_MODEL)
        """
    static let valueOptions: Set<String> = ["--piece", "--rows", "--depth", "--layers", "--path", "--shape",
                                            "--rows-per-block", "--keys-per-step", "--min-keys", "--threads",
                                            "--accelerator-from"]
    static let flags: Set<String> = []

    static func run(_ arguments: [String]) throws {
        func list(_ name: String, _ standard: String) throws -> [Int] {
            try (option(name, in: arguments) ?? standard).split(separator: ",").map {
                guard let value = Int($0) else { throw ProofFailure("--\(name) takes numbers") }
                return value
            }
        }
        let rows = try list("rows", "5"), depths = try list("depth", "512")
        let capacity = (depths.max() ?? 0) + (rows.max() ?? 1)
        let piece = try option("piece", in: arguments) ?? "layer"
        if piece == "layer", try option("shape", in: arguments) != nil {
            throw ProofFailure("--shape goes with --piece step; a layer has the shape of its model file")
        }
        let gpu = try GPU()
        switch piece {
        case "step": try step(gpu, arguments, rows: rows, depths: depths, capacity: capacity)
        case "layer": try layer(gpu, arguments, rows: rows, depths: depths, capacity: capacity,
                                indexes: list("layers", "3,7"))
        default: throw ProofFailure("--piece takes layer or step")
        }
    }

    private static func fillHalves(_ buffer: any MTLBuffer) {
        let halves = buffer.contents().bindMemory(to: Float16.self, capacity: buffer.length / 2)
        for i in 0..<buffer.length / 2 { halves[i] = Float16(Float.random(in: -1...1)) }
    }

    private static func floatsBuffer(_ gpu: GPU, bytes: Int, scale: Float) throws -> any MTLBuffer {
        let buffer = try gpu.buffer(bytes: bytes)
        let values = buffer.contents().bindMemory(to: Float.self, capacity: bytes / 4)
        for i in 0..<bytes / 4 { values[i] = Float.random(in: -scale...scale) }
        return buffer
    }

    private static func tuning(_ arguments: [String], for shape: AttentionShape) throws -> AttentionTuning {
        var tuning = shape.defaultTuning
        func number(_ name: String) throws -> Int? {
            try option(name, in: arguments).map {
                guard let value = Int($0), value > 0 else { throw ProofFailure("--\(name) takes a number above 0") }
                return value
            }
        }
        if let value = try number("rows-per-block") { tuning.rowsPerBlock = value }
        if let value = try number("keys-per-step") { tuning.keysPerStep = value }
        if let value = try number("min-keys") { tuning.minKeysPerChunk = value }
        if let value = try number("threads") { tuning.threads = value }
        if let value = try number("accelerator-from") { tuning.acceleratorFromRows = value }
        return tuning
    }

    /// The first tried shape of these sizes; of the two with 32 heads over 8 the one with neighbouring pairs, whose
    /// attention step is the other's.
    private static func shape(_ arguments: [String]) throws -> AttentionShape {
        let wanted = try option("shape", in: arguments) ?? "24/4/256"
        guard let shape = AttentionShape.tried.first(where: {
            "\($0.queryHeads)/\($0.kvHeads)/\($0.headWidth)" == wanted
        }) else { throw ProofFailure("--shape takes heads/key heads/width of a tried shape") }
        return shape
    }

    private static func step(_ gpu: GPU, _ arguments: [String], rows: [Int], depths: [Int], capacity: Int) throws {
        let shape = try shape(arguments)
        let tuning = try tuning(arguments, for: shape)
        let most = rows.max() ?? 1
        let gatedWidth = shape.queryHeads * shape.headWidth
        let attention = try Attention(gpu: gpu, shape: shape, maxRows: most, tuning: tuning)
        let caches = try (0..<2).map { _ in
            let cache = try KVCache(gpu: gpu, shape: shape, maxTokens: capacity)
            fillHalves(cache.keyBuffer)
            fillHalves(cache.valueBuffer)
            return cache
        }
        let queries = try floatsBuffer(gpu, bytes: Attention.queryBytes(rows: most, shape: shape), scale: 3)
        let gates = shape.hasGate ? try floatsBuffer(gpu, bytes: most * 2 * gatedWidth * 4, scale: 3) : nil
        let output = try gpu.buffer(bytes: most * gatedWidth * 4)
        let stream = try CommandStream(gpu: gpu)
        var next = 0
        for count in rows {
            for depth in depths {
                let timed = try TimedRuns.measure { repeats in
                    try stream.run { e in
                        for _ in 0..<repeats {
                            next += 1
                            attention.encode(e, queries: queries, qg: gates, cache: caches[next % caches.count],
                                             output: output, rows: count, position: depth)
                        }
                    }
                }
                print(timed.jsonLine(piece: "attention-step", rows: count, depth: depth).dropLast()
                    + ",\"shape\":\"\(shape.queryHeads)/\(shape.kvHeads)/\(shape.headWidth)\""
                    + ",\"rowsPerBlock\":\(tuning.rowsPerBlock),\"keysPerStep\":\(tuning.keysPerStep)"
                    + ",\"minKeys\":\(tuning.minKeysPerChunk),\"threads\":\(tuning.threads)"
                    + ",\"acceleratorFromRows\":\(tuning.acceleratorFromRows)}")
                fflush(stdout)
            }
        }
    }

    private static func layer(_ gpu: GPU, _ arguments: [String], rows: [Int], depths: [Int], capacity: Int,
                              indexes: [Int]) throws {
        guard let path = ProcessInfo.processInfo.environment["DENDRITE_MODEL"] else {
            throw ProofFailure("DENDRITE_MODEL does not name the model file")
        }
        let chosen = try option("path", in: arguments).map {
            guard let path = MatMulPath(rawValue: $0) else { throw ProofFailure("--path takes row, acceleratorFew or accelerator") }
            return path
        }
        let file = try GGUFFile(url: URL(filePath: path))
        try requireQwen35(file, for: name)
        let most = rows.max() ?? 1
        let configuration = try QwenConfiguration(file: file)
        let tuning = try tuning(arguments, for: configuration.heads.attention)
        let workspace = try AttentionWorkspace(gpu: gpu, heads: configuration.heads, width: configuration.width,
                                               feedForwardWidth: configuration.feedForwardWidth, maxTokens: capacity,
                                               maxRows: most, tuning: tuning)
        let layers = try indexes.map { index in
            let layer = try AttentionLayer(workspace: workspace, file: file, index: index)
            fillHalves(layer.cache.keyBuffer)
            fillHalves(layer.cache.valueBuffer)
            layer.matmulPath = chosen
            return layer
        }
        guard let first = layers.first else { throw ProofFailure("no layers") }
        let input = try floatsBuffer(gpu, bytes: most * first.width * 4, scale: 1)
        let output = try gpu.buffer(bytes: most * first.width * 4)
        let stream = try CommandStream(gpu: gpu)
        var next = 0
        for count in rows {
            for depth in depths {
                for layer in layers {
                    layer.rewind(to: 0)
                    layer.assumeStored(depth)
                }
                let timed = try TimedRuns.measure { repeats in
                    try stream.run { e in
                        for _ in 0..<repeats {
                            let layer = layers[next % layers.count]
                            next += 1
                            try layer.encode(e, input: input, output: output, rows: count, position: depth)
                        }
                    }
                }
                let used = (chosen ?? workspace.fastestPath(rows: count)).rawValue
                print(timed.jsonLine(piece: name, rows: count, depth: depth).dropLast() + ",\"path\":\"\(used)\",\"acceleratorFromRows\":\(tuning.acceleratorFromRows)}")
                fflush(stdout)
            }
        }
    }
}
