import Foundation
import llama

/// A captured case put together from llama.cpp's steps of one row each (`capture --rows 1`), in the files and shapes of a
/// case taken in one step, so that whatever reads the one reads the other (CAPTURES.md).

struct RowTensor: Equatable {
    var shape: [Int]
    var values: [Float]
}

struct CaseBuilder {
    /// The state as it was before the case's first row; a later row's is that of the rows between.
    private static let fromTheFirst: Set = ["0.state_conv", "0.state_recurrent"]
    /// What llama.cpp replays of rows it holds back. Read one at a time it holds none.
    private static let replayed = ["k", "v", "decay", "beta"]

    private var tensors: [String: RowTensor] = [:]
    private var convolution: [[Float]] = []
    private var rows = 0
    /// What the last row committed.
    private var committed: RowTensor?

    mutating func add(_ row: [String: RowTensor]) throws {
        guard !row.keys.contains(where: { $0.hasPrefix("0.pend_") }) else { throw CheckError("a row replayed an earlier one") }
        if let committed, row["0.state_recurrent"] != committed {
            throw CheckError("a row does not start from the state the one before it left")
        }
        for (name, piece) in row {
            if name == "0.conv_input" {
                // [channels, 3 + 1]: the history of the first row, then every row's own column.
                let columns = piece.shape[1]
                if rows == 0 {
                    convolution = stride(from: 0, to: piece.values.count, by: columns).map {
                        Array(piece.values[$0..<$0 + columns])
                    }
                } else {
                    for channel in convolution.indices { convolution[channel].append(piece.values[channel * columns + columns - 1]) }
                }
            } else if Self.fromTheFirst.contains(name) || name.hasSuffix(".state_k") || name.hasSuffix(".state_v") {
                if rows == 0 { tensors[name] = piece }
            } else if name == "0.state_out" {
                committed = piece
            } else if tensors[name] == nil {
                tensors[name] = piece
            } else {
                guard tensors[name]?.shape.dropFirst() == piece.shape.dropFirst() else {
                    throw CheckError("\(name): the rows' shapes differ")
                }
                tensors[name]?.shape[0] += piece.shape[0]
                tensors[name]?.values += piece.values
            }
        }
        rows += 1
    }

    /// The case. `keepsPending`: the capture it stands for holds these rows back, so it commits the state before them.
    /// `applying`: the case before, whose held-back rows the capture it stands for replays first.
    func finished(keepsPending: Bool, applying held: [String: RowTensor]? = nil) throws -> [String: RowTensor] {
        var out = tensors
        if let first = convolution.first {
            out["0.conv_input"] = RowTensor(shape: [convolution.count, first.count], values: convolution.flatMap { $0 })
        }
        out["0.state_out"] = keepsPending ? tensors["0.state_recurrent"] : committed
        if let held {
            out["0.state_recurrent"] = held["0.state_recurrent"]
            // The commit of the held-back rows: the state this case's first row started from.
            out["0.state_out"] = tensors["0.state_recurrent"]
            for part in Self.replayed {
                guard let piece = held["0.\(part)"] else { throw CheckError("the case before has no \(part)") }
                out["0.pend_\(part)"] = piece
            }
        }
        return out
    }
}

extension CapturedCase {
    /// Every tensor of the case.
    fileprivate func all() throws -> [String: RowTensor] {
        try Dictionary(uniqueKeysWithValues: index.tensors.map { ($0.key, RowTensor(shape: $0.value.shape, values: try values($0.key))) })
    }
}

/// The cases of CAPTURES.md, with llama.cpp taking every token by itself: the same tokens, positions, files and shapes.
/// For weights whose many-row kernels round differently this is the exact reading of them.
///
/// One pass over the 522 tokens does all four cases, since read this way a case's steps before it are the rows before it,
/// and `c1`'s row is the first of `c5`.
func captureSingleRows(modelPath: String, out: URL) throws {
    let shape = try ModelShape(path: modelPath)
    let target = Recorder(isDrafter: false, shape: shape), drafter = Recorder(isDrafter: true, shape: shape)
    let model = try FullModel(path: modelPath, microBatch: 512, hostStates: true, callback: onNode,
                              targetData: Unmanaged.passUnretained(target).toOpaque(),
                              drafterData: Unmanaged.passUnretained(drafter).toOpaque())
    let guessing = shape.guessingLayer
    // The start token, where the vocabulary wants one, is one of the 522.
    let tokens = (model.startToken.map { [$0] } ?? []) + (try model.tokenize(captureText))
    try requireStart(tokens, model.startToken, "the capture text")
    guard tokens.count >= 522 else { throw CheckError("the text has only \(tokens.count) tokens") }
    let scratch = out.appendingPathComponent(".row")
    defer { try? FileManager.default.removeItem(at: scratch) }

    let zeros = [Float](repeating: 0, count: model.width)
    var before = zeros
    /// One token through the model and then the guessing layer, with everything llama.cpp computed for it.
    func row(_ position: Int, scored: Bool) throws -> [String: RowTensor] {
        try? FileManager.default.removeItem(at: scratch)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let logitRows = scored ? [0] : []
        let index = CaseIndex(case: "row", rows: 1, depth: position, tokens: [tokens[position]], positions: [Int32(position)],
                              logitRows: logitRows, tensors: [:], atOnce: 1)
        target.begin(scratch, index)
        try model.decode([tokens[position]], at: position, allLogits: true)
        target.active = false
        try writeScores(model, model.target, "output", rows: 1, logitRows: logitRows, into: target)
        target.trace = []
        try target.end()
        if let guessing {
            let state = try model.hiddenState(row: 0)
            drafter.begin(scratch, target.index)
            try model.draft([tokens[position]], states: [before], at: position)
            drafter.active = false
            try drafter.write("\(guessing).h", [1, model.width], before)
            try writeScores(model, try model.drafter(), "\(guessing)", rows: 1, logitRows: logitRows, into: drafter)
            drafter.trace = []
            try drafter.end()
            before = state
        }
        return try CapturedCase(scratch).all()
    }

    let cases: [(name: String, range: Range<Int>, keepsPending: Bool)] = [
        ("c512", 0..<512, false), ("c5", 512..<517, true), ("c1", 512..<513, false), ("r5", 517..<522, true),
    ]
    var builders = cases.map { _ in CaseBuilder() }
    var committed: RowTensor?
    for position in 0..<522 {
        let inCases = cases.indices.filter { cases[$0].range.contains(position) }
        let rows = cases[inCases[0]].range.count
        let tensors = try row(position, scored: rows <= 16 || (position - 15) % 16 == 0)
        // Each row starts from what the last one left.
        if let committed, tensors["0.state_recurrent"] != committed {
            throw CheckError("position \(position) does not start from the state the one before it left")
        }
        committed = tensors["0.state_out"]
        for i in inCases { try builders[i].add(tensors) }
        if position % 64 == 63 { print("\(position + 1) of 522 rows"); fflush(stdout) }
    }

    var built: [String: [String: RowTensor]] = [:]
    for (i, item) in cases.enumerated() {
        built[item.name] = try builders[i].finished(keepsPending: item.keepsPending,
                                                    applying: replayedCase(item.name, shape.architecture).flatMap { built[$0] })
        let directory = out.appendingPathComponent(item.name)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let count = item.range.count
        var index = CaseIndex(case: item.name, rows: count, depth: item.range.lowerBound, tokens: Array(tokens[item.range]),
                              positions: item.range.map(Int32.init),
                              logitRows: count > 16 ? stride(from: 15, to: count, by: 16).map { $0 } : Array(0..<count),
                              tensors: [:], atOnce: 1)
        for (name, tensor) in built[item.name] ?? [:] {
            try tensor.values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("\(name).f32")) }
            index.tensors[name] = .init(shape: tensor.shape)
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(index).write(to: directory.appendingPathComponent("index.json"))
    }
    let c512 = try CapturedCase(out.appendingPathComponent("c512")), c5 = try CapturedCase(out.appendingPathComponent("c5"))
    for (name, earlier) in [("c512", []), ("c5", [c512]), ("c1", [c512]), ("r5", [c512, c5])] {
        let saved = try CapturedCase(out.appendingPathComponent(name))
        if shape.architecture == .qwen35 {
            try checkState(saved, after: earlier, guessingLayer: guessing)
        } else {
            try requirePlainFiles(saved, layers: plainLayers(shape))
            try requireUnturnedNorms(saved, layers: plainLayers(shape))
            try checkPlainState(saved, after: earlier, layers: plainLayers(shape))
        }
        print("\(name): \(built[name]?.count ?? 0) tensors")
    }
}

/// The case whose held-back rows the capture that `name` stands for replays first: the delta net's `r5` alone.
func replayedCase(_ name: String, _ architecture: Architecture) -> String? {
    name == "r5" && architecture == .qwen35 ? "c5" : nil
}

/// `--rows` takes 1 or is left out, which means many. Given last, without a value, it must not read as left out.
func rowsOption(_ arguments: [String]) throws -> Int? {
    guard let at = arguments.firstIndex(of: "--rows") else { return nil }
    guard at + 1 < arguments.count, arguments[at + 1] == "1" else { throw CheckError("--rows takes 1 here, or nothing") }
    return 1
}
