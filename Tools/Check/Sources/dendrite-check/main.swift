import DendriteSpeed
import Foundation

private func option(_ name: String) -> String? {
    let arguments = CommandLine.arguments
    guard let i = arguments.firstIndex(of: "--\(name)"), i + 1 < arguments.count else { return nil }
    return arguments[i + 1]
}

private func required(_ name: String) throws -> String {
    try require(option(name), "missing --\(name)\n\(checkUsage)")
}

private func integer(_ name: String, default value: Int) throws -> Int {
    guard let text = option(name) else { return value }
    return try require(Int(text), "--\(name) takes a number")
}

do {
    try checkOptions(Array(CommandLine.arguments.dropFirst()))
    let command = CommandLine.arguments.dropFirst().first
    // Before anything is loaded.
    if let command, deltaNetCommands.contains(command) { try requireDeltaNet(ModelShape(path: required("model")), for: command) }
    switch command {
    case "capture":
        if let folder = option("long") {
            try captureLongPositions(modelPath: required("model"), directory: URL(fileURLWithPath: folder),
                                     out: URL(fileURLWithPath: required("out")), from: integer("from", default: 8000),
                                     to: integer("to", default: 8300))
        } else if try rowsOption(CommandLine.arguments) == nil {
            guard try ModelShape(path: required("model")).architecture == .qwen35 else {
                throw CheckError("the files with one kind of layer are captured with --rows 1 only")
            }
            try capture(modelPath: required("model"), out: URL(fileURLWithPath: required("out")))
        } else {
            try captureSingleRows(modelPath: required("model"), out: URL(fileURLWithPath: required("out")))
        }
    case "time":
        // Several pieces and sizes can be asked for at once, so one load of the weights serves them.
        let file = try ModelFile(required("model"))
        let metal = try Metal()
        let depth = try integer("depth", default: 0)
        for name in try required("piece").split(separator: ",") {
            for rows in try required("rows").split(separator: ",") {
                let rows = try require(Int(rows), "--rows takes numbers")
                let piece = try Piece(String(name), rows: rows, depth: depth, replay: option("replay").flatMap(Int.init), file: file, metal: metal,
                                      captures: option("captures").map { URL(fileURLWithPath: $0) })
                print(try piece.time(runs: integer("runs", default: 9)).json)
                fflush(stdout)
            }
        }
    case "baseline":
        try watched("the baseline", limit: 200) { try baseline(modelPath: required("model"), runs: integer("runs", default: 9)) }
    case "rounds":
        let rows = try required("rows").split(separator: ",").map { try require(Int($0), "--rows takes numbers") }
        try rounds(modelPath: required("model"), rowCounts: rows, snapshots: integer("snapshots", default: 4),
                   extra: option("extra") != nil, runs: integer("runs", default: 9))
    case "accept":
        let chosen = try required("prompts").split(separator: ",").map { try require(Int($0), "--prompts takes numbers") }
        let sizes = try (option("sizes") ?? "").split(separator: ",").map { try require(Int($0), "--sizes takes numbers") }
        let files = try (option("list") ?? "").split(separator: ",").map { pair in
            let parts = pair.split(separator: "=", maxSplits: 1).map(String.init)
            guard parts.count == 2 else { throw CheckError("--list takes name=FILE") }
            return (parts[0], URL(fileURLWithPath: parts[1]))
        }
        try accept(modelPath: required("model"), indices: chosen, limit: integer("limit", default: 320),
                   out: URL(fileURLWithPath: required("out")), sizes: sizes, files: files)
    case "reference-tokens":
        try referenceTokens(modelPath: required("model"), directory: URL(fileURLWithPath: required("dir")),
                            long: option("long") == nil ? nil : integer("long", default: 0))
    case "reference":
        try reference(modelPath: required("model"), directory: URL(fileURLWithPath: required("dir")),
                      parts: required("parts").split(separator: ",").map(String.init), texts: option("texts"),
                      context: option("context") == nil ? nil : integer("context", default: 0),
                      greedyNames: option("names")?.split(separator: ",").map(String.init))
    case "long-piece":
        try readLongPiece(modelPath: required("model"), directory: URL(fileURLWithPath: required("dir")),
                          state: URL(fileURLWithPath: required("state")),
                          to: option("to") == nil ? nil : integer("to", default: 0),
                          seconds: Double(integer("seconds", default: 230)))
    case "guesses":
        try guesses(modelPath: required("model"), directory: URL(fileURLWithPath: option("dir") ?? "Tests/Fixtures/reference"),
                    out: URL(fileURLWithPath: required("out")),
                    rows: rowsOption(CommandLine.arguments))
    case "quick-write":
        let seeds = try (option("seeds") ?? "").split(separator: ",").map { try require(UInt32($0), "--seeds takes numbers") }
        try quickWrite(modelPath: required("model"), out: URL(fileURLWithPath: required("out")), limit: integer("limit", default: 220),
                       fresh: option("fresh") != nil, seeds: seeds)
    case "quick-states":
        try quickStates(modelPath: required("model"), reference: option("dir").map { URL(fileURLWithPath: $0) },
                        out: URL(fileURLWithPath: required("out")), referencePositions: integer("positions", default: 250),
                        forced: option("forced") != nil)
    case "quick-sim":
        try quickSim(modelPath: required("model"), out: URL(fileURLWithPath: required("out")))
    case "quick-eval":
        try quickEval(modelPath: required("model"), out: URL(fileURLWithPath: required("out")), round: integer("round", default: 1))
    case "format-fixture":
        try formatFixture(out: URL(fileURLWithPath: required("out")))
    case "largest":
        try largestInputs(modelPath: required("model"), directory: URL(fileURLWithPath: required("dir")),
                          trace: option("trace").map { URL(fileURLWithPath: $0) })
    case "copy-reference":
        try copyReference(modelPath: required("model"), directory: URL(fileURLWithPath: required("dir")),
                          prompts: URL(fileURLWithPath: required("prompts")),
                          names: option("names")?.split(separator: ",").map(String.init))
    case "reference-summary":
        try referenceSummary(directory: URL(fileURLWithPath: required("dir")))
    case "speed":
        try speed(modelPath: required("model"), parts: speedParts(required("part")),
                  turn: integer("turn", default: 1), quick: option("quick") != nil,
                  rest: require(Double(option("rest") ?? "5"), "--rest takes seconds"))
    case "guess-texts":
        try requireGPULock()
        try guessTexts(modelPath: required("model"), out: URL(fileURLWithPath: required("out")),
                       mode: require(ReplyMode(rawValue: required("mode")), "--mode takes greedy or sampled"),
                       quick: option("quick") != nil)
    case "guess-speed":
        try guessSpeed(modelPath: required("model"), texts: required("texts"),
                       arm: require(GuessArm(rawValue: required("arm")), "--arm takes guess, plain, four or copy"),
                       mode: require(ReplyMode(rawValue: required("mode")), "--mode takes greedy or sampled"),
                       turn: integer("turn", default: 1), quick: option("quick") != nil,
                       prompts: option("prompts")?.split(separator: ",").map {
                           try require(Int($0), "--prompts takes numbers")
                       }, copying: option("copy").map { try CopyingMethod($0) },
                       copyPrompts: option("copy-prompts") ?? "Tests/Fixtures/copy-prompts.json",
                       rest: option("rest").map { try require(Double($0), "--rest takes seconds") })
    case "copy-rounds":
        try copyRounds(replies: required("replies").split(separator: ",").map(String.init),
                       methods: required("settings").split(separator: ",").map(String.init),
                       prompts: (option("prompts") ?? "8,9,10,11").split(separator: ",").map {
                           try require(Int($0), "--prompts takes numbers")
                       }, copyPrompts: option("copy-prompts") ?? "Tests/Fixtures/copy-prompts.json")
    case "copy-check":
        let methods = try (option("copy") ?? "simple,map-k,map-k4v,mod").split(separator: ",").map {
            try CopyingMethod(String($0))
        }
        try copyCheck(modelPath: required("model"), prompts: URL(fileURLWithPath: required("prompts")),
                      names: option("names")?.split(separator: ",").map(String.init), methods: methods,
                      limit: integer("limit", default: 900))
    case "count-list":
        try countList(modelPath: required("model"), directories: required("dirs").split(separator: ",").map { URL(fileURLWithPath: String($0)) },
                      size: integer("size", default: 32768), out: URL(fileURLWithPath: required("out")))
    case "name":
        // For the scripts' records, which may not name a path or a file.
        print(try ModelShape(path: required("model")).shortName)
    case "tokenize":
        try tokenize(modelPath: required("model"), file: URL(fileURLWithPath: required("file")),
                     out: URL(fileURLWithPath: required("out")))
    case "acceptance":
        var costs: Costs?
        if let checks = option("checks") {
            costs = try Costs(checks: checks.split(separator: ",").map { try require(Double($0), "--checks takes numbers") },
                              guess: require(Double(required("guess")), "--guess takes a number"),
                              output: require(Double(required("output")), "--output takes a number"), vocabulary: 248_320)
            if let reading = option("reading") {
                costs?.reading = try require(Double(reading), "--reading takes a number")
            }
        }
        var sizes: [String: Int] = [:]
        for pair in (option("sizes") ?? "").split(separator: ",") {
            let parts = pair.split(separator: "=")
            guard parts.count == 2, let size = Int(parts[1]) else { throw CheckError("--sizes takes name=N") }
            sizes[String(parts[0])] = size
        }
        try summarizeAcceptance(URL(fileURLWithPath: required("file")), sizes: sizes, costs: costs)
    default:
        throw CheckError(checkUsage)
    }
} catch {
    fputs("\(error)\n", stderr)
    exit(1)
}
