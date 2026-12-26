import DendriteSpeed
import Foundation

private let usage = """
    usage: dendrite-check capture --model M --out DIR [--rows 1]
           dendrite-check time --model M --piece {deltanet|attention|mtp|output|matmul:<tensor>} --rows N [--depth D]
                               [--replay K] [--captures DIR] [--runs R]
           dendrite-check baseline --model M [--runs R]
           dendrite-check rounds --model M --rows 1,4,... [--snapshots 4] [--extra yes] [--runs R]
           dendrite-check speed --model M --part {write|check|read-512|read-2000|read-8000|pause|steady} [--turn N]
                               [--rest SECONDS] [--quick yes]
           dendrite-check guess-texts --model M --out FILE --mode greedy|sampled [--quick yes]
           dendrite-check guess-speed --model M --texts FILE --arm guess|plain|four --mode greedy|sampled [--turn N]
                               [--prompts 0,1,...] [--quick yes]
           dendrite-check count-list --model M --dirs D1,D2 --size N --out FILE
           dendrite-check accept --model M --prompts 0,1,... --out DIR [--limit 320] [--sizes 65536,...] [--list name=FILE]
           dendrite-check tokenize --model M --file texts.json --out tokens.json
           dendrite-check reference-tokens --model M --dir Tests/Fixtures/reference [--long TOKENS]
           dendrite-check reference --model M --dir Tests/Fixtures/reference --parts 512,1,greedy [--texts data]
           dendrite-check quick-write --model M --out DIR [--limit 220] [--fresh yes] [--seeds 1,2]
           dendrite-check quick-states --model M [--dir Tests/Fixtures/reference] --out DIR [--positions 250] [--forced yes]
           dendrite-check quick-sim --model M --out DIR
           dendrite-check quick-eval --model M --out DIR [--round 1|2|3]
           dendrite-check format-fixture --out Tests/Fixtures/formats.json
           dendrite-check reference-summary --dir Tests/Fixtures/reference
           dendrite-check guesses --model M --out FILE [--dir Tests/Fixtures/reference] [--rows 1]
           dendrite-check name --model M
           dendrite-check acceptance --file RESULTS [--checks ms1,ms2,... --guess ms --output ms [--reading ms] --sizes name=N,...]
    """

private func option(_ name: String) -> String? {
    let arguments = CommandLine.arguments
    guard let i = arguments.firstIndex(of: "--\(name)"), i + 1 < arguments.count else { return nil }
    return arguments[i + 1]
}

private func required(_ name: String) throws -> String {
    try require(option(name), "missing --\(name)\n\(usage)")
}

private func integer(_ name: String, default value: Int) throws -> Int {
    guard let text = option(name) else { return value }
    return try require(Int(text), "--\(name) takes a number")
}

do {
    switch CommandLine.arguments.dropFirst().first {
    case "capture":
        if try rowsOption(CommandLine.arguments) == nil {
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
                      parts: required("parts").split(separator: ",").map(String.init), texts: option("texts"))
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
    case "reference-summary":
        try referenceSummary(directory: URL(fileURLWithPath: required("dir")))
    case "speed":
        try speed(modelPath: required("model"), part: require(SpeedPart(rawValue: required("part")), "no such --part"),
                  turn: integer("turn", default: 1), quick: option("quick") != nil,
                  rest: require(Double(option("rest") ?? "5"), "--rest takes seconds"))
    case "guess-texts":
        try requireGPULock()
        try guessTexts(modelPath: required("model"), out: URL(fileURLWithPath: required("out")),
                       mode: require(ReplyMode(rawValue: required("mode")), "--mode takes greedy or sampled"),
                       quick: option("quick") != nil)
    case "guess-speed":
        try guessSpeed(modelPath: required("model"), texts: required("texts"),
                       arm: require(GuessArm(rawValue: required("arm")), "--arm takes guess, plain or four"),
                       mode: require(ReplyMode(rawValue: required("mode")), "--mode takes greedy or sampled"),
                       turn: integer("turn", default: 1), quick: option("quick") != nil,
                       prompts: option("prompts")?.split(separator: ",").map {
                           try require(Int($0), "--prompts takes numbers")
                       })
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
        throw CheckError(usage)
    }
} catch {
    fputs("\(error)\n", stderr)
    exit(1)
}
