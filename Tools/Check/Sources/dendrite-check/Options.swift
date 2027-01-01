import Foundation

/// What `dendrite-check` takes. `checkOptions` reads the commands' options out of it, so the two stay in step.
let checkUsage = """
    usage: dendrite-check capture --model M --out DIR [--rows 1]
           dendrite-check capture --model M --out DIR --long Tests/Fixtures/reference-long-<name> [--from 8000] [--to 8300]
           dendrite-check time --model M --piece {deltanet|attention|mtp|output|matmul:<tensor>} --rows N [--depth D]
                               [--replay K] [--captures DIR] [--runs R]
           dendrite-check baseline --model M [--runs R]
           dendrite-check rounds --model M --rows 1,4,... [--snapshots 4] [--extra yes] [--runs R]
           dendrite-check speed --model M --part {write|check|read-512|read-2000|read-8000|pause|steady}[,...] [--turn N]
                               [--rest SECONDS] [--quick yes]
           dendrite-check guess-texts --model M --out FILE --mode greedy|sampled [--quick yes]
           dendrite-check guess-speed --model M --texts FILE --arm guess|plain|four|copy --mode greedy|sampled [--turn N]
                               [--prompts 0,1,...] [--quick yes] [--rest SECONDS]
                               with --arm copy: --texts Tests/Fixtures/reference-<name>/copy-replies.json
                               --copy simple|map-k|map-k4v|mod[:MATCH:MOST...] [--copy-prompts Tests/Fixtures/copy-prompts.json]
           dendrite-check copy-check --model M --prompts Tests/Fixtures/copy-prompts.json [--names "rename,fix a bug"]
                               [--copy simple,map-k,map-k4v,mod] [--limit 900]
           dendrite-check copy-rounds --replies copy-replies.json,... --settings simple:12:24,... [--prompts 8,9,10,11]
                               [--copy-prompts Tests/Fixtures/copy-prompts.json]
           dendrite-check count-list --model M --dirs D1,D2 --size N --out FILE
           dendrite-check accept --model M --prompts 0,1,... --out DIR [--limit 320] [--sizes 65536,...] [--list name=FILE]
           dendrite-check tokenize --model M --file texts.json --out tokens.json
           dendrite-check reference-tokens --model M --dir Tests/Fixtures/reference [--long TOKENS]
           dendrite-check reference --model M --dir Tests/Fixtures/reference --parts 512,1,greedy [--texts data] [--context TOKENS] [--names code]
           dendrite-check long-piece --model M --dir Tests/Fixtures/reference-long-<name> --state DIR [--to N] [--seconds 230]
           dendrite-check largest --model M --dir Tests/Fixtures/reference-<name> [--trace FILE]
           dendrite-check copy-reference --model M --dir Tests/Fixtures/reference-<name> --prompts Tests/Fixtures/copy-prompts.json
                               [--names "rename,fix a bug"]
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

/// The options that are on or off: they are given as `yes`, or left away.
private let switches: Set = ["quick", "extra", "fresh", "forced"]

/// Refuses what a command does not read, before anything is loaded: a mistyped option would leave the run with another
/// setting than was asked for, and say nothing. `arguments` begins with the command; an unknown one is left to the caller.
func checkOptions(_ arguments: [String]) throws {
    guard let command = arguments.first else { return }
    let taken = Set(checkUsage.components(separatedBy: "dendrite-check ").dropFirst()
        .filter { $0.prefix { $0 != " " } == command }
        .flatMap { $0.split { !($0.isLetter || $0.isNumber || $0 == "-") } }
        .filter { $0.hasPrefix("--") }
        .map(String.init))
    guard !taken.isEmpty else { return }
    var rest = arguments.dropFirst()
    while let name = rest.popFirst() {
        guard taken.contains(name) else { throw CheckError("\(command) takes no '\(name)'") }
        guard let value = rest.popFirst() else { throw CheckError("\(name) needs a value") }
        if switches.contains(String(name.dropFirst(2))), value != "yes" {
            throw CheckError("\(name) takes yes, not '\(value)': leave it out for no")
        }
    }
}
