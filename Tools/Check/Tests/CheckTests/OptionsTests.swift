import Testing
@testable import dendrite_check

/// An option that is not read would leave a run with other settings than were asked for. No model needed.
@Suite struct OptionsTests {
    private func refusal(_ line: String) -> String {
        do {
            try checkOptions(line.split(separator: " ").map(String.init))
            return ""
        } catch {
            return "\(error)"
        }
    }

    @Test(arguments: [
        "capture --model m --out d --rows 1", "capture --model m --out d --long t --from 1 --to 2",
        "time --model m --piece mtp --rows 4 --depth 1 --replay 2 --captures d --runs 3",
        "rounds --model m --rows 1,4 --snapshots 4 --extra yes",
        "speed --model m --part write --turn 2 --rest 5 --quick yes",
        "guess-speed --model m --texts f --arm copy --mode greedy --turn 1 --prompts 0 --quick yes --rest 2 "
            + "--copy mod:24:64:48 --copy-prompts p",
        "long-piece --model m --dir d --state s --to 9 --seconds 230",
        "acceptance --file f --checks 1,2 --guess 1 --output 2 --reading 3 --sizes a=1", "name --model m",
        "quick-write --model m --out d --limit 1 --fresh yes --seeds 1,2",
        "quick-states --model m --dir d --out o --positions 1 --forced yes",
    ])
    func whatACommandReadsIsTaken(line: String) {
        #expect(refusal(line) == "")
    }

    @Test func aMistypedOptionIsRefusedByName() {
        #expect(refusal("long-piece --model m --dir d --state s --second 100").contains("--second"))
        // Another command's option is none of this one's.
        #expect(refusal("name --model m --turn 1").contains("--turn"))
        #expect(refusal("speed --model m --part write write").contains("write"))
    }

    @Test(arguments: ["quick", "extra", "fresh", "forced"]) func aSwitchTakesYesOnly(name: String) {
        let command = ["quick": "speed", "extra": "rounds", "fresh": "quick-write", "forced": "quick-states"][name] ?? ""
        #expect(refusal("\(command) --\(name) yes") == "")
        #expect(refusal("\(command) --\(name) no").contains("--\(name)"))
        #expect(refusal("\(command) --\(name)").contains("--\(name)"))
    }
}
