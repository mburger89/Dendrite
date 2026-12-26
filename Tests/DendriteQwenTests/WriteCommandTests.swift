import Testing
@testable import dendrite_proof

struct WriteCommandTests {
    @Test func guessTakesNoAutoOrACountUpToSeven() throws {
        #expect(try Write.guessing("no") == .off)
        #expect(try Write.guessing("auto") == .planned)
        #expect(try Write.guessing("1") == .fixed(1))
        #expect(try Write.guessing("7") == .fixed(7))
        for text in ["0", "8", "yes", "+2", "07", ""] {
            #expect(throws: ProofFailure.self) { try Write.guessing(text) }
        }
    }

    @Test func headTakesFullOrQuick() throws {
        #expect(try Write.head([]) == .quick)
        #expect(try Write.head(["--head", "full"]) == .full)
        #expect(try Write.head(["--head", "quick"]) == .quick)
        #expect(throws: ProofFailure.self) { try Write.head(["--head", "half"]) }
    }

    /// A model whose output table the quick head cannot reduce is asked for quick and scores with the full one: no
    /// command may call that quick.
    @Test func theNameIsOfTheHeadTheModelUses() throws {
        #expect(try Write.headName(asked: .quick, used: .quick) == "quick")
        #expect(try Write.headName(asked: .full, used: .full) == "full")
        #expect(try Write.headName(asked: .quick, used: .full) == "full")
        #expect(try Write.headName(asked: nil, used: nil) == nil)
        #expect(try Write.headName(asked: .quick, used: .quick, comparing: true) == "quick")
        #expect(throws: ProofFailure.self) { try Write.headName(asked: .quick, used: .full, comparing: true) }
    }

    @Test func guessTimeHeadTakesFullQuickOrBoth() throws {
        #expect(try GuessTime.heads([]) == [.quick])
        #expect(try GuessTime.heads(["--head", "full"]) == [.full])
        #expect(try GuessTime.heads(["--head", "both"]) == [.full, .quick])
        let refusal = #expect(throws: ProofFailure.self) { try GuessTime.heads(["--head", "bot"]) }
        #expect(refusal?.description == "--head takes full, quick or both, not 'bot'")
    }
}
