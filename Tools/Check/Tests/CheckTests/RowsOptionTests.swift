import Testing
@testable import dendrite_check

@Suite struct RowsOptionTests {
    @Test func rowsIsOneOrLeftOut() throws {
        #expect(try rowsOption(["capture", "--out", "x"]) == nil)
        #expect(try rowsOption(["capture", "--rows", "1", "--out", "x"]) == 1)
    }

    @Test(arguments: [["capture", "--rows"], ["capture", "--rows", "2"], ["capture", "--rows", "--out", "x"]])
    func anythingElseIsRefused(arguments: [String]) {
        #expect(throws: CheckError.self) { try rowsOption(arguments) }
    }
}
