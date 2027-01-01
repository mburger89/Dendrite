import DendriteQwen
import DendriteSpeed
import Testing
@testable import dendrite_check

struct SpeedOptionsTests {
    /// Several parts in one process, so that one load serves them.
    @Test func speedTakesAListOfParts() throws {
        #expect(try speedParts("write") == [.write])
        #expect(try speedParts("write,read-512,read-8000") == [.write, .read512, .read8000])
        #expect(try speedParts("write-2000,write-6000") == [.write2000, .write6000])
        for wrong in ["", "write,", "reading"] {
            #expect(throws: CheckError.self, "\(wrong)") { _ = try speedParts(wrong) }
        }
    }

    /// The session is Dendrite's own: there is nothing of llama.cpp's to time beside it.
    @Test func thereIsNoSessionPartOfLlamaCpps() {
        #expect(throws: CheckError.self) { _ = try speedParts("write,session-6000") }
    }

    /// llama.cpp's methods on a followed reply without a model: what it copies depends on the text alone.
    @Test func itsCopyingCanBeCountedWithoutAModel() throws {
        let text: [Int32] = Array(100..<160)
        let rounds = try dryRounds(prompt: text, given: text, copies: CopyingMethod("simple:8:16").source())
        #expect(rounds.map(\.guesses).max() == 16)
        #expect(rounds.reduce(0) { $0 + $1.kept } > 30)
    }
}
