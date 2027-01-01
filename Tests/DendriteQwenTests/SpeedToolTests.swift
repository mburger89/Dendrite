import Dendrite
import DendriteGGUF
import DendriteMetal
import DendriteModel
import DendriteSpeed
import DendriteTestSupport
import Foundation
import Testing
@testable import dendrite_proof

/// What the speed measurements add to the commands.
struct SpeedToolTests {
    /// Its process holds one model, the session's: beside another part a second would be opened.
    @Test func theSessionPartHasAProcessOfItsOwn() throws {
        #expect(try Speed.parts("write,write-2000,write-6000") == [.write, .write2000, .write6000])
        #expect(try Speed.parts("session-6000") == [.session6000])
        #expect(throws: ProofFailure.self) { _ = try Speed.parts("write-6000,session-6000") }
        #expect(throws: ProofFailure.self) { _ = try Speed.parts("write,") }
        // What runs without being asked for is as before.
        #expect(try Speed.parts(nil) == [.write, .check, .read512, .read2000, .read8000, .pause])
    }

    /// The session is given the prompt as two calls, reads all but its last token untimed, and writes the whole limit
    /// though the model's own pick may be an end token.
    @Test(.enabled(if: (try? GPU())?.hasAccelerators == true))
    func aSessionWritesTheLimitAndTimesEveryToken() throws {
        let url = try TinyLlama(.llama).withVocabulary().write()
        defer { try? FileManager.default.removeItem(at: url) }
        let session = try MetalEngine().open(url, DendriteOptions(contextTokens: 400, guesses: false)) { _ in true }
        defer { session.close() }
        let writer = SessionWriter(session)
        let prompt = (0..<70).map { Int32(($0 * 7919 + 3) % 251) }
        let first = try writer.write(after: prompt, limit: 20)
        #expect(first.written.count == 20 && first.stepMs.count == 19 && first.stepMs.allSatisfy { $0 > 0 })
        #expect(first.writeSeconds > 0 && first.callMs >= first.writeSeconds * 1000)
        // The sequence is the prompt, then the written tokens: the whole prompt was read, once.
        #expect(session.tokens == prompt + first.written)
        // Again from the start, as after a noisy run.
        #expect(try writer.write(after: prompt, limit: 20).written == first.written)
    }

    @Test func aSettingIsNamedAsItWasAsked() throws {
        for (text, name) in [("off", nil), ("planned", "planned"), ("6,15", "6,15"), ("planned:0:64", "planned:0:64"),
                             ("planned:16:16", "planned:16:16")] as [(String, String?)] {
            #expect(try CopySetting(text).name == name, "\(text)")
        }
        #expect(try CopySetting("off").source() == nil)
        let tried = try CopySetting("planned:0:16")
        let (first, second) = (tried.source(), tried.source())
        #expect(first != nil && first !== second)
        for wrong in ["planned:16", "planned:6:64", "planned:16:32", "planned:a:64", "planned:16:64:1", "planned::64"] {
            let error = #expect(throws: (any Error).self, "\(wrong)") { _ = try CopySetting(wrong) }
            let said = String(describing: error)
            #expect(said.contains("0 or 16") && said.contains("16 or 64"), "\(said)")
        }
    }

    /// The one reading of the names of planned copying.
    @Test func aPlannedNameGivesItsParts() {
        #expect(PlannedSetting("planned") == PlannedSetting("planned:16:64"))
        #expect(PlannedSetting("planned:0:16").map { [$0.near, $0.rows] } == [0, 16])
        for other in ["off", "6,15", "fixed:3:15", "map-k:2:7", "planned:16", "planned:16:64:1", "planned:x:64"] {
            #expect(PlannedSetting(other) == nil, "\(other)")
        }
    }

    /// The arms that guess do not copy, and only greedy replies are followed with copying.
    @Test func aSettingGoesWithTheArmsThatCopy() throws {
        #expect(try GuessSpeed.setting(nil, arm: .copy, mode: .greedy).name == "planned")
        #expect(try GuessSpeed.setting(nil, arm: .plain, mode: .greedy).name == nil)
        #expect(try GuessSpeed.setting("planned:0:64", arm: .plain, mode: .greedy).name == "planned:0:64")
        #expect(throws: ProofFailure.self) { _ = try GuessSpeed.setting("planned:0:64", arm: .guess, mode: .greedy) }
        #expect(throws: ProofFailure.self) { _ = try GuessSpeed.setting(nil, arm: .copy, mode: .sampled) }
    }

    /// Settings whose rounds are the same on every reply take the same time: only one of them is measured, the one the
    /// choice would take among them.
    @Test func ofSettingsWithTheSameRoundsOneIsMeasured() {
        let rounds = ["planned:0:64": [[1, 15]], "planned": [[1, 15]], "planned:0:16": [[1, 15]],
                      "planned:16:16": [[1, 15]], "fixed:3:15": [[1, 16]]]
        #expect(CopyRoundsReport.distinct(rounds) == ["fixed:3:15", "planned:16:16"])
    }

    @Test func theRoundsAreCountedByTheirSize() {
        #expect(CopyRoundsReport.sizes([0, 0, 15, 16, 31, 63]) == "2 of 1 row, 1 of 2-16, 2 of 17-32, 1 of 33-64")
    }

    /// A token reads one row of the word table, nothing of the position table and nothing of a guessing layer.
    @Test func theWeightsATokenReads() {
        let tensors = [("token_embd.weight", 100), ("rope_freqs.weight", 1), ("blk.0.ffn_down.weight", 10),
                       ("blk.1.ffn_down.weight", 20), ("blk.2.ffn_down.weight", 400), ("output.weight", 5),
                       ("output_norm.weight", 2)]
        #expect(WeightBytes.perToken(tensors, layers: 2) == 37)
        // Without an output table the word table scores, and is then read in full.
        #expect(WeightBytes.perToken(tensors.filter { $0.0 != "output.weight" }, layers: 2) == 132)
    }

    /// A Qwen3.5 file counts its guessing layer among its blocks; other files say nothing of one.
    @Test func theGuessingLayerIsNotAmongTheModelsOwn() {
        let file = ["qwen35.block_count": GGUFValue.int(65), "qwen35.nextn_predict_layers": .int(1)]
        #expect(WeightBytes.ownLayers(file, architecture: "qwen35") == 64)
        #expect(WeightBytes.ownLayers(["llama.block_count": .int(32)], architecture: "llama") == 32)
        #expect(WeightBytes.ownLayers([:], architecture: "llama") == nil)
    }
}
