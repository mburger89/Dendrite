import Foundation
import Testing
@testable import DendriteModel

private func settings(temperature: Float = 1, topK: Int = 0, topP: Float = 1, minP: Float = 0,
                      seed: UInt64 = 1) -> SamplerSettings {
    SamplerSettings(temperature: temperature, topK: topK, topP: topP, minP: minP, seed: seed)
}

private func kept(_ scores: [Float], _ settings: SamplerSettings) throws -> Set<Int32> {
    let sampler = try Sampler(settings)
    return try scores.withUnsafeBufferPointer { Set(try sampler.kept($0).map(\.token)) }
}

private func picks(_ scores: [Float], _ settings: SamplerSettings, count: Int) throws -> [Int32] {
    var sampler = try Sampler(settings)
    return try (0..<count).map { _ in try scores.withUnsafeBufferPointer { try sampler.pick($0) } }
}

/// Scores whose probabilities are 0.07, 0.5, 0.03, 0.15 and 0.25: in order, tokens 1, 4, 3, 0, 2.
private let five: [Float] = [0.07, 0.5, 0.03, 0.15, 0.25].map { Float(log($0)) + 3 }

struct SamplerTests {
    @Test func temperatureZeroIsTheTopPick() throws {
        let cold = settings(temperature: 0, topK: 3, topP: 0.9, minP: 0.1)
        #expect(try picks(five, cold, count: 20) == Array(repeating: 1, count: 20))
    }

    @Test func topKKeepsTheBest() throws {
        #expect(try kept(five, settings(topK: 2)) == [1, 4])
        #expect(try kept(five, settings(topK: 99)) == [0, 1, 2, 3, 4])
    }

    /// 0.5 + 0.25 is short of 0.8, so the token that crosses it stays.
    @Test func topPKeepsUpToTheOneThatCrosses() throws {
        #expect(try kept(five, settings(topP: 0.8)) == [1, 4, 3])
        #expect(try kept(five, settings(topP: 0)) == [1])
    }

    /// A fifth of the best probability is 0.1.
    @Test func minPKeepsThoseNearTheBest() throws {
        #expect(try kept(five, settings(minP: 0.2)) == [1, 4, 3])
        #expect(try kept(five, settings(minP: 2)) == [1])
    }

    /// The three best are 0.556, 0.278 and 0.167 among themselves, so 0.8 is reached by two of them; over the whole
    /// vocabulary it would take three.
    @Test func topPCountsAmongWhatTopKLeft() throws {
        #expect(try kept(five, settings(topK: 3, topP: 0.8)) == [1, 4])
    }

    /// The sets are cut before the temperature, so a high one does not widen them.
    @Test func temperatureComesLast() throws {
        #expect(try kept(five, settings(temperature: 50, topP: 0.8, minP: 0.2)) == [1, 4, 3])
    }

    /// Against sorting everything, on many scores with ties, with the best ones in all places.
    @Test func matchesASortedVocabulary() throws {
        var random: UInt64 = 5
        let scores: [Float] = (0..<20_000).map { _ in
            random = random &* 6364136223846793005 &+ 1442695040888963407
            return Float(random >> 52) / 256  // 0 to 16, 4096 values
        }
        let order = scores.indices.sorted { (scores[$1], $0) < (scores[$0], $1) }
        func expected(topK: Int, topP: Double, minP: Double) -> Set<Int32> {
            let first = topK > 0 ? Array(order.prefix(topK)) : order
            let weights = first.map { exp(Double(scores[$0] - scores[order[0]])) }
            let total = weights.reduce(0, +)
            var sum = 0.0, result: Set<Int32> = []
            for (token, weight) in zip(first, weights) {
                if weight < minP { break }
                result.insert(Int32(token))
                sum += weight
                if topP < 1, sum >= topP * total { break }
            }
            return result
        }
        for (topK, topP, minP) in [(40, 1, 0), (0, 0.5, 0), (0, 1, 0.3), (0, 0.9, 0.05), (500, 0.7, 0.01)] {
            let ours = try kept(scores, settings(topK: topK, topP: Float(topP), minP: Float(minP)))
            #expect(ours == expected(topK: topK, topP: Double(Float(topP)), minP: Double(Float(minP))),
                    "top-k \(topK), top-p \(topP), min-p \(minP)")
        }
    }

    @Test func aSeedRepeatsItsPicks() throws {
        let one = try picks(five, settings(seed: 7), count: 64)
        #expect(try picks(five, settings(seed: 7), count: 64) == one)
        #expect(try picks(five, settings(seed: 8), count: 64) != one)
    }

    /// At temperature 0.5 the probabilities are squared: of 0.5 and 0.25, four to one.
    @Test func picksFollowTheProbabilitiesAtTheTemperature() throws {
        let drawn = try picks(five, settings(temperature: 0.5, topK: 2), count: 10_000)
        let share = Double(drawn.count { $0 == 1 }) / 10_000
        #expect(abs(share - 0.8) < 0.02, "\(share)")
        #expect(Set(drawn) == [1, 4])
    }

    @Test func scoresThatAreNoNumberAreAnError() throws {
        for bad in [Float.nan, .infinity] {
            for chosen in [settings(temperature: 0), settings(), settings(topK: 2)] {
                #expect(throws: SamplerError.self) { try picks([1, 2, 0, bad], chosen, count: 1) }
            }
        }
        #expect(throws: SamplerError.self) { try picks([-.infinity, -.infinity], settings(), count: 1) }
        #expect(try picks([-.infinity, 2, -.infinity], settings(topP: 0.9), count: 4) == [1, 1, 1, 1])
    }

    @Test func refusesSettingsThatMakeNoSense() {
        for bad in [settings(temperature: -1), settings(temperature: .nan), settings(topP: .nan), settings(minP: .nan)] {
            #expect(throws: SamplerError.self) { try Sampler(bad) }
        }
    }

    /// exp(1000) is infinite, so the chances must be counted from the best score.
    @Test func largeScoresDoNotOverflow() throws {
        let high = five.map { $0 + 1000 }
        for topK in [0, 3] {
            #expect(try kept(high, settings(topK: topK, topP: 0.7, minP: 0.2)) == [1, 4])
            let drawn = try picks(high, settings(temperature: 0.5, topK: topK, topP: 0.7), count: 10_000)
            let share = Double(drawn.count { $0 == 1 }) / 10_000
            #expect(abs(share - 0.8) < 0.02, "top-k \(topK): \(share)")
        }
    }

    /// Seen from outside as the order: with top-k on, the tokens are sorted best first.
    @Test func topKOfTheWholeVocabularyIsOff() throws {
        for topK in [5, 99] {
            let sampler = try Sampler(settings(topK: topK))
            let tokens = try five.withUnsafeBufferPointer { try sampler.kept($0).map(\.token) }
            #expect(tokens == [0, 1, 2, 3, 4], "top-k \(topK)")
        }
    }

    @Test func withoutTopKNoRoomIsReservedForTheWholeVocabulary() throws {
        let scores: [Float] = [10] + Array(repeating: 0, count: 19_999)
        let sampler = try Sampler(settings(minP: 0.5))
        let list = try scores.withUnsafeBufferPointer { try sampler.kept($0) }
        #expect(list.map(\.token) == [0])
        #expect(list.capacity < 1000, "\(list.capacity)")
    }

    @Test func settingsAreCheckedWithoutASampler() {
        for bad in [settings(temperature: -1), settings(temperature: .infinity), settings(topP: .nan)] {
            #expect(throws: SamplerError.badSettings) { try bad.validate() }
        }
        #expect(throws: Never.self) { try settings(temperature: 0).validate() }
        #expect(SamplerError.badSettings.description.contains("finite"))
    }
}
