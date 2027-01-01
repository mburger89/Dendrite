import DendriteMetal
@testable import DendriteOps
import Foundation
import Testing

@Suite struct PositionTableTests {
    static let settings = [ReferenceSettings.devstral, ReferenceSettings.llama, ReferenceSettings.qwen,
                           PositionReference(base: 1e8)]

    @Test(arguments: settings)
    func equalsTheCPUCodeBitForBit(reference: PositionReference) throws {
        let gpu = try GPU()
        let table = try PositionTable(gpu: gpu, shape: .plain32, base: reference.base, arithmetic: .llamaSteps,
                                      maxTokens: 20_001, stretch: reference.stretch)
        var differing = 0
        for position in 0...20_000 {
            let ours = table.turns(position)
            for (pair, turn) in reference.turns(position).enumerated()
            where ours[pair].x.bitPattern != turn.cos.bitPattern || ours[pair].y.bitPattern != turn.sin.bitPattern {
                differing += 1
            }
        }
        #expect(differing == 0)
    }

    /// The angles asked of the exact way, worked out here once more, all in `Double`.
    private static func exactTurns(_ reference: PositionReference, position: Int) -> [(cos: Double, sin: Double)] {
        let base = Double(reference.base), rotated = Double(reference.rotated)
        return (0..<reference.rotated / 2).map { pair in
            var angle = Double(position) * exp(-Double(2 * pair) / rotated * log(base))
            var magnitude = 1.0
            switch reference.stretch {
            case .none:
                break
            case .factors(let factors):
                angle /= Double(factors[pair])
            case .yarn(let factor, let original, let betaFast, let betaSlow, let logMultiplier):
                func corner(_ beta: Float) -> Double {
                    rotated * log(Double(original) / (Double(beta) * 2 * Double.pi)) / (2 * log(base))
                }
                let low = max(0, corner(betaFast).rounded(.down))
                let high = min(rotated - 1, corner(betaSlow).rounded(.up))
                let unstretched = 1 - min(1, max(0, (Double(pair) - low) / max(0.001, high - low)))
                angle = angle / Double(factor) * (1 - unstretched) + angle * unstretched
                let whole = log(Double(factor))
                func mscale(_ x: Double) -> Double { 0.1 * x * whole + 1 }
                // llama.cpp's two further factors, one over the other, cancel.
                magnitude = logMultiplier != 0 ? mscale(1) / mscale(Double(logMultiplier)) : mscale(1)
            }
            return (cos(angle) * magnitude, sin(angle) * magnitude)
        }
    }

    /// The three stretches; YaRN also without a log multiplier, where its factor on the values is not 1.
    static let exactSettings = [
        PositionReference(base: 5e5), PositionReference(base: 1e6), PositionReference(base: 1e8),
        ReferenceSettings.llama, ReferenceSettings.devstral,
        PositionReference(base: 1e8, stretch: .yarn(factor: 48, original: 8192, betaFast: 32, betaSlow: 1,
                                                    logMultiplier: 0)),
    ]

    @Test(arguments: exactSettings)
    func theExactWayEqualsDouble(reference: PositionReference) throws {
        let gpu = try GPU()
        let table = try PositionTable(gpu: gpu, shape: .plain32, base: reference.base, arithmetic: .exact,
                                      maxTokens: 20_001, stretch: reference.stretch)
        var worst = 0.0
        for position in 0...20_000 {
            let ours = table.turns(position)
            for (pair, turn) in Self.exactTurns(reference, position: position).enumerated() {
                worst = max(worst, abs(Double(ours[pair].x) - turn.cos), abs(Double(ours[pair].y) - turn.sin))
            }
        }
        #expect(worst <= 1e-6)
    }

    @Test(arguments: [Float(5e5), 1e6, 1e8])
    func isCloseToDoubleAngles(base: Float) throws {
        let gpu = try GPU()
        let table = try PositionTable(gpu: gpu, shape: .plain32, base: base, arithmetic: .exact, maxTokens: 20_001)
        var worst = 0.0
        for position in 0...20_000 {
            let ours = table.turns(position)
            for pair in 0..<64 {
                let angle = Double(position) * pow(Double(base), -2 * Double(pair) / 128)
                worst = max(worst, abs(Double(ours[pair].x) - cos(angle)), abs(Double(ours[pair].y) - sin(angle)))
            }
        }
        print("positions, base \(base): worst \(worst) from Double")
        #expect(worst < 2e-3)
    }

    /// Qwen3.5's table is what it was before there was a `PositionTable`.
    @Test func qwensTableIsUnchanged() throws {
        let gpu = try GPU()
        let table = try PositionTable(gpu: gpu, shape: .qwen27B, base: 1e7, arithmetic: .llamaSteps, maxTokens: 9000)
        let step = powf(1e7, -2 / Float(64))
        var differing = 0
        for position in 0..<9000 {
            let ours = table.turns(position)
            #expect(ours.count == 32)
            var theta = Float(position)
            for i in 0..<32 {
                if ours[i] != SIMD2(cosf(theta), sinf(theta)) { differing += 1 }
                theta *= step
            }
        }
        #expect(differing == 0)
    }

    @Test func devstralsStretchedPairs() {
        let corners = PositionTable.correctionPairs(rotated: 128, base: 1e8, original: 8192, betaFast: 32, betaSlow: 1)
        #expect(corners.low == 12 && corners.high == 25)
    }

    /// Pairs 0 to 12 turn as without YaRN, pairs from 25 on 48 times slower.
    @Test func devstralsTurns() throws {
        let gpu = try GPU()
        let reference = ReferenceSettings.devstral
        let stretched = try PositionTable(gpu: gpu, shape: .plain32, base: 1e8, arithmetic: .exact, maxTokens: 101,
                                          stretch: reference.stretch)
        let plain = try PositionTable(gpu: gpu, shape: .plain32, base: 1e8, arithmetic: .exact, maxTokens: 101)
        for pair in 0..<64 {
            let ours = stretched.turns(100)[pair]
            let angle = atan2(Double(ours.y), Double(ours.x))
            let unstretched = 100 * pow(1e8, -2 * Double(pair) / 128)
            if pair <= 12 {
                #expect(abs(ours.x - plain.turns(100)[pair].x) < 1e-6 && abs(ours.y - plain.turns(100)[pair].y) < 1e-6,
                        "pair \(pair)")
            } else if pair >= 25 {
                #expect(abs(angle - unstretched / 48) < 1e-5 + unstretched * 1e-5, "pair \(pair)")
            }
            #expect(abs(Double(ours.x * ours.x + ours.y * ours.y) - 1) < 1e-5, "YaRN's factor on the values is 1")
        }
    }

    @Test func theQueryScaleGoesUpInSteps() throws {
        let gpu = try GPU()
        let table = try PositionTable(gpu: gpu, shape: .plain32, base: 1e8, arithmetic: .exact, maxTokens: 16_385,
                                      queryScale: ReferenceSettings.devstralScale)
        #expect(table.scale(0) == 1 && table.scale(8191) == 1)
        #expect(abs(table.scale(8192) - 1.0693) < 5e-5 && abs(table.scale(16_383) - 1.0693) < 5e-5)
        #expect(abs(table.scale(16_384) - 1.1099) < 5e-5)
    }
}
