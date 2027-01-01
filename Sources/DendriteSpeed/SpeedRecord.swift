import Foundation

/// One line of the raw file.
public struct SpeedRecord: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable {
        /// From opening the file to the end of the first step, with the memory held then.
        case load
        /// The memory held after the part's cases.
        case memory
        case write, check, read, pause, steady, session
    }

    public var engine: String
    public var part: SpeedPart
    /// Which turn of the hold, from 1.
    public var turn: Int
    public var kind: Kind
    public var label: String
    public var quick = false
    public var rows: Int?
    public var kept: Int?
    public var tokens: Int?
    /// One value for every timed sample: a step when writing or checking, a whole text when reading.
    public var wallMs: [Double] = []
    /// Ours only: llama.cpp gives no GPU time.
    public var gpuMs: [Double] = []
    /// Ours: copying the scores out. llama.cpp's: picking the tokens, which ours does on the GPU.
    public var extraMs: [Double] = []
    /// Taking the rejected tokens back.
    public var keepMs: [Double] = []
    /// Every step of the reads.
    public var stepWallMs: [Double] = []
    public var stepGpuMs: [Double] = []
    /// The tokens written, to see that both engines wrote the same.
    public var written: [Int32] = []
    public var attempts: Int?
    public var spread: Double?
    public var noisy = false
    public var seconds: Double?
    public var allocatedBytes: Int?
    public var footprintBytes: Int?
    public var thermal: Int?
    /// The thermal state after each run of a reading.
    public var thermals: [Int] = []
    /// Seconds of rest before each timed reading.
    public var rest: Double?
    /// Of the session part: the clock around the writing call. `wallMs` has the time from each token to the next, and
    /// `seconds` the session's own `writeSeconds`.
    public var callMs: Double?

    public init(engine: String, part: SpeedPart, turn: Int, kind: Kind, label: String) {
        (self.engine, self.part, self.turn, self.kind, self.label) = (engine, part, turn, kind, label)
    }

    public var jsonLine: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return String(decoding: (try? encoder.encode(self)) ?? Data(), as: UTF8.self)
    }
}
