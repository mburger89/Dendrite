import Foundation

/// The sizes that differ between the Qwen3.5 and 3.8 files, read from a file's header or from a loaded model. What is the
/// same in all of them is a constant here or beside its use.
struct ModelShape: Equatable {
    static let deltaKeyHeads = 16
    static let deltaHeadSize = 128

    let width: Int
    /// The layers of the model itself; the guessing (MTP) layer behind them is not counted.
    let layers: Int
    /// Attention's query heads.
    let queryHeads: Int
    /// The delta-net's value heads.
    let valueHeads: Int
    let guessingLayers: Int
    /// The file's `general.file_type`.
    let fileType: Int

    /// `value` looks up a whole number of the file's metadata; nil when the file does not have it.
    init(_ value: (String) -> Int?) throws {
        func number(_ key: String) throws -> Int {
            try require(value(key), "the model has no \(key)")
        }
        width = try number("qwen35.embedding_length")
        queryHeads = try number("qwen35.attention.head_count")
        valueHeads = try number("qwen35.ssm.time_step_rank")
        fileType = try number("general.file_type")
        guessingLayers = value("qwen35.nextn_predict_layers") ?? 0
        layers = try number("qwen35.block_count") - guessingLayers
        guard width > 0, queryHeads > 0, valueHeads > 0, layers > 3, guessingLayers >= 0 else {
            throw CheckError("the model's sizes are not usable")
        }
    }

    init(path: String) throws {
        let file = try ModelFile(path)
        try self.init(file.optionalUint)
    }

    /// The guessing layer's index, which is the number of layers without it; nil when the file has none.
    var guessingLayer: Int? { guessingLayers > 0 ? layers : nil }

    /// The width of all value heads together.
    var valueWidth: Int { valueHeads * Self.deltaHeadSize }

    /// q and k of the key heads, then v: what `attn_qkv` gives and the convolution runs over.
    var channels: Int { 2 * Self.deltaKeyHeads * Self.deltaHeadSize + valueWidth }

    /// Whether to set up guessing: as the file has it when nothing is asked, and an error when it is asked for and the file
    /// cannot.
    func guesses(asked: Bool?) throws -> Bool {
        if asked == true { _ = try requiredGuessingLayer() }
        return asked ?? (guessingLayer != nil)
    }

    func requiredGuessingLayer() throws -> Int {
        try require(guessingLayer, "this file has no guessing (MTP) layer, so it cannot be asked to guess")
    }

    /// The files that have been tried.
    static let shortNames = ["27b-iq4", "27b-q4", "9b-q8", "9b-q8-mtp", "4b-q4"]

    /// What committed files and records call the model, so that no path or file name gets into them; "unknown" for a file
    /// that is none of those tried.
    var shortName: String {
        // general.file_type: 7 is Q8_0, 15 is Q4_K_M, 30 is IQ4_XS.
        switch (width, fileType, guessingLayers > 0) {
        case (5120, 30, true): "27b-iq4"
        case (5120, 15, true): "27b-q4"
        case (4096, 7, false): "9b-q8"
        case (4096, 7, true): "9b-q8-mtp"
        case (2560, 15, false): "4b-q4"
        default: "unknown"
        }
    }
}

/// The study tools for the quick head were written for the 27B's layer and its table, and measure nothing on another.
func requireStudyShape(_ shape: ModelShape, outputType: String?) throws {
    guard shape.width == 5120, shape.layers == 64, shape.guessingLayer != nil, outputType == "Q6_K" else {
        throw CheckError("this study tool is for the 27B only (width 5120, a guessing layer and a Q6_K output table); "
            + "this file is \(shape.shortName) with width \(shape.width) and an output table of \(outputType ?? "no type of its own")")
    }
}

func requireStudyFile(_ path: String) throws {
    let file = try ModelFile(path)
    try requireStudyShape(ModelShape(file.optionalUint), outputType: file.typeName("output.weight"))
}

/// An input of the reference commands in `directory`, or, when the folder holds no texts of its own, the one of the folder
/// `reference` beside it.
func fixtureInput(_ name: String, in directory: URL) -> URL {
    let own = directory.appendingPathComponent(name)
    if FileManager.default.fileExists(atPath: own.path) { return own }
    return directory.standardizedFileURL.deletingLastPathComponent().appendingPathComponent("reference").appendingPathComponent(name)
}
