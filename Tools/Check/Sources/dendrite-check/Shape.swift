import DendriteSpeed
import Foundation

/// The architectures whose files open here. All but `qwen35` have one kind of layer and no delta-net.
enum Architecture: String, CaseIterable {
    case qwen35, llama, mistral3, qwen2, qwen3

    /// The chat format of the tried file of this architecture.
    var chatFormat: ChatFormat {
        switch self {
        case .qwen35: .qwen35
        case .llama: .llama31
        case .mistral3: .mistral
        case .qwen2: .qwen25
        case .qwen3: .qwen3
        }
    }
}

/// The sizes that differ between the files, read from a file's header or from a loaded model. What is the same in all of
/// them is a constant here or beside its use.
struct ModelShape: Equatable {
    static let deltaKeyHeads = 16
    static let deltaHeadSize = 128

    let architecture: Architecture
    /// The entries of the file's vocabulary.
    let vocabulary: Int
    let width: Int
    /// The layers of the model itself; the guessing (MTP) layer behind them is not counted.
    let layers: Int
    /// Attention's query heads.
    let queryHeads: Int
    /// Attention's key and value heads, and the values in one head.
    let kvHeads, headWidth: Int
    /// The delta-net's value heads; 0 where there is no delta-net.
    let valueHeads: Int
    let guessingLayers: Int
    /// The file's `general.file_type`.
    let fileType: Int

    /// `value` looks up a whole number of the file's metadata; nil when the file does not have it.
    init(architecture name: String, vocabulary: Int, _ value: (String) -> Int?) throws {
        let architecture = try require(Architecture(rawValue: name), "the architecture \(name) is not one of "
            + Architecture.allCases.map(\.rawValue).joined(separator: ", "))
        func number(_ key: String) throws -> Int {
            try require(value(key), "the model has no \(key)")
        }
        self.architecture = architecture
        self.vocabulary = vocabulary
        width = try number("\(name).embedding_length")
        queryHeads = try number("\(name).attention.head_count")
        guard width > 0, queryHeads > 0 else { throw CheckError("the model's sizes are not usable") }
        let hasDeltaNet = architecture == .qwen35
        // The 3.5 files have 4 key heads of 256, whatever their header says.
        kvHeads = hasDeltaNet ? 4 : try number("\(name).attention.head_count_kv")
        headWidth = hasDeltaNet ? 256 : value("\(name).attention.key_length") ?? width / queryHeads
        valueHeads = hasDeltaNet ? try number("qwen35.ssm.time_step_rank") : 0
        fileType = try number("general.file_type")
        guessingLayers = value("\(name).nextn_predict_layers") ?? 0
        layers = try number("\(name).block_count") - guessingLayers
        guard kvHeads > 0, headWidth > 0, !hasDeltaNet || valueHeads > 0, layers > 3, guessingLayers >= 0 else {
            throw CheckError("the model's sizes are not usable")
        }
    }

    init(path: String) throws {
        try self.init(file: ModelFile(path))
    }

    init(file: ModelFile) throws {
        try self.init(architecture: try require(file.optionalString("general.architecture"), "the model has no general.architecture"),
                      vocabulary: file.count("tokenizer.ggml.tokens"), file.optionalUint)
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
    static let shortNames = ["27b-iq4", "27b-q4", "9b-q8", "9b-q8-mtp", "4b-q4",
                             "devstral-q4", "llama8b-q4", "qwen3-8b-q4", "coder7b-q4"]

    /// What committed files and records call the model, so that no path or file name gets into them; "unknown" for a file
    /// that is none of those tried.
    var shortName: String {
        // general.file_type: 7 is Q8_0, 15 is Q4_K_M, 30 is IQ4_XS.
        switch (architecture, width, fileType, guessingLayers > 0) {
        case (.qwen35, 5120, 30, true): "27b-iq4"
        case (.qwen35, 5120, 15, true): "27b-q4"
        case (.qwen35, 4096, 7, false): "9b-q8"
        case (.qwen35, 4096, 7, true): "9b-q8-mtp"
        case (.qwen35, 2560, 15, false): "4b-q4"
        // The widths of two of these are the same, so the layers tell the files apart too.
        case (.mistral3, 5120, 15, false) where layers == 40: "devstral-q4"
        case (.llama, 4096, 15, false) where layers == 32: "llama8b-q4"
        case (.qwen3, 4096, 15, false) where layers == 36: "qwen3-8b-q4"
        case (.qwen2, 3584, 15, false) where layers == 28: "coder7b-q4"
        default: "unknown"
        }
    }
}

/// Commands written for the Qwen3.5 and 3.8 layers or their guessing layer.
let deltaNetCommands: Set = ["time", "baseline", "rounds", "accept", "guesses", "quick-write",
                             "quick-states", "quick-sim", "quick-eval"]

func requireDeltaNet(_ shape: ModelShape, for command: String) throws {
    guard shape.architecture == .qwen35 else {
        throw CheckError("\(command) needs the delta-net of a Qwen3.5 or 3.8 file; this file is \(shape.shortName) "
            + "(\(shape.architecture.rawValue)), which has none")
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
    try requireStudyShape(ModelShape(file: file), outputType: file.typeName("output.weight"))
}

/// What the folder `reference`'s texts, ids and prompts were made for: the Qwen3.5 and 3.8 files.
private let referenceArchitecture = Architecture.qwen35
private let referenceVocabulary = 248_320

/// An input of the reference commands in `directory`, or, when the folder holds no texts of its own, the one of the folder
/// `reference` beside it. Another architecture or vocabulary gives other ids, so such a model takes nothing from there.
func fixtureInput(_ name: String, in directory: URL, for shape: ModelShape) throws -> URL {
    let own = directory.appendingPathComponent(name)
    if FileManager.default.fileExists(atPath: own.path) { return own }
    guard shape.architecture == referenceArchitecture, shape.vocabulary == referenceVocabulary else {
        throw CheckError("\(directory.lastPathComponent) has no \(name), and that of `reference` was made for another "
            + "model: \(shape.shortName) is a \(shape.architecture.rawValue) file with \(shape.vocabulary) tokens")
    }
    return directory.standardizedFileURL.deletingLastPathComponent().appendingPathComponent("reference").appendingPathComponent(name)
}
