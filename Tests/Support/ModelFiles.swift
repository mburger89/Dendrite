import Foundation

/// The model files whose checks have captures or limits of their own, each told by its size in bytes: a fault in reading
/// a file must not pick a looser limit for it.
public enum ModelFile: Int, CaseIterable, Sendable {
    /// Qwen3.8 27B IQ4_XS, the file the plan is measured on.
    case iq4Of27B = 15_309_039_200
    case q4Of27B = 16_810_705_952
    case q4Of4B = 2_740_937_888
    case q8Of9B = 9_527_502_048
    /// The 9B Q8_0 with its guessing layer.
    case q8Of9BGuessing = 10_739_611_872
    /// The four files of the plain layer: Devstral Small 2 24B, Llama 3.1 8B, Qwen3 8B and Qwen2.5 Coder 7B, all Q4_K_M.
    case q4OfDevstral = 14_334_446_752
    case q4OfLlama8B = 4_920_739_232
    case q4OfQwen3Of8B = 5_027_783_488
    case q4OfCoder7B = 4_683_074_048

    public init?(path: String) {
        let file = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        guard let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize else { return nil }
        self.init(rawValue: size)
    }

    /// The file the run names in `DENDRITE_MODEL`; nil for any other file, which gets no limit of its own.
    public static let named = ProcessInfo.processInfo.environment["DENDRITE_MODEL"].flatMap { ModelFile(path: $0) }

    /// These files are judged by llama.cpp's exact reading, made one token at a time: its kernels for many rows unpack
    /// Q4_K's high-nibble weights in half precision. The IQ4_XS file keeps the captures it was measured with.
    public var isJudgedOneRowAtATime: Bool { self != .iq4Of27B }
}

public struct CapturesNotOneRowAtATime: Error, CustomStringConvertible {
    let folder: String

    public var description: String {
        "\(folder): this model file is judged by captures made one row at a time; make them with "
            + "`dendrite-check capture --rows 1` (Tools/Check/CAPTURES.md)"
    }
}

/// Refuses the captured case in `folder` where `file` needs llama.cpp's reading of one token at a time and the case is
/// not one.
public func requireFittingCaptures(_ folder: URL, for file: ModelFile? = .named) throws {
    guard file?.isJudgedOneRowAtATime == true else { return }
    struct Index: Decodable { let atOnce: Int? }
    let index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: folder.appendingPathComponent("index.json")))
    guard index.atOnce == 1 else { throw CapturesNotOneRowAtATime(folder: folder.lastPathComponent) }
}

/// The relative errors that differ between files. The defaults hold for the 27B IQ4_XS file and every file not named
/// here; the other figures were measured on 25 December against captures made one row at a time, and each limit is that
/// figure rounded up, with a little room, so that anything that moves our arithmetic clearly further off still fails.
public struct Limits: Sendable {
    /// Layer 3's output at 1 and 5 rows against llama.cpp.
    public private(set) var shortLayerThreeOutput: Float = 1e-5
    /// The cases whose forced multiply paths, steps and output, are held to `widenedPaths` in place of 1e-3.
    private var widenedCases: Set<String> = []
    private var widenedPaths: Float = 1e-3
    /// The delta-net layer's 512-row step against our own float arithmetic.
    public private(set) var deltaNetPrompt: Float = 1e-3
    /// The guessing layer's normed output at 512 rows against our own float path.
    public private(set) var guessingHeadNorm: Float = 1e-3

    /// A forced multiply path against the float one in the captured case `name`.
    public func otherPaths(_ name: String) -> Float { widenedCases.contains(name) ? widenedPaths : 1e-3 }

    public init(_ file: ModelFile?) {
        switch file {
        case .iq4Of27B, nil, .q4OfDevstral, .q4OfLlama8B, .q4OfQwen3Of8B, .q4OfCoder7B:
            break
        case .q4Of4B:
            // 2.56e-5 at worst: llama.cpp rounds the query to half before attention and we keep float. With the query
            // rounded the same way the three short cases fall below 1e-5.
            shortLayerThreeOutput = 3e-5
            // 1.127e-3 at worst (`norm_gated`): the delta-net's half inputs are 3 to 6e-4 from float, and its output
            // 1.1e-3.
            deltaNetPrompt = 1.2e-3
        case .q4Of27B:
            // 1.28e-3 at worst (layer 64's `gated`): our half queries, keys and values, grown by the softmax and the sum
            // over 512 rows, then carried through the rest of the layer.
            widenedCases = ["c512"]
            widenedPaths = 1.3e-3
        case .q8Of9B:
            // 1.64e-5 at worst: the query rounding, as on the 4B.
            shortLayerThreeOutput = 2e-5
            // 1.495e-3 at worst (layer 3's `ffn_out` at 512 rows, 1.05e-3 after 5 kept rows): the half products, as on
            // the 27B.
            widenedCases = ["c512", "r5"]
            widenedPaths = 1.6e-3
            // 1.077e-3 at worst (`ffn_out`): the half products of the feed-forward block on top of what `attn_out`
            // brings in.
            deltaNetPrompt = 1.2e-3
        case .q8Of9BGuessing:
            // 1.53e-5 at worst: the query rounding.
            shortLayerThreeOutput = 2e-5
            // 1.32e-3 at worst (layer 3's `ffn_out`): the half products.
            widenedCases = ["c512"]
            widenedPaths = 1.4e-3
            // 1.064e-3 at worst, as on the 9B without its guessing layer.
            deltaNetPrompt = 1.2e-3
            // 1.017e-3 at worst: the guessing layer's own half products add up to it.
            guessingHeadNorm = 1.1e-3
        }
    }

    /// Those of the file the run names.
    public static let named = Limits(.named)
}
