import DendriteGGUF
import DendriteMetal
import DendriteOps
import Foundation
import Metal

/// What a guess is scored with.
public enum GuessingHead: Sendable {
    /// The whole output table, as a step scores a token.
    case full
    /// The table at one bit a weight picks candidates, and only their rows are scored (`QuickHead`): much faster, and
    /// now and then it names another token than the full table would. A model whose output table it cannot reduce
    /// uses `full` instead (`QwenModel.guessingHead` says which).
    case quick
}

/// The model's own guessing (MTP) layer, the block behind its last one, and what it holds between steps.
///
///     x = eh_proj · [RMSNorm(embedding of token i) · enorm ; RMSNorm(state of token i - 1) · hnorm]
///     row = RMSNorm(attention layer(x)) · shared_head_norm,  scores of the token after i = output · row
///
/// Which of the scores are worked out depends on the `GuessingHead`.
///
/// The state of a token is the model's row for it after `output_norm`; before the first token it is zeros.
///
/// The layer runs in the model's attention workspace and the model's row buffer, which carry nothing from one command
/// buffer to the next: `follow` uses the attention norm and the raw keys and values, a draft every one of them, as an
/// attention layer does, and the row buffer for the embedding, `eh_proj`'s output and the layer's. So neither may run
/// beside a layer of the model; within a command buffer `follow` comes after all of them.
final class GuessingLayer {
    let layer: AttentionLayer
    private let shared: LayerWorkspace
    private let ehProj: WeightMatrix
    private let embeddingNorm, stateNorm, headNorm: any MTLBuffer
    private let epsilon: Float
    /// [maxRows + 1, width]: the state before the last step's first token, then the state of each of its tokens.
    let states: any MTLBuffer
    /// `eh_proj`'s input, [maxRows, 2 × width]: the embedding's half of a row first.
    let joined: any MTLBuffer
    /// The layer's row of the last guess, which is the state that the next guess is made from.
    let headRow: any MTLBuffer
    /// With the full head, the scores of the last guess. They are the guess's own, so that those of a step stay readable.
    let scores: (any MTLBuffer)?
    /// With the quick head, what scores a guess in place of the output table.
    let quick: QuickHead?
    /// The row of `states` with the state after the last token that stands.
    private var stateRow = 0

    var matrices: [WeightMatrix] { layer.matrices + [ehProj] }

    /// The lengths of the layer's buffers of rows: `states`, `joined` and `headRow`.
    private static func lengths(width: Int, maxRows: Int) -> (states: Int, joined: Int, headRow: Int) {
        let row = width * MemoryLayout<Float>.stride
        return ((maxRows + 1) * row, maxRows * 2 * row, row)
    }

    private static func scoresBytes(vocabulary: Int) -> Int { vocabulary * MemoryLayout<Float>.stride }

    /// What the layer's buffers take: three norms, its attention layer, its rows, and what scores a guess. With
    /// `quick`, that is the quick head over the output table's `width` weights a row.
    static func bytes(configuration: QwenConfiguration, maxTokens: Int, maxRows: Int, quick: Bool) -> Int {
        let width = configuration.width, lengths = lengths(width: width, maxRows: maxRows)
        return 3 * width * MemoryLayout<Float>.stride
            + AttentionLayer.bytes(shape: configuration.heads.attention, width: width, maxTokens: maxTokens)
            + lengths.states + lengths.joined + lengths.headRow
            + (quick ? QuickHead.bytes(tokens: configuration.vocabulary, inputs: width)
                : scoresBytes(vocabulary: configuration.vocabulary))
    }

    init(gpu: GPU, file: GGUFFile, workspace: AttentionWorkspace, configuration: QwenConfiguration,
         mapped: (any MTLBuffer)? = nil, quickOver output: WeightMatrix? = nil) throws {
        let index = configuration.layers, width = configuration.width
        let prefix = "blk.\(index).nextn."
        shared = workspace.shared
        epsilon = configuration.epsilon

        func vector(_ name: String) throws -> any MTLBuffer {
            let info = try file.tensor(prefix + name + ".weight")
            guard info.type == .f32 else { throw QwenError.unsupportedType(tensor: info.name, type: info.type) }
            guard info.shape == [width] else {
                throw QwenError.wrongShape(tensor: info.name, expected: [width], found: info.shape)
            }
            return try file.withBytes(of: info) { try gpu.buffer(copying: $0) }
        }
        ehProj = try WeightMatrix(gpu: gpu, file: file, name: prefix + "eh_proj.weight", mapped: mapped)
        guard ehProj.inputs == 2 * width, ehProj.outputs == width else {
            throw QwenError.wrongShape(tensor: ehProj.name, expected: [2 * width, width],
                                       found: [ehProj.inputs, ehProj.outputs])
        }
        embeddingNorm = try vector("enorm")
        stateNorm = try vector("hnorm")
        headNorm = try vector("shared_head_norm")
        layer = try AttentionLayer(workspace: workspace, file: file, index: index, mapped: mapped)

        let lengths = Self.lengths(width: width, maxRows: shared.maxRows)
        states = try gpu.buffer(bytes: lengths.states)
        joined = try gpu.buffer(bytes: lengths.joined)
        headRow = try gpu.buffer(bytes: lengths.headRow)
        if let output {
            scores = nil
            quick = try QuickHead(gpu: gpu, weights: output)
        } else {
            scores = try gpu.buffer(bytes: Self.scoresBytes(vocabulary: configuration.vocabulary))
            quick = nil
        }
        reset()
    }

    private var rowBytes: Int { shared.width * MemoryLayout<Float>.stride }

    /// Norms rows into one half of `eh_proj`'s input rows. A dispatch a row, as the norm writes rows one after another
    /// and these lie a row apart.
    private func encodeHalf(_ e: any MTLComputeCommandEncoder, _ input: any MTLBuffer, offset: Int = 0,
                            weight: any MTLBuffer, second: Bool, rows: Int) {
        for row in 0..<rows {
            shared.rmsNorm.encode(e, input: input, inputOffset: offset + row * rowBytes, weight: weight,
                                  output: joined, outputOffset: (2 * row + (second ? 1 : 0)) * rowBytes,
                                  rows: 1, width: shared.width, epsilon: epsilon)
        }
    }

    private func encodeInput(_ e: any MTLComputeCommandEncoder, into x: any MTLBuffer, rows: Int) throws {
        try shared.matmul.encode(e, ehProj, input: joined, inputOffset: 0, output: x, outputOffset: 0, rows: rows,
                                 path: nil)
        e.orderAfterEarlierDispatches()
    }

    /// Before a step's commands are made: brings the state after the last token that stands to row 0. The commands of
    /// the step before have finished.
    func beginStep() {
        guard stateRow != 0 else { return }
        states.contents().copyMemory(from: states.contents() + stateRow * rowBytes, byteCount: rowBytes)
        stateRow = 0
    }

    /// The first half of the step's input rows, from the embeddings in `x`: before the layers overwrite them.
    func encodeEmbeddingHalf(_ e: any MTLComputeCommandEncoder, embedded x: any MTLBuffer, rows: Int) {
        encodeHalf(e, x, weight: embeddingNorm, second: false, rows: rows)
    }

    /// Stores the keys and values of the step's tokens, once `states` holds their rows. `x` is free by then.
    func encodeFollow(_ e: any MTLComputeCommandEncoder, x: any MTLBuffer, rows: Int, position: Int) throws {
        // Token i goes with the state of token i - 1, which is row i.
        encodeHalf(e, states, weight: stateNorm, second: true, rows: rows)
        e.orderAfterEarlierDispatches()
        try encodeInput(e, into: x, rows: rows)
        try layer.encodeCache(e, input: x, rows: rows, position: position)
    }

    /// The step has gone through: its last row is the state.
    func stepped(rows: Int) { stateRow = rows }

    /// Keeps `accepted` tokens of the last step, after which the sequence has `position`.
    func keep(_ accepted: Int, position: Int) {
        stateRow = accepted
        layer.rewind(to: position)
    }

    func reset() {
        stateRow = 0
        states.contents().initializeMemory(as: UInt8.self, repeating: 0, count: rowBytes)
        layer.rewind(to: 0)
    }

    /// The state after the last token that stands, a row of the model's width. The GPU must be done.
    func copyState(to bytes: UnsafeMutableRawPointer) {
        bytes.copyMemory(from: states.contents() + stateRow * rowBytes, byteCount: rowBytes)
    }

    /// Takes such a state for `position`, up to which the layer's keys and values are stored.
    func takeState(_ bytes: UnsafeRawPointer, position: Int) {
        states.contents().copyMemory(from: bytes, byteCount: rowBytes)
        stateRow = 0
        layer.assumeStored(position)
    }

    /// `shared_head_norm` of the layer's rows, which the output table scores. It ends ordered.
    func encodeHeadNorm(_ e: any MTLComputeCommandEncoder, input: any MTLBuffer, output: any MTLBuffer, rows: Int) {
        shared.rmsNorm.encode(e, input: input, weight: headNorm, output: output, rows: rows, width: shared.width,
                              epsilon: epsilon)
        e.orderAfterEarlierDispatches()
    }

    /// One guess: the token whose embedding is the first row of `x`, at `position`, with the state after the token
    /// before it, or for a guess after a guess the layer's own row. `guess` reads what comes of it.
    func encodeGuess(_ e: any MTLComputeCommandEncoder, x: any MTLBuffer, position: Int, first: Bool,
                     table: OutputTable) throws {
        encodeHalf(e, x, weight: embeddingNorm, second: false, rows: 1)
        encodeHalf(e, first ? states : headRow, offset: first ? stateRow * rowBytes : 0, weight: stateNorm,
                   second: true, rows: 1)
        e.orderAfterEarlierDispatches()
        try encodeInput(e, into: x, rows: 1)
        try layer.encode(e, input: x, output: x, rows: 1, position: position)
        encodeHeadNorm(e, input: x, output: headRow, rows: 1)
        if let quick {
            try quick.encode(e, state: headRow, offset: 0)
        } else if let scores {
            try table.score(e, normed: headRow, count: 1, into: scores)
        }
    }

    /// The token of the last guess, or nil for scores that are not usable. The GPU must be done.
    func guess(table: OutputTable) -> Int32? {
        let pick: Int32, score: Float
        if let quick {
            (pick, score) = (Int32(quick.pick), quick.pickScore)
        } else if let scores {
            pick = table.topTokens(count: 1)[0]
            score = pick < 0 ? .nan : scores.contents().load(fromByteOffset: Int(pick) * 4, as: Float.self)
        } else {
            return nil
        }
        return pick >= 0 && score.isFinite ? pick : nil
    }
}
