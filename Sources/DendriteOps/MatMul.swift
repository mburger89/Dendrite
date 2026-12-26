import DendriteGGUF
import DendriteMetal
import Foundation
import Metal

/// The ways of multiplying. The accelerators need different kernels for a few rows (up to 16) and for many. Each lives in its own `MatMul*.swift` with its own kernel file.
public enum MatMulPath: String, CaseIterable, Sendable {
    case row, acceleratorFew, accelerator

    /// Whether this path needs the neural accelerators of an M5 or newer.
    public var needsAccelerators: Bool { self == .accelerator || self == .acceleratorFew }

    var kernelType: any MatMulKernel.Type {
        switch self {
        case .row: MatMulRow.self
        case .acceleratorFew: MatMulAcceleratorFew.self
        case .accelerator: MatMulAccelerator.self
        }
    }
}

public enum MatMulError: Error, Equatable, CustomStringConvertible {
    case needsNewerChip
    case unsupportedType(TensorType)
    case notAMatrix(String)
    /// The row count, an offset or a buffer's length does not fit the matrix.
    case badArguments(String)
    /// This GPU spreads a tensor over its threads in another way than the few-row kernel is written for.
    case unexpectedLayout

    public var description: String {
        switch self {
        case .needsNewerChip: "the accelerator path needs an M5 or newer"
        case .unsupportedType(let type): "cannot multiply by weights of type \(type)"
        case .notAMatrix(let name): "\(name) is not a matrix"
        case .badArguments(let why): "bad arguments to a multiply: \(why)"
        case .unexpectedLayout: "this GPU lays tensors out in a way the few-row kernel does not know"
        }
    }
}

/// What one path does. The encoder runs dispatches one after another. A kernel sets its own pipeline and buffers.
/// Activations are Float32, row-major, one row per token: `input` holds `rows × w.inputs` values from `inputOffset`,
/// `output` receives `rows × w.outputs` values from `outputOffset`, with `output[t][o] = Σ input[t][i] · w[o][i]`.
/// Inside a kernel any layout and precision goes.
protocol MatMulKernel: AnyObject {
    init(gpu: GPU) throws
    /// Makes every pipeline and buffer that products with this matrix of up to `maxRows` rows need.
    func prepare(_ w: WeightMatrix, maxRows: Int) throws
    /// How many pipelines and buffers this kernel has made so far.
    var made: Int { get }
    /// The buffers it holds that were not made through `GPU`.
    var ownBuffers: [any MTLBuffer] { get }
    func encode(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer, inputOffset: Int,
                output: any MTLBuffer, outputOffset: Int, rows: Int) throws
}

extension MatMulKernel {
    var ownBuffers: [any MTLBuffer] { [] }
}

/// Weights times activations. This type only chooses the path.
///
/// The accelerator paths take the activations as halves, which end at 65504: a larger one becomes infinity there. They
/// do not check or clamp. The largest the 27B IQ4_XS has shown is 476, and the four new files showed no more in the
/// layers looked at; `row` computes in float.
///
/// The same end would hold for weights. Packed weights are unpacked to halves: theirs are far below it. BF16 weights,
/// which have a float's range, are not unpacked: the matrix unit takes them beside half activations as they are in the
/// file, so a value beyond a half's range is exact and none has to be looked for or refused.
public final class MatMul {
    /// Where this target's kernel files are.
    static var kernels: Bundle { .module }

    private let gpu: GPU
    private let readLayout: MatMulAcceleratorFew.LayoutReader?
    private var kernelsMade: [MatMulPath: any MatMulKernel] = [:]
    private var fewRefused = false

    public init(gpu: GPU) throws {
        self.gpu = gpu
        readLayout = nil
    }

    /// With `readLayout` in place of asking the GPU how it lays out a tensor, for the tests.
    init(gpu: GPU, readLayout: @escaping MatMulAcceleratorFew.LayoutReader) throws {
        self.gpu = gpu
        self.readLayout = readLayout
    }

    /// How many kernels, pipelines and buffers have been made.
    var made: Int { kernelsMade.values.reduce(kernelsMade.count) { $0 + $1.made } }

    /// The buffers of the kernels that were not made through `GPU`, for a residency set.
    public var ownBuffers: [any MTLBuffer] { kernelsMade.values.flatMap(\.ownBuffers) }

    /// The path that `nil` stands for.
    public func fastestPath(rows: Int) -> MatMulPath {
        let path = Self.choose(rows: rows, hasAccelerators: gpu.hasAccelerators)
        return path == .acceleratorFew && !canUseFew() ? .accelerator : path
    }

    /// Whether the few-row kernel fits this GPU. The first call makes it, which asks the GPU. Any other failure than
    /// another layout is left for `encode` to throw.
    private func canUseFew() -> Bool {
        if !fewRefused {
            do {
                _ = try kernel(.acceleratorFew)
            } catch MatMulError.unexpectedLayout {
                fewRefused = true
            } catch {}
        }
        return !fewRefused
    }

    /// One row is a matter of reading the weights, which the `row` kernel does best. It is also all there is without
    /// accelerators: it takes any number of rows, one after another.
    static func choose(rows: Int, hasAccelerators: Bool) -> MatMulPath {
        if rows == 1 || !hasAccelerators { return .row }
        return rows <= 16 ? .acceleratorFew : .accelerator
    }

    /// Makes every pipeline and buffer that products of these matrices with 1 to `maxRows` rows need, on the paths that
    /// `nil` stands for, so that encoding such a product afterwards makes nothing.
    public func prepare(_ matrices: [WeightMatrix], maxRows: Int) throws {
        guard maxRows > 0, maxRows <= Int32.max else { throw MatMulError.badArguments("\(maxRows) rows") }
        // The paths change at fixed row counts, all of them below this.
        let paths = Set((1...min(maxRows, 32)).map { fastestPath(rows: $0) })
        for path in paths {
            let kernel = try kernel(path)
            for w in matrices { try kernel.prepare(w, maxRows: maxRows) }
        }
    }

    private func kernel(_ path: MatMulPath) throws -> any MatMulKernel {
        if let existing = kernelsMade[path] { return existing }
        let kernel: any MatMulKernel = if path == .acceleratorFew, let readLayout {
            try MatMulAcceleratorFew(gpu: gpu, readLayout: readLayout)
        } else {
            try path.kernelType.init(gpu: gpu)
        }
        kernelsMade[path] = kernel
        return kernel
    }

    public func encode(_ e: any MTLComputeCommandEncoder, _ w: WeightMatrix, input: any MTLBuffer, inputOffset: Int,
                       output: any MTLBuffer, outputOffset: Int, rows: Int, path: MatMulPath?) throws {
        let path = path ?? fastestPath(rows: rows)
        if path.needsAccelerators && !gpu.hasAccelerators { throw MatMulError.needsNewerChip }
        guard rows > 0, rows <= Int32.max else { throw MatMulError.badArguments("\(rows) rows") }
        guard inputOffset >= 0, inputOffset % 4 == 0, outputOffset >= 0, outputOffset % 4 == 0 else {
            throw MatMulError.badArguments("offsets must be multiples of 4")
        }
        // Lengths are taken from the buffer's, so that no offset can overflow.
        let inputBytes = rows * w.inputs * 4, outputBytes = rows * w.outputs * 4
        guard inputOffset <= input.length - inputBytes, outputOffset <= output.length - outputBytes else {
            throw MatMulError.badArguments("a buffer is too short for \(rows) rows of \(w.name)")
        }
        // A kernel may read activations after it has begun to write results.
        if input === output && inputOffset < outputOffset + outputBytes && outputOffset < inputOffset + inputBytes {
            throw MatMulError.badArguments("input and output overlap")
        }
        try kernel(path).encode(e, w, input: input, inputOffset: inputOffset, output: output, outputOffset: outputOffset, rows: rows)
    }
}
