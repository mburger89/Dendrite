import Foundation
import Metal

/// Kernels compiled when the program runs, and the pipelines made from them.
public final class KernelLibrary {
    /// Where this target's own kernel files are.
    public static func metalKernels() throws(GPUError) -> Bundle {
        try KernelFolder.bundle(ofTarget: "DendriteMetal")
    }

    private let device: any MTLDevice
    private let library: any MTLLibrary
    private var pipelines: [Key: any MTLComputePipelineState] = [:]

    private struct Key: Hashable {
        let name: String
        let constants: [Int: Int32]
    }

    /// Joins the named files of the bundle's `Kernels` folder into one text, in order, so that a file of shared
    /// declarations can come first. Kernels that use tensors need `.version4_0`.
    public convenience init(gpu: GPU, sources: [String], bundle: Bundle,
                            languageVersion: MTLLanguageVersion = .version3_1,
                            macros: [String: Int] = [:]) throws(GPUError) {
        var text = ""
        for name in sources {
            guard let url = bundle.url(forResource: name, withExtension: nil, subdirectory: "Kernels"),
                  let source = try? String(contentsOf: url, encoding: .utf8) else {
                throw .missingSource(name)
            }
            text += source + "\n"
        }
        try self.init(gpu: gpu, text: text, languageVersion: languageVersion, macros: macros)
        gpu.noteCompiled(sources)
    }

    /// `macros` are preprocessor definitions, for sizes that the compiler has to see as constants. A library holds
    /// the pipelines compiled with its own, so two sizes never share one.
    public init(gpu: GPU, text: String, languageVersion: MTLLanguageVersion = .version3_1,
                macros: [String: Int] = [:]) throws(GPUError) {
        let options = MTLCompileOptions()
        options.languageVersion = languageVersion
        if !macros.isEmpty { options.preprocessorMacros = macros.mapValues { NSNumber(value: $0) } }
        do {
            library = try gpu.device.makeLibrary(source: text, options: options)
        } catch {
            throw .compilation(error.localizedDescription)
        }
        device = gpu.device
    }

    /// How many pipelines have been made so far.
    public var pipelineCount: Int { pipelines.count }

    /// `constants` sets integer function constants by their index. The same name and constants give the same pipeline.
    public func pipeline(_ name: String, constants: [Int: Int32]) throws(GPUError) -> any MTLComputePipelineState {
        let key = Key(name: name, constants: constants)
        if let made = pipelines[key] { return made }
        guard library.functionNames.contains(name) else { throw .missingKernel(name) }
        let values = MTLFunctionConstantValues()
        for (index, value) in constants {
            var value = value
            values.setConstantValue(&value, type: .int, index: index)
        }
        do {
            let function = try library.makeFunction(name: name, constantValues: values)
            let pipeline = try device.makeComputePipelineState(function: function)
            pipelines[key] = pipeline
            return pipeline
        } catch {
            throw .pipeline(error.localizedDescription)
        }
    }
}
