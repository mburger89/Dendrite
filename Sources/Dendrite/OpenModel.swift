import DendriteGGUF
import DendriteLlama
import DendriteMetal
@_exported import DendriteModel
import DendriteQwen
import Foundation

/// Opens a file with the model type that its `general.architecture` calls for. `maxGuesses` nil is that type's own
/// default. `guessing` is for a file with a guessing layer; the plain models have none. `keepResidentSeconds` is what the
/// model's property of that name starts as.
///
/// The model takes tokens as they are given: Llama and Devstral files want the start token first, which
/// `Tokenizer.encode` adds only with `addsStart: true`.
public func openModel(gpu: GPU, file: GGUFFile, contextTokens: Int, maxRows: Int = 512, maxGuesses: Int? = nil,
                      guessing: GuessingHead? = nil,
                      keepResidentSeconds: TimeInterval = 180) throws -> any LanguageModel {
    guard case .string(let architecture) = file.metadata["general.architecture"] else {
        throw ModelError.missingValue("general.architecture")
    }
    if architecture == "qwen35" {
        return try QwenModel(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows,
                             maxGuesses: maxGuesses ?? QwenModel.defaultMaxGuesses,
                             keepResidentSeconds: keepResidentSeconds, guessing: guessing)
    }
    guard LlamaConfiguration.Architecture(rawValue: architecture) != nil else {
        throw ModelError.unsupportedSetting(key: "general.architecture", found: architecture)
    }
    guard guessing == nil else { throw ModelError.noGuessingLayer }
    return try LlamaModel(gpu: gpu, file: file, contextTokens: contextTokens, maxRows: maxRows,
                          maxGuesses: maxGuesses ?? LlamaModel.defaultMaxGuesses,
                          keepResidentSeconds: keepResidentSeconds)
}
