import DendriteGGUF

extension GGUFFile {
    /// `<architecture>.context_length`: the longest context the model was trained for. Nil where the file does not say.
    package func trainedContext(of architecture: String) -> Int? {
        guard case .int(let tokens) = metadata["\(architecture).context_length"], tokens > 0 else { return nil }
        return tokens
    }
}
