extension Tokenizer {
    /// One user turn in Qwen's chat format, up to the assistant's line. The markers are read as their tokens; what
    /// the user wrote stays ordinary text. As in the model's own template, an open think block follows with `think`
    /// true, and an empty one, for thinking turned off, with `think` false.
    public func encodeChat(_ message: String, think: Bool) throws -> [Int32] {
        guard !message.isEmpty else { throw QwenError.badSettings("the prompt is empty") }
        let start = "<|im_end|>\n<|im_start|>assistant\n" + (think ? "<think>\n" : "<think>\n\n</think>\n\n")
        return encode("<|im_start|>user\n", parsesSpecial: true) + encode(message, parsesSpecial: false)
            + encode(start, parsesSpecial: true)
    }
}
