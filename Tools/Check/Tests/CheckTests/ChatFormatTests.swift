import DendriteSpeed
import Testing

/// Each family's strings, as its template writes one user turn and opens the reply. No start token: whoever encodes adds it.
@Suite struct ChatFormatTests {
    private let plain = ReplyPrompt(kind: "t", system: nil, user: "Hi.")
    private let system = ReplyPrompt(kind: "t", system: "Be brief.", user: "Hi.")

    @Test func qwen35IsAsBefore() {
        #expect(plain.chat(for: .qwen35) == plain.chat)
        #expect(plain.chat(for: .qwen35) == "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    @Test func qwen3HasThinkingOffAndNoSystemTextOfItsOwn() {
        #expect(plain.chat(for: .qwen3) == "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        #expect(system.chat(for: .qwen3).hasPrefix("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n"))
        var thinking = plain
        thinking.thinking = true
        #expect(thinking.chat(for: .qwen3) == plain.chat(for: .qwen3))
    }

    @Test func qwen25HasTheTemplatesSystemTextAndNoThinkingPart() {
        #expect(plain.chat(for: .qwen25) == "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
            + "assistant.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n")
        #expect(system.chat(for: .qwen25).hasPrefix("<|im_start|>system\nBe brief.<|im_end|>\n"))
    }

    @Test func llama31AlwaysHasTheSystemHeaderWithItsDates() {
        let head = "<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
        let turn = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        #expect(plain.chat(for: .llama31) == head + turn)
        #expect(system.chat(for: .llama31) == head + "Be brief." + turn)
        // The template trims what it is given.
        #expect(ReplyPrompt(kind: "t", system: nil, user: " Hi.\n").chat(for: .llama31) == head + turn)
    }

    @Test func mistralHasTheSystemTextBetweenItsMarkers() {
        let chat = plain.chat(for: .mistral)
        #expect(chat.hasPrefix("[SYSTEM_PROMPT]You are Devstral-Small-2-24B-Instruct-2512, a Large Language Model"))
        #expect(chat.contains("The current date is 2026-12-28."))
        #expect(chat.contains("(e.g. \"yesterday\" is 2026-12-27)"))
        #expect(chat.hasSuffix("cannot perform the requested action at the moment.[/SYSTEM_PROMPT][INST]Hi.[/INST]"))
        #expect(system.chat(for: .mistral) == "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi.[/INST]")
    }

    @Test func noFormatWritesAStartToken() {
        for format in ChatFormat.allCases {
            let chat = plain.chat(for: format)
            #expect(!chat.contains("<s>") && !chat.contains("<|begin_of_text|>"))
        }
    }
}
