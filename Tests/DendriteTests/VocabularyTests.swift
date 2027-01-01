@testable import Dendrite
import DendriteGGUF
import DendriteModel
import DendriteTestSupport
import Foundation
import Testing

private let model = TinyLlama(.llama).withVocabulary()

/// The vocabulary of a tiny model, its header changed by `change`, after the file is gone.
private func vocabulary(_ change: (inout TinyLlama) -> Void = { _ in }) throws -> FileVocabulary {
    var changed = model
    change(&changed)
    weak var gone: GGUFFile?
    let made = try {
        let file = try changed.open()
        gone = file
        return FileVocabulary(try Tokenizer(file: file), file: file)
    }()
    #expect(gone == nil, "the vocabulary holds the file")
    return made
}

private func bytes(_ text: String) -> [Int32] { text.utf8.map(Int32.init) }

private func bytes(of token: Int32, in vocabulary: FileVocabulary) -> [UInt8] {
    var found: [UInt8] = []
    vocabulary.appendBytes(of: token, to: &found)
    return found
}

struct VocabularyTests {
    @Test func controlTextIsReadAsItsTokenOnlyWhenAsked() throws {
        let vocabulary = try vocabulary()
        #expect(vocabulary.encode("<|im_end|>", readsControl: true) == [TinyVocabulary.imEnd])
        #expect(vocabulary.encode("<|im_end|>", readsControl: false) == bytes("<|im_end|>"))
        for reads in [true, false] {
            #expect(vocabulary.encode("<think>", readsControl: reads) == [TinyVocabulary.think])
            // "the" is one token of the tiny vocabulary.
            #expect(vocabulary.encode("a the", readsControl: reads) == bytes("a ") + [257])
        }
    }

    @Test func theStartAndEndTokensAreTheHeaders() throws {
        let plain = try vocabulary()
        #expect(plain.count == 9000)
        #expect(plain.bosToken == TinyVocabulary.imStart && plain.eosToken == TinyVocabulary.imEnd)
        // A Qwen2 file asks for no start token, though it names one; `encode` adds none either way.
        #expect(!plain.wantsStart)
        let asking = try vocabulary { $0.metadata["tokenizer.ggml.add_bos_token"] = .int(0) }
        #expect(!asking.wantsStart, "only a boolean counts")
        let llama = try vocabulary { $0.metadata["tokenizer.ggml.pre"] = .string("llama-bpe") }
        #expect(llama.wantsStart)
        #expect(llama.encode("a", readsControl: true) == bytes("a"))
        let none = try vocabulary {
            $0.metadata["tokenizer.ggml.bos_token_id"] = nil
            $0.metadata["tokenizer.ggml.eos_token_id"] = .int(9000)
        }
        #expect(none.bosToken == nil && none.eosToken == nil)
    }

    @Test func everyEndTokenEndsAndIsAControlToken() throws {
        // A second end, named by id only, on an ordinary token.
        let vocabulary = try vocabulary { $0.metadata["tokenizer.ggml.eot_token_id"] = .int(300) }
        for token in [TinyVocabulary.imEnd, 300] {
            #expect(vocabulary.ends(token) && vocabulary.isControl(token) && !vocabulary.isUserDefined(token))
        }
        #expect(!vocabulary.ends(TinyVocabulary.imStart) && !vocabulary.ends(257))
    }

    @Test func controlAndUnknownTokensAreControlAndUserDefinedOnesAreNot() throws {
        let vocabulary = try vocabulary {
            guard case .ints(var types) = $0.metadata["tokenizer.ggml.token_type"] else { return }
            types[400] = 2  // unknown
            types[401] = 5  // unused
            $0.metadata["tokenizer.ggml.token_type"] = .ints(types)
        }
        #expect(vocabulary.isControl(TinyVocabulary.imStart) && vocabulary.isControl(400))
        for token in [TinyVocabulary.think, TinyVocabulary.endOfToolCall] {
            #expect(!vocabulary.isControl(token) && vocabulary.isUserDefined(token))
        }
        for token: Int32 in [97, 257, 401] {
            #expect(!vocabulary.isControl(token) && !vocabulary.isUserDefined(token))
        }
    }

    @Test func bytesMayEndInsideACharacter() throws {
        let vocabulary = try vocabulary()
        var found: [UInt8] = [1]
        vocabulary.appendBytes(of: 0xC3, to: &found)
        #expect(found == [1, 0xC3])
        #expect(bytes(of: TinyVocabulary.imEnd, in: vocabulary) == Array("<|im_end|>".utf8))
    }

    @Test(arguments: [-1, 9000, Int32.max])
    func aNumberOutsideTheVocabularyGivesNothing(token: Int32) throws {
        let vocabulary = try vocabulary()
        #expect(bytes(of: token, in: vocabulary) == [])
        #expect(!vocabulary.isControl(token) && !vocabulary.isUserDefined(token) && !vocabulary.ends(token))
    }

    @Test func itIsUsedFromAnotherThreadAfterTheModelIsGone() async throws {
        let vocabulary: any DendriteVocabulary = try vocabulary()
        let tokens = await Task.detached { vocabulary.encode("<|im_end|>the", readsControl: true) }.value
        #expect(tokens == [TinyVocabulary.imEnd, 257])
    }
}
