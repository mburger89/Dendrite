# Dendrite

Runs language models on Apple silicon, as fast as the chip allows. Written from scratch in Swift and Metal 4, with no
dependencies outside Apple's frameworks.

**Status: early.** It runs Qwen3.8 27B, Qwen3.5 9B and 4B, Devstral Small 2 24B, Llama 3.1 8B, Qwen3 8B and Qwen2.5
Coder 7B, in the files listed below, and gives llama.cpp's answers except where two tokens are nearly tied. More models
are next. The calls for [chats in an app](#chats-in-an-app) are meant to stay; the other interfaces will change.

## Speed

Qwen3.8 27B (IQ4_XS) on an M6, against llama.cpp b13468:

| | Dendrite is faster by |
| --- | --: |
| Writing, both engines guessing ahead (MTP) | about 32 % |
| Writing without guessing | 7 to 8 % |
| Reading a prompt of 512 to 8,000 tokens | 24 to 27 % |

With guessing, the gain runs from 22 % (Japanese) to 60 % (structured data).

The other files, same chip and same llama.cpp:

| file | reading a prompt | writing without guessing | writing, both guessing |
| --- | --: | --: | --: |
| Qwen3.8 27B Q4_K_M | 29 to 34 % | 8 % | 26 % |
| Qwen3.5 9B Q8_0 | 19 to 22 % | 4 to 5 % | 58 % (with its guessing layer) |
| Qwen3.5 4B Q4_K_M | 24 to 28 % | 5 % | no guessing layer |

A few of these figures stayed noisy after repeats. Only an M6 has been tried, and no newer llama.cpp. Plain writing is
near the memory's limit. The 27B's was measured after a prompt of 512 and of 6,000 tokens, the 9B's and 4B's after 512.

The four Llama and Mistral style files, which copy from earlier text in place of guessing with a layer:

| file | reading a prompt | plain writing | writing with copying |
| --- | --: | --: | --: |
| Devstral Small 2 24B Q4_K_M | 21 to 28 % | 3 to 5 % | 46 % |
| Llama 3.1 8B Q4_K_M | 14 to 19 % | 2 to 4 % | 48 % |
| Qwen3 8B Q4_K_M | 15 to 21 % | 1 to 4 % | 46 % |
| Qwen2.5 Coder 7B Q4_K_M | 19 to 25 % | 3 to 5 % | 39 % |

Each figure is how much faster Dendrite is: medians of four pairs of turns, one process at a time, reading at 512, 2,000
and 8,000 tokens, plain writing of 200 tokens after a prompt of 512, 2,000 and 6,000. Writing with copying is the total
time of eight replies that change a given code or text, both engines copying and following the same greedy text. Those
replies were chosen for copying.
llama.cpp (b13468, same chip) copied by one method at a time: for each file the faster of the two that did best on
other prompts.

A reply copies by guessing that it goes on as some earlier text did, of the prompt or of itself, and checking many
tokens in one step. On eleven ordinary replies, having it on takes 12 to 18 % less of Dendrite's own time than having it
off, and a single reply can be up to 1.4 % slower. It is on by default for these four files.

How it was measured, with all the figures and what they do not show:
[Llama and Mistral style models](docs/llama-mistral-results.md), [the smaller models and Q4_K_M](docs/smaller-qwen-results.md), [guessing](docs/guessing-results.md),
[the whole model](docs/whole-model-results.md), [the single operations](docs/proof-results.md).

## What it needs

- A Mac with an M5 or newer and macOS 26. Dendrite uses the GPU's neural accelerators and has only been run on an M6.
- Swift 6.2.
- One of these GGUF files, and memory for it (what Dendrite allocates on the GPU with a context of 8192 tokens,
  without guessing):

| file | memory |
| --- | --: |
| Qwen3.8 27B IQ4_XS | about 15.5 GB |
| Qwen3.8 27B Q4_K_M | about 17 GB |
| Qwen3.5 9B Q8_0 | about 9 GB |
| Qwen3.5 9B Q8_0 with its guessing layer | about 10 GB |
| Qwen3.5 4B Q4_K_M | about 3.3 GB |
| Devstral Small 2 24B Q4_K_M | about 15.7 GB |
| Llama 3.1 8B Q4_K_M | about 6.4 GB |
| Qwen3 8B Q4_K_M | about 6.1 GB |
| Qwen2.5 Coder 7B Q4_K_M | about 5.1 GB |

Guessing with a layer takes about 0.5 GB more. Devstral also stores about 164 KB for each token of the context
(calculated): 1.3 GB at 8,000 tokens. Weights may be F32, BF16, Q8_0, IQ4_XS, Q4_K, Q5_K or Q6_K, as those files have
them; other head counts and formats are refused. Text only, one reply at a time.

These are the tested files. A file of the same kind with other numbers opens too but is **untested**: Mistral Small 3.2
24B and Ministral 3 14B are such near relatives, of which only the headers were read. Llama 3.2 3B is refused.

## Try it

    swift build -c release
    DENDRITE_MODEL=/path/to/model.gguf .build/release/dendrite-proof write \
        --chat yes --guess auto --prompt "Why is the sky blue?"

`--guess auto` needs a file that includes the model's guessing (MTP) layer. Without the option nothing is guessed with a
layer. For the Llama and Mistral style files, copying from earlier text is on unless `--copy off` is given.

## Use it in a program

```swift
import DendriteGGUF
import DendriteMetal
import DendriteQwen
import Foundation

let file = try GGUFFile(url: URL(filePath: "/path/to/model.gguf"))
let tokenizer = try Tokenizer(file: file)
let model = try QwenModel(gpu: GPU(), file: file, contextTokens: 8192, guessing: .quick)
let writer = try TextGenerator(model: model, tokenizer: tokenizer)

let prompt = try tokenizer.encodeChat("Why is the sky blue?", think: false)
_ = try writer.write(prompt: prompt, settings: SamplerSettings(), limit: 500) { text in
    print(text, terminator: "")
    return true  // false stops the reply
}
```

For a file without a guessing layer, or for any supported file, `openModel` picks the model type:

```swift
import Dendrite
import DendriteGGUF
import DendriteMetal
import Foundation

let file = try GGUFFile(url: URL(filePath: "/path/to/model.gguf"))
let tokenizer = try Tokenizer(file: file)
let model = try openModel(gpu: GPU(), file: file, contextTokens: 8192)
let writer = try TextGenerator(model: model, tokenizer: tokenizer)

// A chat prompt has to be in the model's own chat format; this is plain text, to be continued.
let text = "The sky is blue because"
// Devstral and Llama want a start token, which `addsStart` adds.
let prompt = tokenizer.encode(text, parsesSpecial: true, addsStart: true)
// Llama and Mistral style files copy from earlier text unless `TextGenerator` is given `copying: .off`.
_ = try writer.write(prompt: prompt, settings: SamplerSettings(), limit: 500) { text in
    print(text, terminator: "")
    return true
}
```

`parsesSpecial: true` reads markers such as `<|eot_id|>` as their tokens, so do not pass text a user typed that way.

## Chats in an app

An app keeps a chat in a session: it opens a model once, passes only what is new with each message, can go back, save
the chat and restore it. The calls are in `DendriteInterface`, which is meant to stay stable while the other libraries
change. [Chats in an app](docs/chats.md) shows how.

## Parts

| | |
| --- | --- |
| `DendriteInterface` | the calls an app makes for a chat, without any of the engine |
| `DendriteGGUF` | reads GGUF files and maps their weights |
| `DendriteMetal` | the GPU: buffers, kernels, command buffers, timing |
| `DendriteOps` | the operations and their kernels: matrix products, attention, delta-net, positions, norms |
| `DendriteModel` | what every model shares: tokenizer, sampler, the writing loop, word and output tables |
| `DendriteQwen` | Qwen3.5 and Qwen3.8: model and guessing |
| `DendriteLlama` | the models whose layers are attention and a feed-forward part: Llama, Mistral, Qwen2.5 and Qwen3 |
| `Dendrite` | opens any supported file with the model type its architecture calls for |
| `DendriteSpeed` | what is measured in the speed comparisons |
| `dendrite-proof` | the command line for writing, checking and measuring |
| `Tools/Check` | runs the same work through llama.cpp for comparison; the only place that links it |

## Tests

    swiftlint lint --strict
    swift build --build-tests
    scripts/gpu.sh --small swift test --skip-build

Lint and tests both pass before every merge; SwiftLint comes from `brew install swiftlint`.

The tests use small made-up models. The checks against the real model are commands of `dendrite-proof`, and need
`DENDRITE_MODEL`.

`scripts/gpu.sh` lets only one job use the GPU at a time and stops it when the Mac runs short of memory.

## Licence

MIT. Notices for code that follows other projects are in [THIRD_PARTY.md](THIRD_PARTY.md).

**Built with Llama.** The command line tool and the measurements keep two lines of Llama 3.1's chat template, under the
[Llama 3.1 Community License](LICENSES/Llama-3.1-Community-License.txt). No model is included: each comes under its
maker's own licence.
