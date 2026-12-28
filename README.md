# Dendrite

Runs language models on Apple silicon, as fast as the chip allows. Written from scratch in Swift and Metal 4, with no
dependencies outside Apple's frameworks.

**Status: early.** It runs Qwen3.8 27B and Qwen3.5 9B and 4B, in the files listed below, and gives llama.cpp's answers
except where two tokens are nearly tied. More models are next. The interface will change.

## Speed

Qwen3.8 27B (IQ4_XS) on an M6, against llama.cpp b13468:

| | Dendrite is faster by |
| --- | --: |
| Writing, both engines guessing ahead (MTP) | about 32 % |
| Writing without guessing | about 5 % |
| Reading a prompt of 512 to 8,000 tokens | 24 to 27 % |

With guessing, the gain runs from 22 % (Japanese) to 60 % (structured data).

The other files, same chip and same llama.cpp:

| file | reading a prompt | writing without guessing | writing, both guessing |
| --- | --: | --: | --: |
| Qwen3.8 27B Q4_K_M | 29 to 34 % | 7 % | 26 % |
| Qwen3.5 9B Q8_0 | 19 to 22 % | 4 to 5 % | 58 % (with its guessing layer) |
| Qwen3.5 4B Q4_K_M | 24 to 28 % | 5 % | no guessing layer |

A few of these figures stayed noisy after repeats. Only an M6 has been tried, and no newer llama.cpp. Plain writing is
near the memory's limit. How it was measured, with all the figures and what they do not show:
[the smaller models and Q4_K_M](docs/smaller-qwen-results.md), [guessing](docs/guessing-results.md),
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

Guessing takes about 0.5 GB more. Weights may be F32, BF16, Q8_0, IQ4_XS, Q4_K, Q5_K or Q6_K, as those files have them;
other head counts and formats are refused. Text only, one reply at a time.

## Try it

    swift build -c release
    DENDRITE_MODEL=/path/to/model.gguf .build/release/dendrite-proof write \
        --chat yes --guess auto --prompt "Why is the sky blue?"

`--guess auto` needs a file that includes the model's guessing (MTP) layer. Without the option nothing is guessed.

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

## Parts

| | |
| --- | --- |
| `DendriteGGUF` | reads GGUF files and maps their weights |
| `DendriteMetal` | the GPU: buffers, kernels, command buffers, timing |
| `DendriteOps` | the operations and their kernels: matrix products, attention, delta-net, norms |
| `DendriteQwen` | Qwen3.5 and Qwen3.8: model, tokenizer, sampler, guessing |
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
