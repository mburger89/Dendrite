# Dendrite

Runs language models on Apple silicon, as fast as the chip allows. Written from scratch in Swift and Metal 4, with no
dependencies outside Apple's frameworks.

**Status: early.** It runs one model, Qwen3.8 27B, and gives llama.cpp's answers except where two tokens are nearly tied.
More models are next. The interface will change.

## Speed

Qwen3.8 27B (IQ4_XS) on an M6, against llama.cpp b13468:

| | Dendrite is faster by |
| --- | --: |
| Writing, both engines guessing ahead (MTP) | about 32 % |
| Writing without guessing | about 5 % |
| Reading a prompt of 512 to 8,000 tokens | 24 to 27 % |

With guessing, the gain runs from 22 % (Japanese) to 60 % (structured data). Newer versions of llama.cpp have not been
measured. How it was measured, with all the figures and what they do not show:
[guessing](docs/guessing-results.md), [the whole model](docs/whole-model-results.md),
[the single operations](docs/proof-results.md).

## What it needs

- A Mac with an M5 or newer and macOS 26. Dendrite uses the GPU's neural accelerators and has only been run on an M6.
- Swift 6.2.
- A GGUF file of Qwen3.8 27B, and memory for it: about 16 GB for the IQ4_XS file.

Weights may be F32, IQ4_XS, Q5_K or Q6_K, as that file has them. Text only, one reply at a time.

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
| `DendriteQwen` | Qwen3.8: model, tokenizer, sampler, guessing |
| `DendriteSpeed` | what is measured in the speed comparisons |
| `dendrite-proof` | the command line for writing, checking and measuring |
| `Tools/Check` | runs the same work through llama.cpp for comparison; the only place that links it |

## Tests

    swift build --build-tests
    scripts/gpu.sh --small swift test --skip-build

The tests use small made-up models. The checks against the real model are commands of `dendrite-proof`, and need
`DENDRITE_MODEL`.

`scripts/gpu.sh` lets only one job use the GPU at a time and stops it when the Mac runs short of memory.

## Licence

MIT. Notices for code that follows other projects are in [THIRD_PARTY.md](THIRD_PARTY.md).
