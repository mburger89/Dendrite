# Third-party notices

## llama.cpp

`Tools/Check` (a development tool, not part of the product) links llama.cpp b13468 and rebuilds its `qwen35` layer graphs
from `src/models/qwen35.cpp`, `src/models/delta-net-base.cpp` and `src/llama-graph.cpp` so that pieces can be timed alone.

In the product, `Sources/DendriteQwen` follows its tokenizer: `PreTokenizer.swift` is the `qwen35` word splitting of
`src/unicode.cpp` written again in Swift, and `Tokenizer.swift` matches the behaviour of `src/llama-vocab.cpp`.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
