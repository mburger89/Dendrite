# llama.cpp's reference answers

What llama.cpp b13468 (Metal) says about made-up texts, for comparing Dendrite's whole model with it. Everything is made
by `Tools/Check`, with `M` the model file (Qwen3.8 27B, IQ4_XS) and `D` this folder:

```
dendrite-check reference-tokens  --model M --dir D
dendrite-check reference         --model M --dir D --parts 512,1,greedy
dendrite-check reference-summary --dir D
dendrite-check guesses           --model M --dir D --out D/guesses.json
```

`--parts` takes `greedy` and any number of tokens to a decode; `--texts data` reads only the named texts.

The context is set up as Bismuth sets it up (`FullModel.swift`): f16 cache, flash attention left to llama.cpp, four
rollback snapshots. Each file's `how` says how the text was read, which changes the rounding, and which model file was
read (its size and `general.file_type`). The summary refuses files whose `how` differs in anything but the
tokens to a decode, or that are not whole.

## Files

| file | what |
| --- | --- |
| `code.txt`, `english.txt`, `german.txt`, `data.txt` | the texts, each exactly 500 tokens |
| `prompts.json` | the three requests of the greedy texts, sent in Qwen's chat format with thinking off (`Prompt.chat`) |
| `tokens.json` | `texts.<name>` and `prompts.<name>`: the token ids, so a model can be tested without its tokenizer. No start token |
| `<name>.512.json` | the text read from an empty model in one batch (`n_ubatch` 512) |
| `<name>.1.json` | the same, one token to a decode |
| `greedy.json` | 300 tokens written greedily for each prompt (fewer when the model ends the text) |
| `guesses.json` | what the model's guessing (MTP) layer guesses over the four texts (below) |

`<name>.<n>.json`:

- `top[i]`: the five best tokens after reading token `i`, best first, as `[id, score, id, score, ...]`. 500 entries.
  Scores are the output table's raw values (Float32, written so that they read back exactly). The lower id wins a tie.
- `logProbabilities[i]`: the natural logarithm of the softmax, over the whole vocabulary, of token `i + 1`'s score after
  token `i`. 499 entries.

`greedy.json`, `texts[]`:

- `promptTokens`, `written`, `text`, `ended`.
- `top[i]`: the two best at the position that chose `written[i]`, as above. The prompt was read in one batch, then one
  token to a decode.
- `replayedTop[i]`: the same positions with the whole sequence read again in batches of 512.

## Guesses

`guesses.json` is what the guessing layer of llama.cpp guesses over the four texts, driven as Bismuth drives it
(`GuessReference.swift`). The model reads the whole text (500 tokens to one decode, `n_ubatch` 256). The layer's cache
holds every token with the model's state of the token before it (zeros before the first). At a position `p`, tokens
`0 ..< p` have been read and token `p` is the last picked one, not read: guess 1 is made from token `p` and the state of
token `p - 1`, each further guess from the guess before and the layer's own state. The chain is then removed, and the layer
follows the text's true tokens.

```
{"depth": 4, "texts": [{"name": "code", "positions": [0, 1, 8, 16, ..., 496, 499],
                        "guesses": [[g1, g2, g3, g4], ...], "second": [[...]], "best": [[...]], "gap": [[...]]}]}
```

`guesses[i]` is the chain at `positions[i]`: the best token of each step. `second`, `best` and `gap` have the same shape:
the second best token, the best's score and how far the second is behind it. The positions are 0, 1, every 8th from 8 on,
and the last.

Two runs gave the same file, byte for byte. On the code text the command also has the layer follow one token to a decode,
as `dendrite-check accept` does: all 65 first guesses were the same, their scores at most 3.8e-6 of the best score apart.
8 of the file's 1,040 guesses have a second within the near-tie limit.

A guess of ours that differs is a near tie when it is the `second` token there and `gap < 1e-3 * |best|`, the limit used
below; any other token is not one, since the file holds no score of it. `GuessJudging.swift` compares
each chain up to and with its first difference, because the guesses after it had other inputs.

## Near ties

A near tie is a position where llama.cpp's scores of the two picks differ by less than 1e-3 of the size of its largest
score (the plan's rule). `reference-summary` prints, for each text, how often the two readings above pick differently, the
gap at each such position in both readings (`position:first/second`, as a share of that reading's best score) and the
largest difference between their scores. A reading lists only five tokens: when the other's pick is not among them, the gap
is `unknown` and the position is not a near tie.

## How often llama.cpp disagrees with itself

The four texts, batched against one token at a time, 2,000 positions:

| text | different top picks | gap there, batched / single | score differences: median / 99th percentile / largest | positions over 1e-3 | mean log-probability, batched / single |
| --- | --- | --- | --- | --- | --- |
| code | 0 | | 2.6e-4 / 9.7e-4 / 2.5e-3 | 4 | -0.644883 / -0.644918 |
| english | 1 (position 344) | 5.9e-5 / 4.1e-5 | 2.7e-4 / 6.6e-4 / 1.1e-3 | 2 | -1.939229 / -1.939131 |
| german | 1 (position 18) | 5.7e-5 / 1.4e-4 | 3.0e-4 / 7.9e-4 / 1.0e-3 | 1 | -1.696258 / -1.696303 |
| data | 1 (position 258) | 1.12e-3 / 2.29e-3 | 4.1e-4 / 1.2e-2 / 7.7e-2 | 111 | -1.309604 / -1.308569 |
| all | 3 (99.85 % equal) | | 2.9e-4 / 4.2e-3 / 7.7e-2 | 118 | -1.397494 / -1.397230 |

A position's score difference is the largest one among the tokens both readings list, over the best score's size.
The greedy texts (900 positions, written one token at a time, then replayed in batches) pick the same token everywhere,
though the scores of the German one differ by up to 9.3e-3 between the two.

So the plan's near-tie limit of 1e-3 is at the edge of llama.cpp's own noise: on `data` its one differing pick is past it
in both readings, and single scores move by far more (7.7e-2 at position 435, about 1.7 in the raw score of the second
token).

## Where the noise comes from

The scores are not random: the data text read at 512 and one at a time gave the same bits in a fresh process and in one
that had read the other texts first. They follow the batch size: 64 at a time equals 512 bit for bit on all four texts,
and 8 at a time stays near one at a time (of the data text's 111 positions over 1e-3, 105 follow only that reading, 3 both
and 3 neither). This does not show which side is closer to the exact scores, so neither is the better reference: judge
Dendrite's differences against both.

## A long text

`../reference-long` holds a made-up text of 3,200 tokens (prose, code, German, data) and its ids, to compare the answers
deep into a context. llama.cpp's readings of it are about 540 KB, so they are not committed. To make them again and
compare, with `L` that folder:

```
dendrite-check reference-tokens --model M --dir L --long 3200
dendrite-check reference        --model M --dir L --parts 512,1 --texts long
dendrite-proof compare          --long L
```

`compare --long` reads all of it in steps of 512 and 8 and the last 200 positions one at a time, by the same limits.
