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

`guesses.1.json`, where a folder has one, is the same made with `--rows 1`: llama.cpp takes one token to a decode, both
in reading the text and in the layer's following of it, and the file says `"rows": 1`. llama.cpp b13468's Metal kernels
for many rows at once unpack Q4_K's high-nibble weights in half precision, so for such a file this is the exact reading:
where a folder has a `guesses.1.json`, `dendrite-proof guesses` is decided by it, and `guesses.json` is judged beside it and
only reported.

A guess of ours that differs is a near tie when it is the `second` token there and `gap < 1e-3 * |best|`, the limit used
below; any other token is not one, since the file holds no score of it. `GuessJudging.swift` compares
each chain up to and with its first difference, because the guesses after it had other inputs.

## What judges which file

| file | layer captures (`Tools/Check/CAPTURES.md`) | guesses |
| --- | --- | --- |
| 27B IQ4_XS | many rows at once | `reference/guesses.json` |
| 27B Q4_K_M | one row at a time | `reference-27b-q4/guesses.1.json` |
| 4B Q4_K_M | one row at a time | no guessing layer |
| 9B Q8_0 | one row at a time | no guessing layer |
| 9B Q8_0 with its guessing layer | one row at a time | `reference-9b-q8-mtp/guesses.json` (there is no `guesses.1.json`) |

The reason for one row at a time is above: llama.cpp's many-row Q4_K kernels work in half precision where its one-row
kernels do not. The next-word comparison (`dendrite-proof compare`) is not changed by this: it takes the 512 and 1 readings
of each folder as before.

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

## The other model files

`../reference-27b-q4`, `../reference-9b-q8`, `../reference-9b-q8-mtp` and `../reference-4b-q4` hold llama.cpp's answers for
Qwen3.8 27B Q4_K_M, Qwen3.5 9B Q8_0 (without and with its guessing layer) and Qwen3.5 4B Q4_K_M, laid out as this folder.
They have no texts of their own: the texts, `tokens.json` and `prompts.json` here are used for all (each model's tokenizer
gives the same ids). `guesses.json` is there for the two files with a guessing layer.

Each was made with `reference` and, for those two, `guesses`, which take the inputs from here when a folder has none:

```
check() { Tools/Check/.build/release/dendrite-check "$@"; }
M=/path/to/the/model/file
D=Tests/Fixtures/reference-<short name>

check reference --model $M --dir $D --parts 512,1,greedy
check reference-summary --dir $D
check guesses --model $M --dir $D --out $D/guesses.json
check guesses --model $M --dir $D --out $D/guesses.1.json --rows 1    # where it was made
```

`reference-tokens` is not run for them: it reads the texts from `D`, where there are none. Both commands refuse to write
into a folder named for another model file, or beside or over another model's answers.

llama.cpp's two readings of the four texts (2,000 positions; batched against one token at a time) by
`reference-summary`; "greedy" is its greedy texts, written and then replayed (900 positions). The first row is this folder. A gap is how far the other
pick is behind the best, over the best score's size; here the smallest and largest of both readings' gaps at the positions
that differ. The near-tie limit is 1e-3. On single texts the mean log-probabilities differ by more than over all four:
`data` of `reference-4b-q4` gives -0.709982 batched and -0.715810 single, 0.8 % apart.

| folder | different picks | gaps at those | of them no near tie in either reading (the smaller gap, at most) | score difference: median / 99th / largest | mean log-probability, batched / single | greedy: different picks |
| --- | --: | --- | --: | --- | --- | --: |
| `reference` | 3 | 4.1e-05 to 2.3e-03 | 1 (up to 1.1e-03) | 2.9e-04 / 4.2e-03 / 7.7e-02 | -1.397494 / -1.397230 | 0 of 900 |
| `reference-27b-q4` | 11 | 4.4e-05 to 5.2e-03 | 2 (up to 1.1e-03) | 1.9e-03 / 1.9e-02 / 8.4e-02 | -1.352798 / -1.353458 | 6 of 900 |
| `reference-9b-q8` | 2 | 1.8e-05 to 8.5e-04 | 0 | 3.4e-04 / 2.6e-03 / 4.3e-02 | -1.486810 / -1.486772 | 0 of 900 |
| `reference-9b-q8-mtp` | 1 | 7.5e-05 to 2.5e-04 | 0 | 3.2e-04 / 1.4e-03 / 7.1e-03 | -1.474880 / -1.474812 | 1 of 900 |
| `reference-4b-q4` | 18 | 1.5e-04 to 8.3e-03 | 6 (up to 2.1e-03) | 2.6e-03 / 1.6e-02 / 1.2e-01 | -1.673837 / -1.674885 | 3 of 900 |

## The four files of the plain layer

`../reference-devstral-q4`, `../reference-llama8b-q4`, `../reference-qwen3-8b-q4` and `../reference-coder7b-q4` hold
llama.cpp's answers for Devstral Small 2 24B, Llama 3.1 8B Instruct, Qwen3 8B and Qwen2.5 Coder 7B, all Q4_K_M. Each
folder has texts, prompts and ids of its own: the four vocabularies differ, and nothing is taken from this folder (both
`dendrite-check` and `dendrite-proof compare` refuse that for another architecture or vocabulary).

- The texts are this folder's, made longer at the end, and cut to 500 tokens in each vocabulary.
- Where the vocabulary adds a start token (Llama and Devstral) every text and prompt in `tokens.json` begins with exactly
  one, which is one of the 500; `start` in `tokens.json` says which.
- The greedy prompts are in the chat format of each file's own template (`ChatFormat` in `DendriteSpeed`).
- The greedy texts read the prompt one token at a time too, and what llama.cpp wrote so (`top`) decides; `replayedTop`,
  the same positions read again in batches of 512, is only reported.
- Of the two readings of the texts the one of one token at a time (`<name>.1.json`) decides alone, for the reason given
  under "What judges which file". The batched one is only reported.

```
check() { Tools/Check/.build/release/dendrite-check "$@"; }
M=/path/to/the/model/file
D=Tests/Fixtures/reference-<short name>

check reference-tokens --model $M --dir $D
check largest          --model $M --dir $D                    # the largest input of every matrix
check reference        --model $M --dir $D --parts 512,1
check reference        --model $M --dir $D --parts greedy     # --names code,story shares the prompts among runs
check reference-summary --dir $D
check copy-reference   --model $M --dir $D --prompts Tests/Fixtures/copy-prompts.json
```

`../copy-prompts.json` holds eight requests to change a given code or text, for timing copying, and four more of the same
kinds for tuning it. `copy-replies.json` is llama.cpp's greedy reply to each, in the format of `greedy.json`, with
`copied`: the share of the reply's tokens that lie in a stretch of 8 or more tokens which the prompt holds too.

`../reference-long-devstral` holds a made-up text of 9,000 tokens, past position 8,192 where Devstral starts to scale its
queries, with llama.cpp's readings at 512 and at one token a step, read in a context of 9,216:

```
check reference-tokens --model M --dir L --long 9000
check reference        --model M --dir L --parts 512,1 --texts long
dendrite-proof compare --long L --judge-from 8192 --first-step 256
```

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
`--judge-from P` also judges the positions from `P` on by themselves, and reads one at a time from there on;
`--first-step N` reads in steps of 512 once more, beginning with a step of `N`.
