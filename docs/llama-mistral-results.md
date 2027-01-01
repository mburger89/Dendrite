# Llama and Mistral style models: results

**Four files with one kind of layer run: Devstral Small 2 24B, Llama 3.1 8B, Qwen3 8B and Qwen2.5 Coder 7B, all
Q4_K_M.** All four pass the comparison of answers with llama.cpp b13468, judged by llama.cpp reading one token at a
time, and Devstral passes it on a text of 9,000 tokens too. Many layer-by-layer checks are over their limits. The
reasons are known, and each such case is marked with a bound ([below](#layer-by-layer)).

## Speed in short

Beside llama.cpp b13468 on an M6 ([all figures](#speed-beside-llamacpp)):

- **Reading** a prompt of 512 to 8,000 tokens is 14 to 28 % faster.
- **Plain writing** is 3 to 5 % faster after a prompt of 512 tokens and 1 to 5 % after 6,000. The project wishes for
  10 %, so this is under it.
- **Writing with copying,** on eight replies chosen for copying, is 39 to 48 % faster.
- **Ordinary replies,** ours only: over eleven of them, copying on takes 12 to 18 % less time than copying off. By the
  median a single reply takes at most 1.4 % more.

## What runs

| file | architecture | layers | width | query / key heads | positions | norms on queries and keys | biases |
| --- | --- | --: | --: | --- | --- | --- | --- |
| Devstral Small 2 24B Q4_K_M | `mistral3` | 40 | 5120 | 32 / 8 | stretched (YaRN), queries scaled by position | no | no |
| Llama 3.1 8B Q4_K_M | `llama` | 32 | 4096 | 32 / 8 | factors from the file | no | no |
| Qwen3 8B Q4_K_M | `qwen3` | 36 | 4096 | 32 / 8 | plain | yes | no |
| Qwen2.5 Coder 7B Q4_K_M | `qwen2` | 28 | 3584 | 28 / 4 | plain | no | yes |

- Every head has 128 values, all rotated. None of the four has a guessing layer.
- **These four files are the tested ones.** A file with the same properties and head counts but other numbers opens too,
  untested. Mistral Small 3.2 24B and Ministral 3 14B are such near relatives: only their headers were read, they were
  never run.
- Other head counts, architectures and weight formats are refused with an error. Llama 3.2 3B, with 24 query heads over
  8, is refused.

## The same answers as llama.cpp

### How it is judged

    scripts/gpu.sh .build/release/dendrite-proof compare --model <file> --dir Tests/Fixtures/reference-<name> --steps 512,8,1

- Four made-up texts of 500 tokens, read from an empty model in steps of 512, 8 and 1 tokens: 2,000 positions for each
  step size.
- **llama.cpp's reading at one token a step alone decides.** Its path for many rows at once rounds part of the Q4_K
  weights to half precision, so its reading at 512 is only reported.
- At least 99 % equal top picks. Any other pick must be a near tie: a gap of at most 1e-3 of the best score.
- Mean log-probability over all texts within 0.1 %.
- Three greedy texts of 300 tokens equal to llama.cpp's but for near ties.
- Neither the share nor the near-tie limit was widened.

Run on 28 December 2026 on an M6, beside llama.cpp b13468. Devstral was run in three parts, so that each fits one turn
on the GPU: steps 512 and 8, then step 1 for two texts each. Each part reports itself as partial and therefore as
failed. Together they cover every step size and text, with no pick that is not accepted.

### Picks and probabilities

No position of any file is "not accepted".

| file | to the batched reading: 512 / 8 / 1 | to the one-token reading: 512 / 8 / 1 | mean log-probability, distance from the one-token reading: 512 / 8 / 1 | llama.cpp's two readings agree |
| --- | --- | --- | --- | --- |
| Devstral Small 2 24B | 98.00 / 98.05 / 98.00 % | 100 / 99.95 / 100 % | 0.000 / 0.001 / 0.002 and 0.001 % | 98.00 % |
| Llama 3.1 8B | 99.10 / 99.10 / 99.15 % | 100 / 100 / 99.95 % | 0.002 / 0.002 / 0.000 % | 99.10 % |
| Qwen3 8B | 99.40 / 99.40 / 99.40 % | 99.95 / 99.95 / 99.95 % | 0.000 / 0.004 / 0.001 % | 99.45 % |
| Qwen2.5 Coder 7B | 99.70 / 99.70 / 99.70 % | 100 / 100 / 100 % | 0.002 / 0.001 / 0.001 % | 99.70 % |

- Devstral's step 1 was run in two halves of 1,000 positions. Its share to the batched reading is the mean of 97.80 and
  98.20 %, and both distances of the mean log-probability are given.
- Devstral is under 99 % against the batched reading, which does not decide: llama.cpp's own two readings differ at 40
  of its 2,000 positions.

### Free texts

Each file wrote the three greedy texts itself, 300 tokens each. All equal llama.cpp's but one: Llama 3.1 8B's story
parts from it at token 127, a near tie.

### Devstral's long text

Devstral scales its queries only from position 8,192 on, which the texts of 500 tokens never reach. So it also reads a
made-up text of 9,000 tokens, past that position.

    scripts/gpu.sh .build/release/dendrite-proof compare --model <file> --long Tests/Fixtures/reference-long-devstral \
        --judge-from 8192 --first-step 256

The positions from 8,192 on are also judged by themselves. One reading begins with a step of 256, so that a later step
crosses 8,192 in its middle: a scale applied to a whole step would show. A control run switches the scale off
(`--without-query-scale`) and has to fail. Run on 29 December 2026.

| reading | equal picks, all 9,000 positions | from 8,192 on (808) | not accepted | mean log-probability, distance: all / from 8,192 | control: equal picks all / from 8,192, not accepted, distance |
| --- | --: | --: | --: | --- | --- |
| 512 a step | 99.97 % | 100 % | 0 | 0.001 / 0.006 % | 99.89 / 99.13 %, 5, 0.211 % |
| 8 a step | 99.98 % | 100 % | 0 | 0.000 / 0.001 % | 99.91 / 99.26 %, 4, 0.212 % |
| 1 a step, from 8,192 | not scored | 100 % | 0 | – / 0.004 % | – / 99.26 %, 4, 0.206 % |
| 512 after a first step of 256 | 99.97 % | 100 % | 0 | 0.001 / 0.006 % | as 512 a step |

- **The judged run passes. The control fails, as it must.** All its picks that are not accepted are at position 8,310 or
  later.
- The control is caught by those picks and by the mean, not by the share of equal picks, which stays over 99 %.
- **Scores are further from llama.cpp on this text than on the short ones.** The median distance from the one-token
  reading is 1.6e-4 to 2.5e-4 against 6e-5, and over 1e-3 at 457 to 581 of the 9,000 positions. llama.cpp's own two
  readings are 40 to 50 times further apart at the median. The cause was not looked for.

### Layer by layer

Each step of layers 0, 1 and the last is held against values captured from llama.cpp, one row at a time, at 1, 5 and
512 rows. The limits are those of the Qwen3.5 attention layer: at 1 and 5 rows 1e-5 before attention and for the
output, 1e-4 for the other steps and the stored keys and values; at 512 rows 2e-3, stored 1e-3. Other multiply paths
against our float path: 1e-3.

**Many steps are over these limits. No limit was widened.** Each such case is marked as a known issue with a bound of
1.15 times what was measured, so that anything that moves it clearly further still fails. There are 56 for Coder, 49
for Qwen3, 67 for Llama and 46 for Devstral, and one more past position 8,000.

| why | where | limit | largest measured: Coder / Qwen3 / Llama / Devstral |
| --- | --- | --- | --- |
| llama.cpp rounds the queries to half before it attends; we keep float | whole layer at 1 and 5 rows, from attention's result on | 1e-4 (output 1e-5) | 3.9e-4 / 5.4e-4 / 6.2e-4 / 3.2e-4 |
| the neural accelerators multiply in half | accelerator paths against the float path, 512 rows | 1e-3 | 2.1e-3 / 2.07e-3 / 1.53e-3 / 1.08e-3 |
| `Float` itself is not good for the limit | Coder only, attention at 1 and 5 rows | 5e-6 | 7.6e-6 |
| llama.cpp's angles at large positions | Devstral only, stored keys at positions 8,000 to 8,300 | 1e-4 | 2.05e-4 |

- **Half queries.** Fed llama.cpp's own queries, rounded the same way, our attention agrees within 5e-6 at few rows and
  1e-4 at 512 (but for Coder's two cases below). Fed llama.cpp's own attention result, the rest of the layer is within
  1e-5.
- **Accelerators' halves.** In the accelerators' own run, each of the 7 matrix products of a layer is within 4.2e-6 of a
  float product of the same input and weights rounded to half. Those millionths grow over a layer. A one-off control, a
  float chain with every product off by 1.5e-6, ends as far apart as the accelerators' layer within a factor of 2 at
  every step but one: Coder's stored keys in layer 0, 3.6 times. The control's code is not committed.
- **`Float`'s limit.** Coder's scores are sums of large terms of both signs (3,027 and 5,194 in the worst rows, against
  about 28 for the others). Against the same attention in `Double`, ours is 6.9e-6 away, llama.cpp 4.1e-6, and plain
  `Float` in the simplest order 1.2e-5.
- **Angles.** llama.cpp makes its angles in `Float`. Ours are made in `Double` for these four files: ours are 6.4e-5
  from `Double`, llama.cpp's 2.05e-4.
- Where llama.cpp's own error against the float path is above 1e-3, a path is held to that instead
  (`PlainCaptureTests.swift`). One case passes only by this, at 1.055e-3.
- Stored keys and values have a second rule: ours within one spacing of halves of llama.cpp's, plus 1e-5 of the row's
  largest. 29 keys of Llama and Devstral are beyond it. In all 29 our value is the one that matches `Double`; llama.cpp's
  is not.

### Large values

llama.cpp's largest input to any matrix over the reference texts was 305 for Devstral, 478 for Llama and 867 for Coder.
Qwen3 8B reaches 14,938,068 at one matrix of its third layer, far over half precision's limit of 65504. So the last
matrix of every feed-forward part (`ffn_down`) scales a row with large values down before the accelerators take it.

### The Qwen3.5 files

`compare` on the 27B IQ4_XS, on the 9B Q8_0 with its guessing layer and on the 4B Q4_K_M gives the same output byte for
byte as before this work. The other two files were not run again.

## Copying

None of the four files has a guessing layer. Instead, a reply can guess that it repeats earlier text, of the prompt or
of itself. Of the latest places where its last two tokens stood (up to eight are looked at), the one with the longest
match is taken, and what followed there is guessed: up to 15 tokens, or 63 after a match of 32 tokens. Where the match
is shorter than three tokens, the last token is first looked for within 16 tokens after the last copy that was right,
as a reply that changes a word of a text goes on there. One step checks all the guesses, and wrong ones are dropped by
forgetting their stored keys. No second model is needed.

These numbers were set from measured round costs: a step over 16 rows costs little more than one over one row, so a
copy is tried early. While a reply is written no time is measured: the guesses depend only on the text and on how many
were right before, so a seed gives the same text again. A credit keeps wrong guesses few. It starts at 3 and holds at
most 12; a round with guesses costs one and each right guess pays three. With no credit left, only a match of four
tokens or more is tried. Each reply starts fresh. Copying is on by default for these files and off for Qwen3.5 files;
`copying: .off`, or `--copy off` on the command line, switches it off. The text is the same either way, except at near
ties.

### The share of copied text

The share of each reply's tokens that lie in a stretch of 8 or more tokens that the request holds too. The replies are
llama.cpp's greedy ones (`copy-replies.json` in each `reference-<name>` folder), and both engines follow them when
timed. Reply length in tokens in brackets.

| reply | Devstral 24B | Llama 3.1 8B | Qwen3 8B | Coder 7B |
| --- | --: | --: | --: | --: |
| rename | 80 % (358) | 90 % (305) | 74 % (361) | 90 % (305) |
| fix a bug | 77 % (435) | 76 % (443) | 61 % (517) | 60 % (545) |
| add a parameter | 65 % (503) | 71 % (427) | 66 % (491) | 68 % (459) |
| translate comments | 70 % (368) | 75 % (351) | 74 % (353) | 75 % (348) |
| correct spelling | 69 % (423) | 88 % (347) | 89 % (347) | 89 % (347) |
| reformat a list | 3 % (592) | 10 % (426) | 63 % (612) | 6 % (580) |
| change names | 89 % (375) | 84 % (380) | 92 % (378) | 85 % (382) |
| quote with one change | 100 % (347) | 99 % (331) | 100 % (345) | 100 % (345) |

**These eight replies were chosen for copying. Ordinary text gains less.**

### How each engine's setting was chosen

Both were chosen on four other prompts (8 to 11). The table has the seconds for those four replies with every setting
tried there: the median of three turns where marked `*`, else one turn. Noisy turns are left out. A dash: not tried on
that file.

- Ours: `planned` is the rule above. `planned:16:16` never takes more than 15 guesses, `planned:0:64` does not look near
  the last copy, `planned:0:16` does neither. `fixed:M:G` takes a match of M tokens and up to G guesses every time.
- llama.cpp: `simple:N:M` and `map-k:N:M` are two of its methods, with a match of N tokens and up to M guesses.

| setting | Devstral 24B | Llama 3.1 8B | Qwen3 8B | Coder 7B |
| --- | --: | --: | --: | --: |
| ours `planned` | 36.84 | 7.63 | 10.79 | 10.42 |
| ours `planned:16:16` | 38.87 | 8.03 | 11.53 | 10.90 |
| ours `planned:0:64` | 39.33 | 8.80 | 12.12 | 11.81 |
| ours `planned:0:16` | 40.69 | 9.22 | 12.72 | 12.25 |
| ours `fixed:2:15` | 43.44 | 9.77 | 13.56 | 12.71 |
| ours `fixed:3:15` | 44.64 | 10.09 | 13.75 | 13.50 |
| llama.cpp `simple:1:7` | – | 20.42 | – | – |
| llama.cpp `simple:2:7` | 62.03 | 14.75 | 18.77 | 17.31 * |
| llama.cpp `simple:2:15` | 60.23 | 14.49 | 19.28 | 18.33 |
| llama.cpp `simple:3:7` | 58.85 | 14.19 | 18.57 | 17.42 |
| llama.cpp `simple:3:15` | 54.12 * | 14.24 * | 18.20 | 18.20 |
| llama.cpp `simple:3:23` | 66.91 | – | – | – |
| llama.cpp `simple:4:7` | 59.08 | – | 19.37 | 18.77 |
| llama.cpp `simple:4:15` | 57.65 | – | 18.28 | 19.05 |
| llama.cpp `map-k:1:7` | – | 19.33 | 24.47 | 22.50 |
| llama.cpp `map-k:2:7` | 58.64 | 14.28 * | 18.33 * | 16.96 * |
| llama.cpp `map-k:2:15` | 55.94 * | 14.56 | 18.61 | 17.86 |
| llama.cpp `map-k:3:7` | 56.72 | 14.41 | 18.74 | 17.56 |
| llama.cpp `map-k:3:15` | 55.80 | 14.24 | 18.04 * | 17.85 |
| llama.cpp `map-k:3:23` | – | – | 21.60 | – |

An earlier run, broken off, tried other settings and an older rule of ours. Among them were longer matches and, on
Qwen2.5 Coder 7B, llama.cpp's `map-k4v` and `mod` methods. No llama.cpp setting in it was faster than the best in this
table.

**llama.cpp's choice was partly made on the timed replies, in its favour.** For each file the two settings that did
best in the first turn on prompts 8 to 11 got two more there. Each of the two then got one turn on the eight timed
replies, and the faster one was used for all turns:

| file | used: seconds | other: seconds |
| --- | --- | --- |
| Devstral Small 2 24B | `map-k:2:15`: 169.83 | `simple:3:15`: 174.35 |
| Llama 3.1 8B | `map-k:2:7`: 46.07 | `simple:3:15`: 48.89 |
| Qwen3 8B | `map-k:2:7`: 49.07 | `map-k:3:15`: 50.77 |
| Qwen2.5 Coder 7B | `map-k:2:7`: 48.47 | `simple:2:7`: 49.68 |

On Devstral, Qwen3 and Llama the one used had the slower median of the two on prompts 8 to 11 (on Llama by 0.3 %).

**Ours is one rule for all four files, and was not chosen on the timed replies.** What it would gain on them was
calculated once, after the rule was fixed and before it was timed, and nothing was changed afterwards.

## Speed beside llama.cpp

A ratio is our tokens per second over llama.cpp's; above 1 we are faster.

### How it was measured

    DENDRITE_MODELS=<folder> scripts/speed-compare.sh DIR write write-2000 write-6000 read-512 read-2000 read-8000
    DENDRITE_MODELS=<folder> scripts/guess-compare.sh DIR tune tune-llama
    DENDRITE_MODELS=<folder> LLAMA_BEST="<name>=<method> ..." scripts/guess-compare.sh DIR copy
    DENDRITE_MODELS=<folder> scripts/guess-compare.sh DIR texts onoff

- M6, release builds, llama.cpp b13468, one process at a time. Run on 29 and 30 December 2026. Plain writing was measured
  again on the evening of the 30th, on a quieter machine, and only those figures are given.
- **Reading and plain writing:** four turns of each engine, each pair of turns in one hold of the GPU, ours first,
  llama.cpp first twice, ours first again. Context 8192, made-up token ids, the same for both. Wall time with the scores
  readable by the CPU. Writing is 200 tokens one at a time. Every reading comes after a rest of 5 s. A set that is noisy
  is run once more, but not one of 8,000 tokens. The writing of the two 27B files is measured in
  the same way beside them (`--files 27b-iq4,27b-q4`), after 512 and 6,000 tokens.
- **Copying:** both engines follow the same fixed greedy text of each of the eight replies, to its end, with at most 63
  guesses a round. Nothing is counted for guesses past the end of the text, and reading the prompt is not counted. Four
  pairs of turns, the eight replies in two halves, a rest of 5 s before each. A figure is total time, llama.cpp's over
  ours, for each pair of turns that share a hold; the median and range are given.
- **llama.cpp's side of copying** is one method at a time, run in our writing loop from its own source files (its
  prebuilt library has none of them). It can chain several methods, which was not tried. Each reply starts with nothing
  learnt. Where a method asks for 64 guesses it gets 63. Its CPU sampler picks each checked row; ours picks on the GPU.
  Its micro-batch is 512 tokens (larger ones were not tried), its cache f16, flash attention on automatic.
- **Copying on beside off:** eleven ordinary replies of up to 200 tokens, ours only, off and on in one hold, six pairs.

**Repeated or left out.** A noisy unit of a run is repeated by the script. The speed units that stayed noisy twice were
run again once: Qwen3 writing with reading of 512 (turn 2), Coder the same (turn 4), Devstral the same (turn 4) and its
reading of 2,000 (turn 4). So were two that ran while another program used a small model: Devstral's reading of 2,000
(turn 1) and Qwen3's (turn 4). All ended clean. Llama's second pair of copying turns was noisy twice while a Swift build
ran, and was repeated once: clean. The series was stopped once because other work left too little memory, and went on
with the same command.

### Reading

Tokens per second, ours / llama.cpp's (median of every run of the clean sets), then the ratio: the median over the four
pairs of turns. The goal of 10 % more is met at every length.

| file | 512 tokens | 2,000 tokens | 8,000 tokens |
| --- | --- | --- | --- |
| Devstral Small 2 24B | 352 / 275, 1.282 | 336 / 264, 1.274 | 293 / 245, 1.206 |
| Llama 3.1 8B | 1023 / 847, 1.194 | 949 / 795, 1.194 | 768 / 676, 1.138 |
| Qwen3 8B | 1039 / 850, 1.212 | 957 / 788, 1.206 | 730 / 647, 1.145 |
| Qwen2.5 Coder 7B | 1105 / 888, 1.245 | 1027 / 827, 1.224 | 861 / 726, 1.185 |

### Plain writing

200 tokens written one at a time after a prompt of 512, 2,000 and 6,000 tokens. The ratio is the median over the four
pairs of turns, with the range of the pairs. **Plain writing is 1 to 5 % faster: not slower, which was the goal, but
under the 10 % wished for.** After 2,000 and 6,000 tokens single pairs of Llama and Qwen3 are level or slightly slower.

| file | after 512 tokens | after 2,000 | after 6,000 |
| --- | --- | --- | --- |
| Devstral Small 2 24B | 1.045 (1.026 to 1.070) | 1.048 (1.042 to 1.052) | 1.032 (1.004 to 1.063) |
| Llama 3.1 8B | 1.035 (1.017 to 1.042) | 1.021 (0.996 to 1.033) | 1.023 (0.964 to 1.032) † |
| Qwen3 8B | 1.043 (1.032 to 1.049) | 1.028 (1.010 to 1.057) | 1.013 (0.993 to 1.036) |
| Qwen2.5 Coder 7B | 1.046 (1.039 to 1.051) | 1.034 (1.017 to 1.039) | 1.054 (1.029 to 1.066) |
| Qwen3.8 27B IQ4_XS, for comparison | 1.070 (1.054 to 1.088) | – | 1.084 (1.040 to 1.098) |
| Qwen3.8 27B Q4_K_M, for comparison | 1.075 (1.050 to 1.089) | – | 1.080 (1.057 to 1.090) |

† Our turns lay 5.8 % apart.

Milliseconds a token, ours / llama.cpp's (median of the four turns' medians), and the weights read per second after 512
tokens. Those are within 3 % of the 27B's, so writing is near the memory's limit. Weights a step are calculated from
the tensor tables.

| file | after 512 tokens | after 2,000 | after 6,000 | weights a step | ours, weights read per second |
| --- | --: | --: | --: | --: | --: |
| Devstral Small 2 24B | 95.26 / 99.70 | 98.37 / 103.02 | 104.49 / 107.89 | 13.95 GB | 146.5 GB/s |
| Llama 3.1 8B | 31.98 / 33.00 | 33.98 / 34.59 | 38.33 / 38.71 | 4.62 GB | 144.5 GB/s |
| Qwen3 8B | 32.99 / 34.37 | 35.01 / 36.08 | 40.22 / 40.77 | 4.67 GB | 141.7 GB/s |
| Qwen2.5 Coder 7B | 30.41 / 31.80 | 31.75 / 32.74 | 33.64 / 35.34 | 4.37 GB | 143.8 GB/s |
| Qwen3.8 27B Q4_K_M | 109.15 / 116.98 | – | 113.36 / 122.04 | 15.82 GB | 145.0 GB/s |

An earlier run, on the night before and with other work on the machine, gave 4.9 to 6.4 % after 512 tokens. Its turns
lay up to 8 % apart, and llama.cpp lost more to the other work than ours did. Reading 512 and 2,000 tokens was measured
again on the quiet machine too: every ratio is within 0.02 of the table above.

**One row, more simdgroups.** A one-token step shares some of its rows among 3 simdgroups. With 8, those rows of the
Q6_K output tables' widths are 2.4 to 3.8 % faster (two turns in a balanced order, none noisy). They are under 0.5 % of
a step, the limit set beforehand, so the table is left as it is for now.

### The two engines do not write the same tokens everywhere

The speed comparison writes 200 tokens after 512 made-up ids. Qwen3 and Coder write the same ones in both engines. Llama
and Devstral part. Both were looked at in untimed runs with the same ids and positions.

- **Llama 3.1 8B** parts at pick 97: a near tie. The two tokens are 1.64e-4 of the best score apart in llama.cpp and
  5.3e-5 in ours.
- **Devstral** parts at its first pick, one of the warm-up (the row after 513 tokens). This is **not a near tie.**
  llama.cpp, reading the prompt in one step, picks one token with a gap of 1.13e-2. Reading one token at a time, it
  picks the token that ours picks, with a gap of 1.25e-3 (ours has the same). The rule of the comparison of answers,
  fixed before these numbers, lets the one-token reading decide, so our pick stands. llama.cpp's own step size moves the
  scores of this row by up to 2 % of the best over the top five of both. Ours is within 0.06 % of llama.cpp's one-token
  reading over the whole vocabulary.

This is one place in one text. It says nothing general about llama.cpp's accuracy.

### Writing with copying

Total time over the eight replies, four clean pairs of turns for every file. The ratio is llama.cpp's time over ours;
the plain writing ratio after 512 tokens is beside it. The goal of 10 % more is met. "Copied" is the share of the tokens that came as
right guesses.

| file | plain writing: ratio | with copying: ours, s | with copying: llama.cpp, s | with copying: ratio, median (range) | copied: ours / llama.cpp | llama.cpp's method |
| --- | --: | --: | --: | --- | --- | --- |
| Devstral Small 2 24B | 1.045 | 467.6 | 683.0 | 1.464 (1.439 to 1.476) | 70.0 / 62.7 % | `map-k:2:15` |
| Llama 3.1 8B | 1.035 | 123.1 | 182.8 | 1.483 (1.469 to 1.504) | 75.1 / 62.5 % | `map-k:2:7` |
| Qwen3 8B | 1.043 | 134.0 | 195.4 | 1.463 (1.437 to 1.471) | 75.6 / 65.6 % | `map-k:2:7` |
| Qwen2.5 Coder 7B | 1.046 | 140.1 | 194.1 | 1.386 (1.378 to 1.390) | 72.0 / 61.0 % | `map-k:2:7` |

Ratio for each reply (our tokens per second over llama.cpp's, the clean turns pooled):

| reply | Devstral 24B | Llama 3.1 8B | Qwen3 8B | Coder 7B |
| --- | --: | --: | --: | --: |
| rename | 1.50 | 1.82 | 1.40 | 1.78 |
| fix a bug | 1.49 | 1.47 | 1.29 | 1.27 |
| add a parameter | 1.32 | 1.30 | 1.30 | 1.30 |
| translate comments | 1.38 | 1.43 | 1.43 | 1.44 |
| correct spelling | 1.48 | 1.82 | 1.87 | 1.84 |
| reformat a list | 1.43 | 1.32 | 1.32 | 1.20 |
| change names | 1.65 | 1.54 | 2.30 | 1.53 |
| quote with one change | 2.70 | 3.05 | 3.13 | 2.90 |

Picks that differ from the followed text, over all turns: ours none of 13,572 (Devstral), 12,008 (Llama), 13,584 (Qwen3)
and 13,212 (Coder); llama.cpp 20, 0, 8 and 4 of the same.

### Ordinary writing with copying on

Our time with copying on over our time with it off: median (range) over six pairs, above 1 it costs. The goal, at most
1 % slower over all replies, is met by every file.

| reply | Devstral 24B | Llama 3.1 8B | Qwen3 8B | Coder 7B |
| --- | --- | --- | --- | --- |
| code | 0.980 (0.960 to 0.990) | 0.975 (0.966 to 0.985) | 0.992 (0.976 to 1.003) | 0.835 (0.830 to 0.838) |
| code editing | 0.804 (0.787 to 0.819) | 0.754 (0.737 to 0.762) | 0.883 (0.878 to 0.891) | 0.683 (0.674 to 0.692) |
| explanation | 0.999 (0.976 to 1.027) | 1.014 (0.999 to 1.041) | 1.014 (1.005 to 1.019) | 0.991 (0.984 to 0.994) |
| story | 1.005 (0.996 to 1.021) | 1.010 (0.996 to 1.022) | 1.013 (0.981 to 1.028) | 1.010 (1.002 to 1.047) |
| structured data | 0.725 (0.724 to 0.739) | 0.659 (0.653 to 0.669) | 0.670 (0.665 to 0.673) | 0.653 (0.642 to 0.676) |
| tool call | 0.580 (0.573 to 0.589) | 0.521 (0.518 to 0.537) | 0.579 (0.560 to 0.616) | 0.563 (0.561 to 0.566) |
| thinking | 0.788 (0.778 to 0.791) † | 0.748 (0.721 to 0.755) | 0.837 (0.821 to 0.854) | 0.924 (0.908 to 0.943) |
| German | 0.972 (0.965 to 0.984) † | 0.898 (0.892 to 0.905) | 0.904 (0.895 to 0.913) | 0.732 (0.726 to 0.742) |
| Spanish | 1.011 (0.995 to 1.017) † | 0.983 (0.970 to 1.001) | 0.997 (0.986 to 0.999) | 1.006 (0.994 to 1.008) |
| Japanese | 0.900 (0.889 to 0.906) | 0.887 (0.884 to 0.894) | 0.808 (0.804 to 0.829) | 0.761 (0.739 to 0.773) |
| Chinese | 0.935 (0.927 to 0.956) | 0.982 (0.973 to 0.998) | 0.953 (0.934 to 0.960) | 0.920 (0.887 to 0.924) |
| **all replies** | 0.882 (0.874 to 0.887) † | 0.858 (0.850 to 0.864) | 0.876 (0.875 to 0.878) | 0.825 (0.823 to 0.826) |

† Five pairs: one unit stayed noisy twice and was left out.

By the median, a story costs 0.5 to 1.3 % and an explanation at most 1.4 %. Devstral's Spanish reply, 1.011, is one
reply just over 1 %.

### Memory

Allocated in Metal with a context of 8192 while following the eight replies, ours / llama.cpp. Ours holds a little more
on two files and a little less on the other two.

| file | allocated in Metal |
| --- | --- |
| Devstral Small 2 24B | 15.67 / 15.58 GB |
| Llama 3.1 8B | 6.35 / 5.96 GB |
| Qwen3 8B | 6.10 / 6.20 GB |
| Qwen2.5 Coder 7B | 5.10 / 5.16 GB |

Devstral stores about 164 KB for each token of the context (calculated): 1.3 GB at 8,000 tokens, 5.2 GB at 32,000.

## What was not tried

- Only one chip, an M6, and no newer llama.cpp.
- Near relatives of the four files, among them Mistral Small 3.2 24B and Ministral 3 14B.
- Pictures, which Devstral can take with a second file.
- Separate guessing models.
- llama.cpp with several copying methods chained, its sampling on the GPU (`--backend-sampling`), or a micro-batch over
  512.
- Sampled replies with copying: every speed figure is for greedy text.

## Open

- Why the scores on Devstral's long text are further from llama.cpp than on the short texts.
- The layer-by-layer cases over their limits stay known issues.
