# More Qwen models: results

**Four more files run: Qwen3.8 27B Q4_K_M and Qwen3.5 9B Q8_0 (with and without its guessing layer) and 4B Q4_K_M.**
They give llama.cpp's answers within the limits the 27B IQ4_XS file has to meet. Some layer-by-layer limits had to be
widened for them, and three checks are judged against llama.cpp reading one token at a time
([why](#why-one-row-readings-decide)). On an M6, beside llama.cpp b13468:

- Reading a prompt of 512 to 8,000 tokens is 19 to 34 % faster.
- Writing without guessing is only 3.9 to 6.8 % faster. It is near the memory's limit.
- Writing with a guessing layer, both engines guessing, is 58 % faster on the 9B Q8_0 and 26 % on the 27B Q4_K_M
  (29 % in the first run).
- The 27B IQ4_XS's checks of guesses are **not shown to be within the 1 % limit, and there is no sign of a loss**
  ([below](#the-27b-iq4_xs-file-before-and-after)).

## What runs

| file | formats | guessing layer |
| --- | --- | --- |
| Qwen3.8 27B IQ4_XS (as before) | IQ4_XS, Q5_K, Q6_K | yes |
| Qwen3.8 27B Q4_K_M | Q4_K for nearly everything, also the word table; output table Q6_K | yes |
| Qwen3.5 9B Q8_0 | Q8_0 for all matrices, also word and output table | no |
| Qwen3.5 9B Q8_0 with guessing | the same, but the output table in BF16 | yes |
| Qwen3.5 4B Q4_K_M | Q4_K, Q5_K, Q6_K, Q8_0; no output table, the word table (Q6_K) scores | no |

- The 27B has 24 attention heads and 48 delta-net value heads, the 9B and 4B 16 and 32. A model's counts are compiled
  into its kernels. For the 27B the compiled attention, rotary and delta-net kernels are the same as before.
- Quick scoring of guesses now takes a BF16 output table as well as Q6_K. A file with another table guesses with the
  full one.
- Other head counts and formats are refused with an error. A file with one of the two tried pairs of head counts is
  accepted whatever its width and layer count, but other widths and layer counts are untried.

## The same answers as llama.cpp

### How it was checked

    scripts/gpu.sh .build/release/dendrite-proof compare --dir Tests/Fixtures/reference-<name> --steps 512,8,1

- Four made-up texts of 500 tokens, read from an empty model in steps of 512, 8 and 1 tokens, every row scored, beside
  llama.cpp's readings at 512 and at 1 token a step. Three greedy texts of 300 tokens.
- The limits: at least 99 % equal top picks against each reading; another pick is accepted if it is either reading's, or
  a near tie (less than 1e-3 of the largest score behind); mean log-probability within 0.1 % of the one-token reading.
- With a guessing layer also: guesses scored with the full table, at least 99 % equal and every difference a near tie;
  and replies with guessing beside plain ones.
- Each operation and layer against llama.cpp's captured values, and the whole model's layers and scores.

The picks, probabilities, greedy texts and guesses with full scoring below are from runs at df81d4f (26 December), on all
five files, and all passed; so are the 27B Q4_K_M's replies with and without guessing. The layer-by-layer checks and the
9B's replies with and without guessing were run on earlier commits and not repeated there.

### Picks and probabilities

Equal top picks, of 2,000 positions for each step size. No position of any file is "not accepted". The greedy texts
are llama.cpp's, except two of the 27B Q4_K_M's, which part from it at a near tie (tokens 83 and 176, accepted).

| file | to the batched reading: 512 / 8 / 1 | to the one-token reading: 512 / 8 / 1 | mean log-probability, distance from the one-token reading: 512 / 8 / 1 | llama.cpp's two readings agree |
| --- | --- | --- | --- | --- |
| 27B Q4_K_M | 99.45 / 99.40 / 99.45 % | 100 / 99.95 / 100 % | 0.007 / 0.008 / 0.001 % | 99.45 % |
| 9B Q8_0 | 99.90 / 99.90 / 99.90 % | 100 / 100 / 100 % | 0.004 / 0.001 / 0.000 % | 99.90 % |
| 9B Q8_0, guessing layer | 99.90 / 99.95 / 99.95 % | 99.95 / 100 / 100 % | 0.003 / 0.002 / 0.000 % | 99.95 % |
| 4B Q4_K_M | 99.05 / 99.10 / 99.10 % | 99.95 / 100 / 100 % | 0.004 / 0.002 / 0.000 % | 99.10 % |

- The 4B passes the 99 % limit by little against the batched reading, because llama.cpp's own two readings differ at 18
  of the 2,000 positions of the stored readings.
- On the 4B's `data` text alone, llama.cpp's two mean log-probabilities are 0.81 % apart. The 0.1 % limit is over all
  four texts together.
- The 27B IQ4_XS file passes: 99.85 % equal picks against the batched reading and 100 % against the one-token one at
  every step size, the greedy texts equal llama.cpp's, and 1,038 of 1,039 guesses, the other a near tie. Its mean
  log-probability is 0.034 / 0.008 / 0.000 % from the one-token reading. The build from before this work
  gives the same output line for line, picks and scores included: this work changed neither.

### Guesses

| file | guesses with full scoring equal to llama.cpp's | replies with and without guessing | guesses kept, full / quick scoring |
| --- | --- | --- | --- |
| 9B Q8_0 | 1,040 of 1,040 | 25 equal, 1 near tie (both heads) | 41.5 / 41.5 % |
| 27B Q4_K_M | 1,037 of 1,038, the other a near tie (one-token reading) | 25 equal, 1 near tie (both heads) | 48.71 / 48.66 % |

- **The 27B Q4_K_M fails against llama.cpp's ordinary guesses:** 1,031 of 1,036, with four differences that are not near
  ties. It passes against llama.cpp taking both the model's and the guessing layer's steps one token at a time, where all
  four are gone. That reading decides.
- Replies with and without guessing were compared with 4 guesses a round, so that both scorings draft the same number.
- **The goal that quick scoring keeps within 1 point of full scoring is met on both files.** On the 27B Q4_K_M full
  scoring kept 3,002 of 6,163 guesses and quick scoring 3,001 of 6,167, 0.05 points apart.

### Why one-row readings decide

llama.cpp's Metal kernels for many rows do not compute a Q4_K product the way its one-row kernel does. They unpack half
of each block's weights with an intermediate value rounded to half precision, where it is too small to be a normal
number. On two matrices of one layer of the 4B:

- At five rows llama.cpp is 3.7e-3 and 9.0e-3 from the product in float arithmetic; at one row 1.8e-7.
- Weights unpacked by llama.cpp's own unpacker, with that rounding applied and multiplied in float, give its five-row
  products to 2.0e-7 and 3.2e-7.

So a captured many-row reading of a Q4_K file is not a true reference. For the four new files:

- The layer-by-layer checks use captures made with llama.cpp taking every token by itself. With them every whole-model
  layer and score check passes, and every check of a many-row step against llama.cpp.
- The 27B Q4_K_M's guesses are judged the same way. llama.cpp's ordinary guesses are kept and reported beside them.
- The answer comparison above is unchanged: it is held against both readings.
- The 27B IQ4_XS keeps its captures and limits.

llama.cpp's Metal lookup of a Q4_K word table also differs from its CPU lookup, by 0.5 % of the norm on the 27B. The
references use the CPU's numbers, which Dendrite equals.

### Limits that were widened

With the one-row captures, some checks still failed. These failures are our own half-precision arithmetic (and
llama.cpp rounding the attention query to half), not llama.cpp's many-row kernels. No cheap change on our side was
found. The limits were raised for the new files only; no limit on answers or on the whole model changed.

| check | old limit | new limit | largest measured |
| --- | --: | --: | --: |
| layer 3 output, 1 and 5 rows, against llama.cpp | 1e-5 | 3e-5 (4B), 2e-5 (9B) | 2.6e-5 |
| other multiply paths against float, 512 rows | 1e-3 | 1.3e-3 (27B Q4_K_M), 1.6e-3 (9B), 1.4e-3 (9B guessing) | 1.50e-3 |
| delta-net from empty against float | 1e-3 | 1.2e-3 (4B, 9B) | 1.13e-3 |
| guessing layer's head norm against float | 1e-3 | 1.1e-3 (9B guessing) | 1.02e-3 |

**The 27B IQ4_XS is over 1e-3 too.** With exact captures its forced multiply paths are 1.08e-3 to 1.24e-3 from float. Its
check passes because it keeps its many-row captures, and llama.cpp's own error in them widens what the check allows (the
larger of 1e-3 and llama.cpp's error, `CaptureTests.swift`). Its limit did not move.

**Half-precision range.** The largest captured activation looked at was 476 (27B IQ4_XS), 462 (27B Q4_K_M), 224 (9B
Q8_0), 192 (9B with guessing) and 61 (4B), against half precision's limit of 65504. Only selected layers were covered.

## Speed beside llama.cpp

### How it was measured

    DENDRITE_MODELS=<folder> scripts/speed-compare.sh --files 27b-q4,9b-q8,9b-q8-mtp,4b-q4 DIR write check read-512 read-2000 read-8000
    .build/release/dendrite-proof speed-summary --file DIR/<name>.speed.raw
    scripts/guess-compare.sh RAW
    .build/release/dendrite-proof guess-summary --file RAW

- The first command is the script's form today. It writes a raw file for each model and runs four turns an engine. The
  figures here were made with its older form: one raw file and one model at a time, and for writing and checks two turns
  an engine.
- M6, 25 and 26 December 2026, code at 8cf52d5, release builds, llama.cpp b13468. Later commits change tests, the
  measuring and checking tools, comments and two details of loading a model, but no kernel's arithmetic.
- One process at a time, engines in turns, context 8192, made-up tokens for reading and writing. No guessing model in
  `speed-compare.sh`.
- Wall time with the scores readable by the CPU. A ratio is our tokens per second over llama.cpp's.
- Writing is the mean of each turn's steps (200 tokens a turn, two turns an engine; the 9B Q8_0 differs, below). Reading
  is the median of every run.
- Both engines wrote the same 200 tokens in every file. The thermal state read 0 throughout.
- Noisy sets were run again, and the figures here are from the latest run. Where the first run was higher, it is given.

**What the noise handling hides.** `speed` runs a noisy set once more and **keeps the quietest repeat**, for both
engines. A slow state of the machine is therefore understated. The Mac at times had **two speeds about 10 % apart**, for
both engines. The cause was not found.

A **†** marks a figure that is still noisy.

### Reading and writing

| file | reading 512 | reading 2,000 | reading 8,000 | plain writing |
| --- | --: | --: | --: | --: |
| 27B Q4_K_M | 303.7 / 227.0 tok/s, +34 % | 294.3 / 219.6, +34 % | 272.2 / 211.5, +29 % † | 110.5 / 118.0 ms, +6.8 % |
| 9B Q8_0 | 984.5 / 806.2, +22 % | 951.0 / 783.8, +21 % | 902.1 / 756.5, +19 % | 54.84 / 57.50 ms, +4.9 % |
| 9B Q8_0, guessing layer loaded by neither | 972.3 / 794.5, +22 % | 938.3 / 767.8, +22 % † | 889.4 / 748.1, +19 % | 63.35 / 65.85 ms, +3.9 % |
| 4B Q4_K_M | 1,688 / 1,315, +28 % † | 1,622 / 1,267, +28 % | 1,477 / 1,187, +24 % | 20.24 / 21.27 ms, +5.1 % |

Each cell is ours / llama.cpp's. "+" is more tokens per second.

- **Reading meets the goal of 10 % on every file and length.** The smallest lead of any single turn is 18 %.
- **Plain writing is under 10 % faster on every file.** The design asks only that it is not slower, which holds. For the
  4B and the 9B without guessing this is all their writing.
- **First runs of reading were partly higher** and are not the figures to quote: 27B Q4_K_M 512 tokens +47 % and 8,000
  +30 %; 9B Q8_0 +28 / +26 / +21 %; 9B with guessing layer +26 / +25 / +20 %; 4B 2,000 +32 % and 8,000 +26 %. Their turns
  were up to 17 % apart, and two holds ran beside a Swift build.
- The † readings: the 27B's 8,000 tokens had turns 3.7 % (ours) and 6.4 % (llama.cpp's) apart and is never run again
  by the tool. In the other two a set was spread over 5 %, with turns within 1.1 %.
- **9B Q8_0 plain writing** is from 8 turns in the order l o o l o l l o (l llama.cpp, o ours), 200 tokens each:

  | | ours, mean (median) | llama.cpp, mean (median) | ours faster by, mean (median) |
  | --- | --: | --: | --: |
  | 8 balanced turns | 54.84 (54.63) ms | 57.50 (57.33) ms | 4.9 % (4.9 %) |
  | first run, 2 turns an engine | 58.50 (56.80) ms | 59.37 (58.80) ms | 1.5 % (3.5 %) |

  In the first run our steps ran at two speeds, about 56 and 63 ms (means of blocks of 20 steps). The 8 turns had no slow
  step in either engine, so a passing state of the machine is the likely reason (inferred).
- The other first run of writing was lower: the 4B +4.5 %.

A check of guesses (one step of 5 or 8 rows, with 1 or all kept), which the design sets no goal for:

| file | ours faster by | first run |
| --- | --: | --: |
| 27B Q4_K_M | 8 to 10 % | 7 to 10 % |
| 9B Q8_0 | 5 to 7 % | 8 to 11 % |
| 9B Q8_0, guessing layer | 5 to 6 % | 6 to 8 % |
| 4B Q4_K_M | 4 to 7 % | 5 to 9 % |

### Plain writing is near the memory's limit

A step of one token has to read nearly all the weights, so the memory sets a floor. The GPU reads at about 165 GB/s on
this chip ([measured](proof-results.md)).

| file | weights a step (calculated) | step, ms (measured) | GB/s (calculated) | GPU time, ms (measured) | least time at 165 GB/s, with the delta-net state (calculated) | GPU time above that (calculated) |
| --- | --: | --: | --: | --: | --: | --: |
| 27B IQ4_XS | 14.40 GB | 97.8 (GPU) | 147 | 97.8 | 89.1 ms | 10 % |
| 27B Q4_K_M | 15.82 GB | 110.38 | 143 | 109.55 | 97.7 ms | 12 % |
| 9B Q8_0 | 8.44 GB | 54.60 | 155 | 54.19 | 51.8 ms | 5 % |
| 9B Q8_0, guessing layer | 9.39 GB | 63.06 | 149 | 62.54 | 57.5 ms | 9 % |
| 4B Q4_K_M | 2.73 GB | 20.19 | 135 | 19.31 | 17.2 ms | 13 % |

Medians. Weights a step are summed from the tensor table (the 27B Q4_K_M's from Metal's allocation). The 27B IQ4_XS
row is GPU time of the build after this work.

A study of where the rest goes (reading the code and these raw files; nothing was built for it) finds **little left**: no
real kernel reaches the floor, about 1 to 3 % looks reachable (an estimate, nothing tried), and 10 % over llama.cpp in
plain writing is not reachable by those means. Guessing is what gives more. Outside GPU time, the CPU's side of a step was
slow at times, costing up to 3 % of a token (measured; cause not known).

**Four simdgroups instead of 8** for one row of 4096-wide tables was tried, because half the threads of the 8 have no
work there. On the 9B Q8_0 it was **1.7 % slower** (GPU 55.44 against 54.52 ms, 8 turns in turn about, no overlap), so 8
stay. The 4B was not timed.

### Writing with guessing: 9B Q8_0

Both engines follow the same recorded replies (llama.cpp's), 199 timed tokens each, with the same planner of 0 to 7
guesses a round. Dendrite scores its guesses quickly, llama.cpp with the full table. Eleven kinds of reply, greedy and
with the chat settings, each twice by each engine. A figure is all tokens over all seconds.

| | Dendrite | llama.cpp | ratio | first run |
| --- | --: | --: | --: | --: |
| guessing, greedy, 11 replies twice | 134.2 s | 217.4 s | 1.62 | 1.62 |
| guessing, chat settings, 11 replies twice | 144.9 s | 224.7 s | 1.55 | 1.54 |
| **guessing, all** | **279.1 s** | **442.1 s** | **1.58** | 1.58 |
| no guessing, 3 replies, both modes, twice | 150.1 s | 156.6 s | 1.04 | not repeated |

**The goal of 10 % is met: 58 % more tokens per second.** One hold of sampled replies ran beside a Swift build and was
run again.

| reply | greedy: Dendrite | llama.cpp | ratio | sampled: Dendrite | llama.cpp | ratio |
| --- | --: | --: | --: | --: | --: | --: |
| code | 36.3 | 20.7 | 1.75 | 30.3 | 19.8 | 1.53 |
| code editing | 48.9 | 26.5 | 1.85 † | 36.4 | 22.6 | 1.61 |
| explanation | 30.6 | 19.6 | 1.56 † | 24.7 | 17.4 | 1.42 † |
| story | 25.3 | 16.8 | 1.51 † | 26.4 | 18.0 | 1.47 † |
| structured data | 49.8 | 27.7 | 1.79 | 52.4 | 24.9 | 2.10 † |
| tool call | 57.9 | 28.6 | 2.02 † | 58.0 | 26.4 | 2.20 † |
| thinking | 50.6 | 26.6 | 1.91 † | 47.5 | 27.2 | 1.74 |
| German | 27.6 | 17.8 | 1.55 | 23.0 | 16.2 | 1.42 |
| Spanish | 22.8 | 15.2 | 1.50 † | 24.8 | 16.7 | 1.49 |
| Japanese | 24.0 | 16.1 | 1.50 † | 23.2 | 16.2 | 1.43 |
| Chinese | 26.3 | 17.6 | 1.49 † | 24.4 | 17.1 | 1.43 |

Tokens per second. † here: the two turns of an engine were more than 5 % apart. These lines were not run again.

| a round with | Dendrite: guessing, check, round | llama.cpp: guessing, check, round |
| --- | --: | --: |
| 3 guesses | 9.0, 73.2, 82.7 ms | 49.2, 77.9, 129.2 ms |
| 5 guesses | 14.8, 74.1, 89.5 ms | 78.9, 76.5, 157.3 ms |

Medians. llama.cpp kept a larger share of its guesses (54.8 % against 39.5 %) and made fewer a round, so Dendrite does less
for each token kept.

### Writing with guessing: 27B Q4_K_M

Measured the same way as the 9B's. The four greedy holds were all run again; the sampled ones were not.

| | Dendrite | llama.cpp | ratio | first run |
| --- | --: | --: | --: | --: |
| guessing, greedy, 11 replies twice | 224.5 s | 282.8 s | 1.26 | 1.31 |
| guessing, chat settings, 11 replies twice | 222.4 s | 281.1 s | 1.26 | not repeated |
| **guessing, all** | **446.9 s** | **563.9 s** | **1.26** | 1.29 |
| no guessing, 3 replies, both modes, twice | 261.4 s | 276.1 s | 1.06 | not repeated |

**The goal of 10 % on the total is met: 26 % more tokens per second (29 % in the first run).**

**Why the two runs differ.** In the first run, llama.cpp's two turns of two greedy replies were 37 to 39 % apart, which
made those lines +107 % and +80 %; repeated they are +61 % and +43 %. No step was slow: the planner chose other depths (how
many guesses in a round) in one turn, and the time of a check and of a draft at a given depth was normal. The same makes
single lines move: structured data still has turns 25 % (llama.cpp) and 14 % (ours) apart.

| reply | greedy: Dendrite | llama.cpp | ratio | sampled: Dendrite | llama.cpp | ratio |
| --- | --: | --: | --: | --: | --: | --: |
| code | 25.0 | 18.4 | 1.36 | 26.8 | 17.9 | 1.50 † |
| code editing | 33.2 | 23.3 | 1.43 | 32.6 | 22.7 | 1.44 |
| explanation | 18.3 | 14.3 | 1.28 † | 19.6 | 17.1 | 1.15 |
| story | 12.6 | 10.7 | 1.18 † | 14.1 | 11.5 | 1.23 |
| structured data | 34.2 | 21.2 | 1.61 † | 39.2 | 24.5 | 1.60 |
| tool call | 42.1 | 29.4 | 1.43 † | 37.5 | 25.6 | 1.46 † |
| thinking | 29.1 | 19.9 | 1.47 | 29.9 | 20.0 | 1.49 † |
| German | 14.6 | 11.8 | 1.24 | 14.4 | 12.2 | 1.18 |
| Spanish | 15.8 | 12.7 | 1.24 † | 14.0 | 11.5 | 1.22 |
| Japanese | 13.4 | 12.6 | **1.06** † | 13.9 | 12.4 | 1.12 † |
| Chinese | 14.5 | 12.6 | 1.15 | 14.1 | 12.3 | 1.15 |

Tokens per second. † as above.

- **The weakest line is greedy Japanese, 1.06** (1.16 in the first run), below 10 % on its own. llama.cpp kept 57 % of its
  guesses there against 36 % the first time; ours kept 23 %. The goal is on the total.

| a round with | Dendrite: guessing, check, round | llama.cpp: guessing, check, round |
| --- | --: | --: |
| 3 guesses | 10.0, 139.2, 149.8 ms | 31.1, 146.2, 179.3 ms |
| 5 guesses | 16.6, 139.6, 156.7 ms | 50.3, 148.6, 201.3 ms |

Medians. Over all replies llama.cpp kept 52 % of its guesses, Dendrite 37 %.

### Memory

| file | allocated in Metal: ours / llama.cpp | counted to the process: ours / llama.cpp |
| --- | --: | --: |
| 27B Q4_K_M | 16.9 / 17.1 GB | 1.56 / 0.90 GB |
| 9B Q8_0 | 9.0 / 9.3 GB | 1.06 / 0.50 GB |
| 9B Q8_0, guessing layer not loaded | 10.0 / 10.2 GB | 1.06 / 0.50 GB |
| the same, guessing (after the last reply) | 10.4 / 10.6 GB | 1.25 / 0.62 to 0.65 GB |
| 27B Q4_K_M, guessing (after the last reply) | 17.4 / 17.4 GB | 1.79 / 1.07 to 1.10 GB |
| 4B Q4_K_M | 3.3 / 3.6 GB | 1.01 / 0.50 GB |

Every row but the two guessing ones is after loading, with a context of 8192. Pages of the model file that are only mapped and clean are
likely not in the second figure. **We allocate a little less in Metal, but the process is counted 0.5 to 0.7 GB more.**

## The 27B IQ4_XS file, before and after

The design asks for the same picks and at most 1 % longer GPU time for steps of 1, 5, 8 and 512 rows and for a guess. The
picks and scores are the same: the build from before this work gives the same `compare` output, line for line. **The checks of 5 and 8 rows are not shown to be within that
limit, and there is no sign of a loss.** By the rule below the question is undecided.

`speed --part write,check`, GPU time, 16 turns of each build. A turn's figure is the mean of the medians of the four check
cases (5 or 8 rows, 1 or all kept). The rule was fixed beforehand: the limit is met only if the whole 95 % range is under
+1 %, a loss is shown if the whole range is above 0, and anything else is undecided. It was measured in two sets, because
the first was undecided. Each set is turns in the order a b b a b a a b and again with the letters swapped.

| turns | checks, after over before | 95 % range | writing, after over before | 95 % range |
| --- | --: | --- | --: | --- |
| first set (8 a build) | -0.84 % | -2.87 to +1.20 % | -0.27 % | -0.89 to +0.36 % |
| second set (8 a build) | +0.41 % | -1.57 to +2.39 % | +0.30 % | -0.60 to +1.19 % |
| **all (16 a build)** | **-0.21 %** | **-1.56 to +1.14 %** | +0.02 % | -0.51 to +0.54 % |

- **Undecided:** the range is not wholly under +1 % (its upper end is 0.14 over), and not above 0.
- The mean of the four cases was 121.86 ms after and 122.12 ms before. Each case alone differs by -0.18 to -0.25 %.
- The range stays wide because turns of *both* builds fall at about 119 or 124 ms.
- An earlier measurement (8 turns, with "after" always in the middle of the order) showed the checks 1.6 to 2.3 % longer.
  That was not reproduced.
- The compiled few-row kernel was compared before and after: the ordering kernel and the reading of weights are equal, and
  the multiply differs only in that one helper stays a separate function (forced inline, both have the same count of every
  kind of instruction, with one block in another place). Whether the GPU compiler inlines the helper was not checked.

The other steps and the guess, from an earlier series: median of 4 turns of each build, in the order before, after, after,
before, twice.

| what | before | after | difference |
| --- | --: | --: | --: |
| step of 1 row, writing | 97.20 ms | 97.39 ms | +0.2 % |
| step of 5 rows, all scored, no guessing layer | 119.87 ms | 119.07 ms | -0.7 % |
| step of 512 rows | 1750.8 ms | 1746.2 ms | -0.3 % |
| whole guess | 1.178 ms | 1.180 ms | +0.2 % |

The turns of one build spread by 1 to 3 % here (up to 8.5 % for 512 rows), so they do not agree within 1 % as the design
asks. No line shows ours over 1 % longer by more than that spread.

## What was not tried

- **Only one chip, an M6.** On a chip that lays out BF16 differently, the few-row path (2 to 16 rows) would be off for
  every format, the 27B IQ4_XS included: slower, not wrong (from the code, untried).
- The cost of a pause (`speed --part pause`) was not measured.
- Newer builds of llama.cpp, and long contexts on the new files.

## Open

- The 27B IQ4_XS's checks of 5 and 8 rows: not shown to be within 1 %, above.
- The cause of the Mac's two speeds.
- Three reading figures and some single replies stay noisy (†).
- Four simdgroups on the 4B was not timed.
- llama.cpp's many-row rounding is shown for two matrices of the 4B. It was not reported to llama.cpp.
- llama.cpp's ordinary guesses still fail on the 27B Q4_K_M.
- Half-precision arithmetic leaves single rows up to 1.5e-3 from float on the new files (the 27B IQ4_XS: 1.2e-3).

## After this work: one-token steps

One change to plain writing, made after all the figures above, which are left as they were measured.

For one token, a row of a Q5_K or Q6_K matrix is now shared among eight simdgroups instead of three (six for Q5_K at
4096 inputs) at the widths where that was faster. Measured on an M6 with `dendrite-proof matmul --path row` on one
matrix, the old and the new number in turns (old, new, new, old, new, old, old, new), GPU time, mean of four turns; no
turn of one overlapped a turn of the other:

| matrix | type, inputs | three | new | change |
| --- | --- | --: | --: | --: |
| Qwen3.5 4B, `attn_qkv` | Q5_K, 2560 | 0.0943 ms | 0.0890 ms (8) | -5.7 % |
| Qwen3.5 4B, `ssm_out` | Q5_K, 4096 | 0.0493 ms | 0.0474 ms (6) | -3.9 % |
| Qwen3.5 4B, `ffn_down` | Q6_K, 9216 | 0.1259 ms | 0.1219 ms (8) | -3.2 % |
| Qwen3.8 27B Q4_K_M, `ffn_down` | Q6_K, 17408 | 0.473 ms | 0.458 ms (8) | -3.3 % |

Q6_K at 2560 gained 1.2 %, too little to change. IQ4_XS and every width of 5120 are as before.

In a whole token of the 4B Q4_K_M file the gain is about 1 %, at the edge of what the timing can tell
(`dendrite-proof speed --part write`, the same 200 tokens from both, two runs of eight turns: GPU time -0.7 % and
-1.1 %). The whole token of the 27B file was not timed.

The order in which a row is added up depends on the split, so the last bits of answers from the 4B Q4_K_M and 27B
Q4_K_M files differ from before. `dendrite-proof compare --steps 512,8,1` passes on both, with the same shares of equal
picks as before.
