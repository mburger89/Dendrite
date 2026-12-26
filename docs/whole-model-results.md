# The whole model: results

## The same answers as llama.cpp (Task 3)

**Every limit passes,** here and on a longer text ([below](#deep-into-a-context)). The top pick is the same as llama.cpp's at 99.85 % or more of 2,000 positions against each of its
two readings, at all three step sizes, and every position with another pick is accepted. The three greedy texts that
Dendrite wrote itself, 300 tokens each, are llama.cpp's token for token.

### How it was measured

    scripts/gpu.sh --limit 12 .build/release/dendrite-proof compare --dir Tests/Fixtures/reference --steps 512,8,1

with `DENDRITE_MODEL` naming the Qwen3.8 27B IQ4_XS file, on an M6, one run. llama.cpp's answers, and what each file
holds, are described in `Tests/Fixtures/reference/README.md`. The tables below are the ones the command printed.

They are from the code at 7c7f327. The comparison was run again with the same reference after each later change to what
computes the answers, and passed: many rows of attention on the accelerators (8a45195), Metal holding fewer tensors and
keeping the model resident (50a2211), and the row kernel's three simdgroups to an output (d872507). It passed once more
after the fixes of the final review (8e05e54). The tables were not replaced by those runs' figures.

- Each text's committed 500 token ids are read from an empty model in steps of 512, 8 and 1 tokens, with every row scored.
  The tokenizer gives the same ids for all four texts. A text of 500 tokens in steps of 512 is a single step, so no
  boundary between two steps of 512 is crossed here.
- The limits: at least 99 % equal top picks against each reading; a different pick is accepted if it is the pick of either
  reading, or if in at least one reading it is less than 1e-3 of the largest score's size behind that reading's pick (a
  token outside a reading's five best has no known gap there); the mean log-probability over all texts within 0.1 % of the
  one-token-at-a-time reading.
- Greedy, two runs of each of the three prompts, both reading the prompt in one step and then one token at a time:
  - written freely: the token the GPU picks is fed back, for 300 tokens or to the end of the text. It shows what Dendrite
    writes, and judges the first position where that leaves llama.cpp's text.
  - fed: llama.cpp's written tokens are fed, whatever Dendrite picks. It compares the pick at all 900 positions, so that a
    late difference would not be hidden behind an early one. It does not show by itself what Dendrite would write.
- In the texts and in both greedy runs, a row where the token the GPU names best is not the best of its scores fails the
  run. There was none.

### Picks and mean log-probability

| step | equal to the batched reading | equal to the single reading | positions with another pick | not accepted | mean log-probability, distance from the single reading |
| --- | --- | --- | --- | --- | --- |
| 512 | 99.85 % | 99.90 % | 4 | 0 | 0.013 % |
| 8 | 99.85 % | 100.00 % | 3 | 0 | 0.007 % |
| 1 | 99.85 % | 100.00 % | 3 | 0 | 0.002 % |

A later build gives 3 other picks at every step size and distances of 0.034 / 0.008 / 0.000 % (512 / 8 / 1), see
[more Qwen models](smaller-qwen-results.md). The figures here are those of the earlier build.

| step | text | Dendrite | llama.cpp batched | llama.cpp single |
| --- | --- | --- | --- | --- |
| 512 | code | -0.644902 | -0.644883 | -0.644918 |
| 512 | english | -1.939257 | -1.939229 | -1.939131 |
| 512 | german | -1.696348 | -1.696258 | -1.696303 |
| 512 | data | -1.307668 | -1.309604 | -1.308569 |
| 512 | all | -1.397043 | -1.397494 | -1.397230 |
| 8 | code | -0.644908 | -0.644883 | -0.644918 |
| 8 | english | -1.939189 | -1.939229 | -1.939131 |
| 8 | german | -1.696331 | -1.696258 | -1.696303 |
| 8 | data | -1.308888 | -1.309604 | -1.308569 |
| 8 | all | -1.397329 | -1.397494 | -1.397230 |
| 1 | code | -0.644923 | -0.644883 | -0.644918 |
| 1 | english | -1.939133 | -1.939229 | -1.939131 |
| 1 | german | -1.696306 | -1.696258 | -1.696303 |
| 1 | data | -1.308457 | -1.309604 | -1.308569 |
| 1 | all | -1.397205 | -1.397494 | -1.397230 |

### Greedy

| text | run | positions | first difference from llama.cpp's text | positions with another pick | not accepted |
| --- | --- | --- | --- | --- | --- |
| code | written freely by Dendrite | 300 | none | 0 | 0 |
| code | fed llama.cpp's written tokens | 300 | none | 0 | 0 |
| story | written freely by Dendrite | 300 | none | 0 | 0 |
| story | fed llama.cpp's written tokens | 300 | none | 0 | 0 |
| german | written freely by Dendrite | 300 | none | 0 | 0 |
| german | fed llama.cpp's written tokens | 300 | none | 0 | 0 |

No position of either run has another pick than llama.cpp's, written or replayed.

### The positions of the texts with another pick

All of them: four positions, ten entries over the three step sizes. "Batched" and "single" are llama.cpp's two readings;
the gap is how far behind its own pick a reading has Dendrite's.

| step | text, position | Dendrite's pick | pick: batched / single | Dendrite's scores: its pick / batched's / single's | batched's scores: its pick / Dendrite's, gap | single's scores: its pick / Dendrite's, gap | accepted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | english 344 | 11 `","` | 424 `" it"` / 11 `","` | 22.057415 / 22.057251 / 22.057415 | 22.055498 / 22.054188, 5.94e-05 | 22.059748 / 22.059748, 0.00e+00 | accepted |
| 512 | english 475 | 780 `" his"` | 5289 `" average"` / 5289 `" average"` | 21.226868 / 21.22608 / 21.22608 | 21.224594 / 21.22376, 3.93e-05 | 21.226768 / 21.225025, 8.21e-05 | accepted |
| 512 | german 18 | 1477 `" es"` | 1477 `" es"` / 2659 `" die"` | 14.406836 / 14.406836 / 14.406823 | 14.406049 / 14.406049, 0.00e+00 | 14.406647 / 14.40465, 1.39e-04 | accepted |
| 512 | data 258 | 927 `"value"` | 2738 `"status"` / 927 `"value"` | 18.838715 / 18.832783 / 18.838715 | 18.95985 / 18.938694, 1.12e-03 | 18.87325 / 18.87325, 0.00e+00 | accepted |
| 8 | english 344 | 11 `","` | 424 `" it"` / 11 `","` | 22.057863 / 22.056595 / 22.057863 | 22.055498 / 22.054188, 5.94e-05 | 22.059748 / 22.059748, 0.00e+00 | accepted |
| 8 | german 18 | 2659 `" die"` | 1477 `" es"` / 2659 `" die"` | 14.406094 / 14.40514 / 14.406094 | 14.406049 / 14.405222, 5.74e-05 | 14.406647 / 14.406647, 0.00e+00 | accepted |
| 8 | data 258 | 927 `"value"` | 2738 `"status"` / 927 `"value"` | 18.858366 / 18.840096 / 18.858366 | 18.95985 / 18.938694, 1.12e-03 | 18.87325 / 18.87325, 0.00e+00 | accepted |
| 1 | english 344 | 11 `","` | 424 `" it"` / 11 `","` | 22.059666 / 22.058874 / 22.059666 | 22.055498 / 22.054188, 5.94e-05 | 22.059748 / 22.059748, 0.00e+00 | accepted |
| 1 | german 18 | 2659 `" die"` | 1477 `" es"` / 2659 `" die"` | 14.406752 / 14.404539 / 14.406752 | 14.406049 / 14.405222, 5.74e-05 | 14.406647 / 14.406647, 0.00e+00 | accepted |
| 1 | data 258 | 927 `"value"` | 2738 `"status"` / 927 `"value"` | 18.88172 / 18.831982 / 18.88172 | 18.95985 / 18.938694, 1.12e-03 | 18.87325 / 18.87325, 0.00e+00 | accepted |

The one gap past 1e-3 (`data` 258, 1.12e-03 against the batched reading) is where llama.cpp's own two readings pick
differently; Dendrite picks as the single reading does.

### Score differences beside llama.cpp's own

At each position the largest difference of a score, over the best score's size. For Dendrite against a reading it is
taken over all five tokens the reading lists; for llama.cpp against itself only over the tokens both its readings list,
which is all that is known of them. "Over 1e-3" counts positions.

| text | what | median | 99th percentile | largest | over 1e-3 |
| --- | --- | --- | --- | --- | --- |
| code | ours, 512 to a step, against .512 | 2.7e-04 | 9.3e-04 | 2.9e-03 | 3 |
| code | ours, 512 to a step, against .1 | 1.2e-04 | 4.3e-04 | 1.8e-03 | 2 |
| code | ours, 8 to a step, against .512 | 2.5e-04 | 7.3e-04 | 1.9e-03 | 1 |
| code | ours, 8 to a step, against .1 | 7.7e-05 | 3.5e-04 | 8.2e-04 | 0 |
| code | ours, 1 to a step, against .512 | 2.6e-04 | 9.2e-04 | 2.3e-03 | 4 |
| code | ours, 1 to a step, against .1 | 2.0e-05 | 1.1e-04 | 3.1e-04 | 0 |
| code | llama.cpp against itself | 2.6e-04 | 9.7e-04 | 2.5e-03 | 4 |
| english | ours, 512 to a step, against .512 | 2.6e-04 | 7.5e-04 | 1.1e-03 | 1 |
| english | ours, 512 to a step, against .1 | 1.2e-04 | 3.7e-04 | 6.5e-04 | 0 |
| english | ours, 8 to a step, against .512 | 2.6e-04 | 6.9e-04 | 1.2e-03 | 1 |
| english | ours, 8 to a step, against .1 | 7.9e-05 | 2.3e-04 | 3.2e-04 | 0 |
| english | ours, 1 to a step, against .512 | 2.7e-04 | 6.8e-04 | 1.1e-03 | 2 |
| english | ours, 1 to a step, against .1 | 1.7e-05 | 5.7e-05 | 8.6e-05 | 0 |
| english | llama.cpp against itself | 2.7e-04 | 6.6e-04 | 1.1e-03 | 2 |
| german | ours, 512 to a step, against .512 | 3.1e-04 | 9.1e-04 | 1.1e-03 | 2 |
| german | ours, 512 to a step, against .1 | 1.4e-04 | 4.4e-04 | 7.0e-04 | 0 |
| german | ours, 8 to a step, against .512 | 2.9e-04 | 8.0e-04 | 8.6e-04 | 0 |
| german | ours, 8 to a step, against .1 | 9.5e-05 | 2.7e-04 | 3.3e-04 | 0 |
| german | ours, 1 to a step, against .512 | 2.9e-04 | 7.7e-04 | 9.8e-04 | 0 |
| german | ours, 1 to a step, against .1 | 1.8e-05 | 6.0e-05 | 1.3e-04 | 0 |
| german | llama.cpp against itself | 3.0e-04 | 7.9e-04 | 1.0e-03 | 1 |
| data | ours, 512 to a step, against .512 | 4.5e-04 | 1.6e-02 | 4.4e-02 | 127 |
| data | ours, 512 to a step, against .1 | 1.8e-04 | 9.2e-03 | 4.6e-02 | 53 |
| data | ours, 8 to a step, against .512 | 3.8e-04 | 1.6e-02 | 9.1e-02 | 103 |
| data | ours, 8 to a step, against .1 | 1.3e-04 | 7.9e-03 | 1.9e-02 | 41 |
| data | ours, 1 to a step, against .512 | 4.1e-04 | 1.2e-02 | 8.1e-02 | 109 |
| data | ours, 1 to a step, against .1 | 3.7e-05 | 1.7e-03 | 1.5e-02 | 9 |
| data | llama.cpp against itself | 4.1e-04 | 1.2e-02 | 7.7e-02 | 111 |
| all | ours, 512 to a step, against .512 | 3.0e-04 | 6.1e-03 | 4.4e-02 | 133 |
| all | ours, 512 to a step, against .1 | 1.3e-04 | 2.6e-03 | 4.6e-02 | 55 |
| all | ours, 8 to a step, against .512 | 2.8e-04 | 5.7e-03 | 9.1e-02 | 105 |
| all | ours, 8 to a step, against .1 | 8.8e-05 | 1.9e-03 | 1.9e-02 | 41 |
| all | ours, 1 to a step, against .512 | 2.9e-04 | 4.8e-03 | 8.1e-02 | 115 |
| all | ours, 1 to a step, against .1 | 2.0e-05 | 6.0e-04 | 1.5e-02 | 9 |
| all | llama.cpp against itself | 2.9e-04 | 4.2e-03 | 7.7e-02 | 118 |

- Against the single reading Dendrite is closer than llama.cpp's batched reading is, most of all when it too reads one
  token at a time (median 2.0e-05 against 2.9e-04).
- Against the batched reading Dendrite's median is about that of llama.cpp's own two readings (2.8e-04 to 3.0e-04
  against 2.9e-04). Its 99th percentile over all texts is above llama.cpp's own at every step size (6.1e-03, 5.7e-03 and
  4.8e-03 in steps of 512, 8 and 1, against 4.2e-03). Most of that comes from `data`; some single texts have other figures
  above llama.cpp's too.
- The largest single difference over all texts is above llama.cpp's own in steps of 8 and 1 (9.1e-02 and 8.1e-02 against
  7.7e-02, both on `data`), and below it in steps of 512 (4.4e-02).

### Deep into a context

The texts above end at 500 tokens and the greedy ones at about 600. One more made-up text of 3,200 tokens (prose, code,
German, data; `Tests/Fixtures/reference-long`, which says how to make llama.cpp's readings) was compared at 8e05e54, once:

    scripts/gpu.sh --limit 15 .build/release/dendrite-proof compare --long L

**It passes by the same limits.**

| step | positions | equal to the batched reading | equal to the single reading | positions with another pick | not accepted | mean log-probability, distance from the single reading |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | all 3,200 | 99.94 % | 100.00 % | 2 | 0 | 0.001 % |
| 8 | all 3,200 | 99.97 % | 99.97 % | 2 | 0 | 0.002 % |
| 1 | the last 200 | 100.00 % | 100.00 % | 0 | 0 | 0.004 % |

The other picks are at positions 290 and 2360 (at 2360, steps of 512 and of 8 differ from each other). Each is the pick of
one of llama.cpp's readings, which differ there themselves, and at most 1.64e-04 behind in the other.

Score differences over all positions, largest of the listed tokens at each, over the best score's size:

| what | median | 99th percentile | largest | over 1e-3 |
| --- | --- | --- | --- | --- |
| ours, 512 to a step, against .512 | 3.8e-04 | 7.0e-03 | 3.8e-01 | 370 |
| ours, 512 to a step, against .1 | 1.8e-04 | 3.2e-03 | 7.5e-02 | 145 |
| ours, 8 to a step, against .512 | 3.8e-04 | 6.5e-03 | 3.6e-01 | 349 |
| ours, 8 to a step, against .1 | 1.2e-04 | 1.6e-03 | 4.2e-02 | 63 |
| llama.cpp against itself (common tokens only) | 4.1e-04 | 6.8e-03 | 7.4e-02 | 404 |

The largest difference against the batched reading, 0.38, is larger than any between llama.cpp's readings among the tokens
both list; which token and position it is was not looked into.

## Speed beside llama.cpp

M6, macOS 27.3.1, 2026-12-24, commit 6a42b07, release builds, a quiet machine. `scripts/speed-compare.sh`: one process at
a time, engines in turns, made-up tokens, context 8192, no guessing model in either. The table is from
`dendrite-proof speed-summary --file` on the raw file. Figures are wall time with the scores readable by the host; "more"
is tokens per second.

| what | ours | llama.cpp | ours more |
| --- | --: | --: | --: |
| writing, 200 tokens one at a time, mean | 100.1 ms | 104.2 ms | 4.1 % |
| check of 5 rows, 1 kept | 122.1 ms | 135.8 ms | 11.2 % |
| check of 5 rows, all kept | 122.3 ms | 136.6 ms | 11.7 % |
| check of 8 rows, 1 kept | 123.6 ms | 141.2 ms | 14.3 % |
| check of 8 rows, all kept | 123.8 ms | 142.6 ms | 15.1 % |
| reading 512 tokens | 300 tok/s | 237 tok/s | 26.3 % |
| reading 2,000 tokens | 291 tok/s | 230 tok/s | 26.8 % |
| reading 8,000 tokens | 270 tok/s | 218 tok/s | 23.6 % |

- **The goal of 10 % more tokens per second is missed for plain writing.** It is met for the check of guesses alone;
  whole rounds with guesses can't be measured before Dendrite has a guessing model.
- **A pause costs us more.** One token after 15 s idle took 145.0 ms instead of 102.3, 42.7 ms extra; llama.cpp's took
  122.1 instead of 107.2, 14.9 ms extra. About 5 to 8 ms of ours is a longer time on the GPU (106.9 ms after the pause);
  part of the rest is unexplained.
- Load to the first token, file in the cache: 0.4 to 1.3 s, llama.cpp 0.8 to 1.8 s.
- Memory: 15.47 GB allocated in Metal against 15.62 GB; footprint 1.56 against 0.90 GB.

The run before, a day earlier at 0e7c4b3, for comparison (ours more): writing 3.6 %, check of 5 rows 11.6 and 11.8 %,
of 8 rows 13.3 and 13.7 %, reading 512 / 2,000 / 8,000 tokens 25.0 / 21.2 / 6.7 %; one token after a pause about 395 ms;
16.37 GB in Metal. Since then attention at depth and the keeping of memory after a step have changed.

### Writing after the row kernel's change

The same day, `scripts/speed-compare.sh RAW write` alone, with three simdgroups to an output in the `row` kernel
(docs/proof-results.md, "The one-token step"):

| what | ours | llama.cpp | ours more |
| --- | --: | --: | --: |
| writing, 200 tokens one at a time, mean | 99.1 ms | 105.8 ms | 6.7 % |
| the same, median | 98.9 ms | 105.3 ms | 6.5 % |

llama.cpp was about 1 ms slower in this hold than in the one above, so part of the step from 4.1 % is the hold. Against
that hold's llama.cpp figure, ours of the old and new comparison in turns (98.0 ms) is 6 % more. **10 % is still not
met.**


### Writing under memory pressure

After a step the model's memory is kept wired for the GPU. Under memory pressure it used to be given back at the end of
every step. Measured with pressure forced to be reported (a temporary build), `dendrite-proof speed --part write` in turns
with the normal build, 3 turns of 200 tokens each, `gpu.sh --timed`, M6:

| | ms a token, mean of the three turns | steps over 150 ms of 600 |
| --- | --: | --: |
| normal | 103.1 | 0 |
| pressure forced, given back at every step's end (fdfaac1) | 115.2 | 31 |
| normal, second hold | 98.9 | 0 |
| pressure forced, given back once idle for 0.5 s (b5fb316) | 99.3 | 0 |

So under pressure it is now given back once no step has run for that interval. When the system newly reports pressure
while no step runs, it still goes at once.
