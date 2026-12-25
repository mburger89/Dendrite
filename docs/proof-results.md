# First proof: results

## Memory speed, the ceiling (Task 2)

**The GPU reads at about 165 GB/s on an M6 (12 GPU cores, 32 GB).** That is above the 149 GB/s the plan asks for, so
**one-token speed stays in the go rule**. It is 22 % above the 135 GB/s estimated for llama.cpp at one token, and about 97 %
of the chip's 170 GB/s. No real kernel will reach all of it.

GB/s is 1e9 bytes per second of GPU time (GPU timestamps); wall time differs by less than 0.5 %. GiB is 2^30 bytes.
The kernel is `probe_read`: every word read goes into a sum that is written out, so no read can be left out. The passes of a
run write the same sums to the same place, so what is checked against the expected value is the last pass's.

Measured 2026-12-22 with

    scripts/gpu.sh --timed .build/release/dendrite-proof bandwidth               # search and everything below
    scripts/gpu.sh --timed .build/release/dendrite-proof bandwidth --no-search   # twice; the clean repeat

with `DENDRITE_MODEL` naming the Qwen3.8 27B IQ4_XS file (only its first 8 GiB were mapped and read).

### Best settings

`uint2` loads, 8 per loop turn, 24 threadgroups of 64 threads, each threadgroup reading its own stretch with its threads
interleaved (512 B between one thread's loads). Each figure is the median of 7 runs of at least 100 ms.

| What | GB/s | Spread |
| --- | --- | --- |
| 8 GiB buffer made by Metal (two full runs) | 164.7, 164.5 | 2 to 3 % |
| 1 GiB buffer (six measurements) | 164.8 to 166.5 | under 2.5 % |
| 4 GiB, buffer made by Metal (six, turn about) | 162.5 to 165.9 | under 4 % |
| 4 GiB, our own memory, no copy (six, turn about) | 163.4 to 165.9 | five under 4 %, one 10 % |
| 8 GiB of the mapped model file, no copy (six, three runs, private mapping) | 163.4 to 166.0 | under 3.5 % |
| the same through `GGUFFile`'s shared mapping (two, one later run) | 160.2, 162.3 | 3.8, 4.3 % |

So **a no-copy buffer over the mapped file reads about as fast as a copy**, which the design depends on. In the later run,
with the file mapped the way the engine will map it, it was 2 to 3 % below that run's copies (162.4 to 165.5 GB/s, and 165.3
on 8 GiB). One run cannot tell whether that is the mapping or the other programs running, so it is worth measuring again.
The no-copy figures with a spread over 5 %: one of the six in the clean repeats (163.4 GB/s, spread 10 %), and two in the
second full run (152.2 GB/s at 22 % and 132.7 GB/s at 6 %). None of the mapped-file figures had one.
Making the buffer takes under 1 ms. The first command that binds it took 0.7 to 1.1 s of wall time for 8 GiB with the private
mapping, and 0.13 s in the later run with the shared one (54 ms of each on the GPU); the rest is presumably the system making
the whole buffer resident, and why the two differ is not known. **That was not a cold start:** the CPU had just
read the same bytes to get the expected sum, so they were already in memory. A first command from disk was not measured. The largest buffer is 18.7 GiB and the recommended working set 25.0 GiB.

### What the search showed

441 mixes of access pattern, load width, loads per turn, threadgroup size and number of threadgroups, over 1 GiB:

- Threadgroup with its own stretch: up to 165 GB/s. Threads interleaved over the whole grid: 159 to 161.
  **Each thread reading its own stretch: only about 107.** Kernels should let the threads of a group share a stretch.
- `uint`, `uint2` and `uint4` loads, and 1, 4 or 8 loads per turn, are within 2 % of each other at their best.
- Threadgroups of 32 or 64 threads did best (165); 256 and 1024 reached 157 to 161.

### Clock and noise

After 5 s of rest the first pass over 8 GiB ran at 149 to 152 GB/s and every later one at 153 to 157 (settings of the ramp test,
not the best ones): the clock rises within one pass of about 55 ms. The clock itself cannot be read without root, so
"full clock" rests on the steady rate, the warm-up before every timing, nominal thermal state and low power mode off.

The two full runs had a noisy middle: some measurements fell to 122 to 157 GB/s with spreads up to 24 %, on 1 GiB, on the
no-copy comparison and on several finalists. `gpu.sh` printed no NOISY mark and the cause was not found (other programs were
running). The `--no-search` repeats were clean apart from the one figure above, and are what the 1 GiB and 4 GiB rows report.
The later run had no noisy figure. Since the noisy runs the timing loop (`TimedRuns`) measures a set again if its GPU or wall spread is over 5 %, up to three sets, and
marks the result NOISY if none is clean.

### Hazard tracking

4,000 small dispatches in one serial encoder cost 0.78 µs of GPU time and 0.84 µs of wall time each, with tracked and with
untracked buffers alike: **no difference within one encoder**. Encoders and command buffers that share buffers were not
measured. Buffers stay tracked.

## llama.cpp b13468, the baseline

Chip: Apple M6, 32 GB. Model: Qwen3.8 27B IQ4_XS. Measured 2026-12-22 with `Tools/Check` (`dendrite-check`, release build),
which runs llama.cpp's own library with the settings Bismuth uses. Every timing below is the median of 9 runs of at least
100 ms each; a set whose (max − min) / median is over 5 % is timed again, up to three times, and marked "noisy" if it stays so.

### Matrices

    scripts/gpu.sh --timed dendrite-check time --model <model> --piece matmul:<tensor>,... --rows 1,5,512

One `ggml_mul_mat` of the model's own tensor with f32 input, alone in the graph, chained until a run lasts 100 ms, the
repeats taking turns on copies of the weights (256 MB or more in all, so the chip's cache cannot serve them). Times are
per multiplication. GB/s is the matrix's bytes in the file divided by the time, in 1e9 bytes per second: at 1 and 5 rows
it says how close the kernel is to the memory's speed; at 512 rows the time is arithmetic, and the figure only allows
comparison. The 1 and 5 row figures were measured in two separate holds of the GPU (three times for `attn_qkv`,
`ffn_up`, `ffn_down` of layer 0 and `output.weight`) and are the mean of the medians. In those holds a graph's input was
put in place only once, so later runs multiplied left-over numbers; `attn_qkv`, `ffn_up` of layer 0 and `output.weight`,
measured again with the input put back before every run, agree within 1 %. At 512 rows the same repeat was 3 to 6 % faster,
so all 512 row figures here are from a new hold with the input put back (median 4 % faster than before, at most 8 %). One of
them stayed noisy (`output.weight`, spread 6.4 %). Sets of the same matrix differ by up to 6 %, so engines are compared in
turns (`scripts/matmul-compare.sh`).

| matrix | type | in → out | bytes | 1 row ms | GB/s | 5 rows ms | GB/s | 512 rows ms | GB/s |
| --- | --- | --- | --: | --: | --: | --: | --: | --: | --: |
| `blk.0.attn_gate` | IQ4_XS (ggml 23) | 5120 → 6144 | 16,711,680 | 0.1176 | 142.1 | 0.1447 | 115.5 | 2.274 | 7.3 |
| `blk.0.attn_qkv` | Q5_K (ggml 13) | 5120 → 10240 | 36,044,800 | 0.2414 | 149.3 | 0.2908 | 123.9 | 4.341 | 8.3 |
| `blk.0.ffn_down` | IQ4_XS (ggml 23) | 17408 → 5120 | 47,349,760 | 0.3374 | 140.3 | 0.4678 | 101.2 | 7.68 | 6.2 |
| `blk.0.ffn_gate` | IQ4_XS (ggml 23) | 5120 → 17408 | 47,349,760 | 0.3237 | 146.3 | 0.3852 | 122.9 | 6.679 | 7.1 |
| `blk.0.ffn_up` | IQ4_XS (ggml 23) | 5120 → 17408 | 47,349,760 | 0.326 | 145.2 | 0.3987 | 118.8 | 6.666 | 7.1 |
| `blk.0.ssm_alpha` | IQ4_XS (ggml 23) | 5120 → 48 | 130,560 | 0.006254 | 20.9 | 0.006225 | 21.0 | 0.3163 | 0.4 |
| `blk.0.ssm_beta` | IQ4_XS (ggml 23) | 5120 → 48 | 130,560 | 0.00624 | 20.9 | 0.006256 | 20.9 | 0.3163 | 0.4 |
| `blk.0.ssm_out` | IQ4_XS (ggml 23) | 6144 → 5120 | 16,711,680 | 0.1177 | 142.0 | 0.1483 | 112.7 | 2.378 | 7.0 |
| `blk.3.attn_k` | IQ4_XS (ggml 23) | 5120 → 1024 | 2,785,280 | 0.0228 | 122.2 | 0.02829 | 98.5 | 0.5613 | 5.0 |
| `blk.3.attn_output` | IQ4_XS (ggml 23) | 6144 → 5120 | 16,711,680 | 0.1176 | 142.1 | 0.1478 | 113.1 | 2.38 | 7.0 |
| `blk.3.attn_q` | IQ4_XS (ggml 23) | 5120 → 12288 | 33,423,360 | 0.2275 | 146.9 | 0.278 | 120.2 | 4.627 | 7.2 |
| `blk.3.attn_v` | Q5_K (ggml 13) | 5120 → 1024 | 3,604,480 | 0.02803 | 128.6 | 0.03522 | 102.3 | 0.6114 | 5.9 |
| `blk.3.ffn_down` | IQ4_XS (ggml 23) | 17408 → 5120 | 47,349,760 | 0.3378 | 140.2 | 0.4625 | 102.4 | 7.674 | 6.2 |
| `blk.3.ffn_gate` | IQ4_XS (ggml 23) | 5120 → 17408 | 47,349,760 | 0.321 | 147.5 | 0.3884 | 121.9 | 6.739 | 7.0 |
| `blk.3.ffn_up` | IQ4_XS (ggml 23) | 5120 → 17408 | 47,349,760 | 0.3211 | 147.5 | 0.3881 | 122.0 | 6.729 | 7.0 |
| `blk.64.attn_k` | IQ4_XS (ggml 23) | 5120 → 1024 | 2,785,280 | 0.02301 | 121.0 | 0.02835 | 98.2 | 0.5618 | 5.0 |
| `blk.64.attn_output` | IQ4_XS (ggml 23) | 6144 → 5120 | 16,711,680 | 0.1186 | 140.9 | 0.1491 | 112.1 | 2.379 | 7.0 |
| `blk.64.attn_q` | IQ4_XS (ggml 23) | 5120 → 12288 | 33,423,360 | 0.2294 | 145.7 | 0.2824 | 118.3 | 4.664 | 7.2 |
| `blk.64.attn_v` | Q5_K (ggml 13) | 5120 → 1024 | 3,604,480 | 0.02808 | 128.4 | 0.03537 | 101.9 | 0.6118 | 5.9 |
| `blk.64.ffn_down` | IQ4_XS (ggml 23) | 17408 → 5120 | 47,349,760 | 0.3398 | 139.3 | 0.4709 | 100.5 | 7.691 | 6.2 |
| `blk.64.ffn_gate` | IQ4_XS (ggml 23) | 5120 → 17408 | 47,349,760 | 0.3279 | 144.4 | 0.4032 | 117.4 | 6.688 | 7.1 |
| `blk.64.ffn_up` | IQ4_XS (ggml 23) | 5120 → 17408 | 47,349,760 | 0.3253 | 145.5 | 0.3997 | 118.5 | 6.723 | 7.0 |
| `blk.64.nextn.eh_proj` | IQ4_XS (ggml 23) | 10240 → 5120 | 27,852,800 | 0.2005 | 138.9 | 0.2553 | 109.1 | 4.171 | 6.7 |
| `output` | Q6_K (ggml 14) | 5120 → 248320 | 1,042,944,000 | 6.977 | 149.5 | 7.551 | 138.1 | 116.9 (noisy) | 8.9 |

### Layers

    scripts/gpu.sh --timed dendrite-check time --model <model> --piece deltanet --rows 1,5,512 --captures <captures>
    scripts/gpu.sh --timed dendrite-check time --model <model> --piece attention|mtp|output --rows 1,5,512 --depth 512

One layer rebuilt with ggml's public functions, as llama.cpp builds it for Qwen3.8 27B, and checked against values
captured from the whole model (relative error at most 1e-5, in fact 0; `Tools/Check` tests). Inputs are put back before
every run. The delta-net runs on a captured input and state (at 5 rows with 5 kept tokens run again, as after a round);
the others on synthetic numbers. Figures are ms for one layer; 1 and 5 row figures that were measured twice in the
hold are the mean.

| piece | tokens stored | 1 row | 5 rows | 512 rows |
| --- | --: | --: | --: | --: |
| delta-net layer | - | 1.560 | 1.945 | 35.42 |
| delta-net layer, 5 rows, 1 kept token run again / none | - | | 1.942 / 1.938 | |
| attention layer | 512 | 1.432 | 1.803 | 32.33 |
| attention layer | 4096 | 1.631 | 2.175 | |
| attention layer | 0 | | | 31.18 |
| MTP layer (with its norm, without the output table) | 512 | 1.646 | 2.033 | 36.83 |
| output (norm and `output.weight`) | - | 6.924 | 7.392 | 115.7 |

No set of these stayed noisy (output at 512 rows needed three, then 3.7 % spread).

### The whole model, and whether the pieces add up

    scripts/gpu.sh --timed dendrite-check baseline --model <model>

llama.cpp's own decode of the whole model, settings as Bismuth's, 512 tokens stored, wall time including the read-back of
the scores. Measured in two holds; both are given.

| step | ms | Bismuth, measured separately |
| --- | --: | --: |
| check 5 tokens (5 kept) | 130.7, 131.0 | 133 |
| check 5 tokens (1 kept) | 130.0, 131.1 | |
| one token | 103.8, 104.4 | 104 |
| one MTP guess | 8.59, 8.55 | 9.6 |

The sum of the parts, 48 delta-net + 16 attention + output, against the whole model's own time:

| step | sum of parts | whole model | difference |
| --- | --: | --: | --: |
| one token | 48 × 1.560 + 16 × 1.432 + 6.92 = 104.7 | 103.8 | +0.9 % |
| 5 tokens, 5 kept | 48 × 1.945 + 16 × 1.803 + 7.39 = 129.6 | 130.7 | -0.9 % |
| 5 tokens, 1 kept | 48 × 1.942 + 16 × 1.803 + 7.39 = 129.5 | 130.0 | -0.4 % |
| one guess (MTP layer + output, 1 row) | 1.646 + 6.92 = 8.57 | 8.59 | -0.3 % |

All within 1 % (the limit was 10 %). A round of 4 guesses, from these parts: 129.6 + 4 × 8.57 = 163.9 ms (Bismuth: 172).

## Our multiply paths, and whole layers beside llama.cpp

M6, macOS 27.3.1, 2026-12-23. All through `scripts/gpu.sh --timed`, release builds, wall time.

### Which path for how many rows

`dendrite-proof matmul --tensor <t> --rows N --path <p>`, one hold. Matrices of layer 0 and the output table, ms per
multiply:

| rows, path | `ffn_up` | `ffn_down` | `attn_qkv` | `output` |
| --- | --: | --: | --: | --: |
| 2, `row` | 0.61 | 0.64 | 0.49 | 14.9 |
| 2, `acceleratorFew` | 0.35 | 0.39 | 0.30 | 7.4 |
| 2, `accelerator` | 0.56 | 0.67 | 0.41 | 10.4 |
| 16, `acceleratorFew` | 0.35 | 0.40 | 0.30 | 8.1 |
| 16, `accelerator` | 0.56 | 0.68 | 0.43 | 11.1 |
| 17, `acceleratorFew` | 0.70 | 0.80 | 0.61 | 16.1 |
| 17, `accelerator` | 0.56 | 0.69 | 0.44 | 11.2 |
| 32, `accelerator` | 0.57 | 0.70 | 0.46 | 11.9 |

The same order holds at 3, 4, 8, 12 and 24 rows. So one row takes `row`, 2 to 16 take `acceleratorFew`, more take
`accelerator`.

### Whole layers

One hold, engines in turns, two turns each (mean of the two medians). llama.cpp:
`dendrite-check time --piece deltanet --replay 0` and `--piece attention --depth 512`. Ours, path chosen by rows:
`dendrite-proof layer` (0 pending) and `attention-layer --depth 512`. The delta-net runs on captured values at 1 and 512
rows; at 8 rows llama.cpp's input is noise and ours is the first 8 captured rows.

| layer | rows | llama.cpp ms | ours ms | time |
| --- | --: | --: | --: | --: |
| delta-net | 1 | 1.557 | 1.464 | -6 % |
| delta-net | 8 | 2.031 | 1.832 | -10 % |
| delta-net | 512 | 36.36 | 29.55 | -19 % |
| attention | 1 | 1.450 | 1.375 | -5 % |
| attention | 8 | 1.946 | 1.746 | -10 % |
| attention | 512 | 33.53 | 31.75 | -5 % |

`output.weight` at 512 rows (`scripts/matmul-compare.sh output.weight 512 5`): llama.cpp 111.6 ms, ours 81.6 ms (-27 %).
Marked noisy: llama.cpp's turns were 11 % apart and ours 5 %. An earlier hold with 3 turns gave 110.8 and 81.5.

## Accuracy of the half paths

Both accelerator paths multiply half activations by half weights and add up in float. From float arithmetic (the `row`
path), on the captured 512 rows (`c512`), worst row unless said (`swift test`, the real-activation and layer tests):

- One matrix: at most 4.1e-4. The few-row path at 9 to 16 rows and the many-row path give the same figure to three digits
  on every matrix tried, and the same as a CPU multiply with both operands rounded to half. At 2 to 8 rows the few-row
  path also feeds in what rounding the activations took away, and is at most 2.5e-4.
- Through a layer the differences add up, on both paths alike. Attention layer 3: `ffn_out` 1.24e-3 (whole tensor
  5.8e-4), `attn_out` 1.12e-3, `ffn_swiglu` 1.17e-3. Layer 64: `gated` 1.36e-3, `ffn_out` 1.14e-3, `attn_out` 1.07e-3.
  The layers' outputs stay under 1e-3 (4.0e-4 and 9.5e-4), and so does every step of the delta-net layer (at most
  9.9e-4).

Two limits in the tests are therefore not the plan's 1e-3:

- Layer 64's `gated` at 512 rows is over llama.cpp's own distance from float arithmetic (1.19e-3) and is marked as a
  known issue.
- The delta-net layer's `ffn_out` at 512 rows is held to 2e-3 against llama.cpp: we are 1.24e-3 from llama.cpp, while
  llama.cpp is 9.7e-4 and we are 4.5e-4 from float arithmetic (whole tensor). Every other step is held to 1e-3.

Activations beyond the range of a half (65504) would become infinity on the accelerator paths, which do not check. The
largest captured activation that goes into a matrix is 476.

## Attention at depth

A 512-row step cost about 59 ms more per 512 stored keys (16 attention layers), llama.cpp's about 23: the attention
kernel multiplied in float on the ordinary cores, 5 query rows to a threadgroup. From 6 rows, chips with neural
accelerators now take `attention_accelerator.metal`: 32 queries of one key/value head to a threadgroup of 8 simdgroups,
192 keys a step, queries and weights as two halves each.

One layer, `dendrite-proof attention-layer --piece layer --rows N --depth D --accelerator-from A`, A = 1000000 for
before and 6 for now (512 and 8 rows were timed with 8, which is the same path for them), `gpu.sh --timed`, old and new
in turns in one hold. ms, median wall of 7 runs; at 6 and 7 rows the mean of two such:

| rows | depth | before | now |
| --: | --: | --: | --: |
| 512 | 0 | 26.40 | 25.54 |
| 512 | 512 | 31.16 | 28.23 |
| 512 | 4096 | 56.98 | 35.99 |
| 512 | 7680 | 81.50 | 43.26 |
| 8 | 512 | 1.68 | 1.67 |
| 8 | 4096 | 2.23 | 1.97 |
| 8 | 7680 | 2.71 | 2.22 |
| 7 | 0 | 1.55 | 1.53 |
| 7 | 512 | 1.80 | 1.75 |
| 7 | 4096 | 2.25 | 2.04 |
| 6 | 0 | 1.54 | 1.53 |
| 6 | 512 | 1.77 | 1.71 |
| 6 | 4096 | 2.13 | 1.93 |

Over 16 layers that is 19 ms per 512 stored keys, from 59. 1 to 5 rows take the old path and are unchanged. The new
path's times moved by about 10 % from one hold to another (512 rows at 7,680: 43.3 ms in one, 39.1 in another); the old
path's stayed within 1 %.

The attention step alone, ms, the old path against this one:
`dendrite-proof attention-layer --piece step --rows 4,5,6,7,512 --depth 0,512,4096,7680 --accelerator-from A`, A =
1000000 and 1, one `gpu.sh --timed` hold.

| rows | depth 0 | 512 | 4096 | 7680 |
| --: | --: | --: | --: | --: |
| 4 | 0.006 / 0.015 | 0.046 / 0.044 | 0.299 / 0.341 | 0.494 / 0.624 |
| 5 | 0.007 / 0.016 | 0.057 / 0.047 | 0.371 / 0.354 | 0.615 / 0.649 |
| 6 | 0.007 / 0.016 | 0.085 / 0.046 | 0.507 / 0.321 | 0.924 / 0.588 |
| 7 | 0.007 / 0.016 | 0.087 / 0.046 | 0.539 / 0.329 | 0.986 / 0.603 |
| 512 | 2.38 / 0.86 | 5.85 / 1.77 | 31.41 / 8.54 | 56.91 / 15.89 |

4 rows and fewer make too few threadgroups for the GPU, and 5 rows are about even, hence the limit of 6. In the step
alone 6 and 7 rows at depth 0 are slower by 9 µs a layer, which the whole layer does not show.

The kernel's shape was chosen with experimental variants that are not in the tree, 512 rows at 7,680, ms a step: 64
queries, 64 keys a step and 4 simdgroups with one thread for a query's softmax, 44; 32 queries, 192 keys, 8 simdgroups
with the softmax shared between threads, 14.5. Queries and weights as one half each were 2.8 ms of 16.7 faster (at 128
keys a step) and were left out for accuracy. From the float path the worst row is at most 1.2e-5 (made-up values up to
depth 7,680, `AttentionAcceleratorTests`).

## The one-token step: where it goes, and what was tried

M6, macOS 27.3.1, 2026-12-24, the whole model, GPU time of a one-token step at about 512 stored tokens. Measured with a
temporary filter in front of the step's encoder (not in the tree): it leaves dispatches out by kind, so that what is left
can be timed inside the real step. A step with dispatches left out gives wrong answers; only its time counts. Medians of
12 to 20 steps, variants in turns in one `gpu.sh --timed` hold. An empty step takes 0.12 ms.

**The floor.** A step reads 14.39 GB of weights: 87.2 ms at the 165 GB/s measured above. Before the change below a step
took 99.0 ms, of it 95.2 ms with only the multiplies left in and 3.8 ms with only the rest.

**The pieces add up.** Delta-net layers alone 68.89 ms, attention layers 21.27, embedding and output table 6.62: 96.53
after taking off two extra empty steps, against 97.16 for the whole step, 0.7 % (after the change).

| part | GB read | ms before | GB/s | ms after | ms at 165 GB/s |
| --- | --: | --: | --: | --: | --: |
| `ffn_up` + `ffn_gate` | 6.06 | 39.51 | 153 | 39.26 (38.23 to 39.26 by hold) | 36.7 |
| `ffn_down` | 3.03 | 20.21 | 150 | 19.33 to 19.58 | 18.4 |
| `attn_qkv` | 1.73 | 11.40 | 152 | 11.10 | 10.5 |
| output table | 1.04 | 6.79 | 154 | 6.45 | 6.3 |
| `ssm_out` | 0.80 | 5.37 | 149 | 5.32 | 4.9 |
| `attn_gate` | 0.80 | 5.35 | 150 | 5.27 | 4.9 |
| `attn_q` | 0.53 | 3.56 | 150 | 3.51 | 3.2 |
| `attn_output` | 0.27 | 1.84 | 145 | 1.82 | 1.6 |
| `attn_k`, `attn_v` | 0.10 | 0.81 | 126 | 0.78 | 0.6 |
| `ssm_alpha`, `ssm_beta` | 0.01 | 0.26 | 49 | 0.24 | 0.1 |
| delta-net state (`dn_state`) | 0.30 read and written | 2.35 | | 2.35 | 1.8 |
| attention, its merge | | 0.79 | | | |
| norms | | 0.38 | | 0.37 | |
| carry, prepare, gate, add, rotary, embedding, arg max | | 0.02 to 0.21 each | | | |

The times of a part are each with its own empty step in them, so they add to a little more than the step. `dn_state`
reads and writes 3 MB of state in each of 48 layers, which the 14.39 GB do not count.

**Kept.** One output of the `row` kernel is made by three simdgroups in a threadgroup instead of one. Whole step, old and
new in turns (`dendrite-proof speed --part write`, old new new old, 2 x 200 steps each, no noisy set): wall median 100.04
to 97.98 ms, GPU 99.41 to 97.33 ms, 2.1 %. Checks of 5 and 8 rows and reading 512 tokens, the same way: unchanged
(-0.02 to +0.7 %; they multiply on other paths). The other kernel shapes, ms with only the multiplies, against 95.4 for one
simdgroup to a row (holds differ by about 0.3):

| tried | ms |
| --- | --: |
| 2, 3, 4, 5, 6 simdgroups to a row | 92.5, 92.2 to 92.5, 93.9, 96.9, 98.3 |
| 7, 8, 9, 15 simdgroups to a row | 99.4, 100.2, 101.6, 100.7 |
| 2, 4, 8, 16 rows to a threadgroup, a simdgroup each | 94.8, 94.6, 96.1, 101.7 |
| several rows to a threadgroup, 2 or 3 simdgroups each | 93.8 to 98.0 |
| weights of 2, 5 or 8 units loaded before any is computed (1 to 3 simdgroups to a row) | 92.5 to 95.2 |
| a thread's units side by side instead of a threadgroup's width apart | 106.5, 114.9 |
| the 16 bytes loaded as two `uint2` | 95.6 |
| the nibble table from constant memory | 107.7 |
| reading only, no arithmetic | 96.3 |

**Dropped, so that nobody tries them again blindly:**

- A number of simdgroups for each matrix: `ffn_down` was best with 5 (19.12 against 19.33 ms with 3), the output table
  with 9 (6.30 against 6.45). Together at most 0.4 ms, 0.4 % of a step.
- The attention layers' independent multiplies side by side (`attn_q`, `attn_k`, `attn_v`; `ffn_gate`, `ffn_up`):
  97.09 against 97.16 ms, nothing. The delta-net layers already run theirs side by side.
- Taking every barrier away (wrong answers, an upper bound for any overlap): 96.98 against 99.01 ms, and 94.81 against
  95.23 ms with only the multiplies. What is left of the small operations waits for the multiply before it: a layer is a
  chain. Not built: `dn_carry` and `dn_prepare` beside `attn_gate`; together they take about 0.1 ms.
- Submitting the next step before this one has finished: not built. The gap between wall and GPU time is 0.6 ms, 0.6 %.

