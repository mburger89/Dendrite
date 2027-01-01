# Captured values

`dendrite-check capture --model M --out DIR` runs a fixed public-domain text through llama.cpp b13468, configured as Bismuth
runs it with MTP (f16 KV cache, flash attention, rollback snapshots: `n_rs_seq` 4, so the delta-net layers run their replay graph),
and saves what goes through layers 0 (delta-net), 3 (attention), the guessing (MTP) layer and the output table.

## One row at a time

`capture --rows 1` writes the same cases with llama.cpp taking every token by itself, the steps before a case too, for
the model and for the guessing layer: the same tokens, positions, files and shapes, and `"atOnce": 1` in the index. For
weights whose many-row kernels round differently (Q4_K) this is their exact reading. No graph lists are written.

### Which captures judge which file

llama.cpp b13468's Metal kernels for many rows at once unpack Q4_K's high-nibble weights in half precision, so what they
compute is further from the file's weights than what llama.cpp computes for one row. The tests therefore take:

| file | captures | index |
| --- | --- | --- |
| 27B IQ4_XS | many rows at once, as llama.cpp runs them | no `atOnce` |
| 27B Q4_K_M, 4B Q4_K_M | one row at a time | `"atOnce": 1` |
| 9B Q8_0, without and with its guessing layer | one row at a time | `"atOnce": 1` |

The tests on the last four refuse captures without `"atOnce": 1` (`Tests/Support/ModelFiles.swift`, which tells the files
by their size). The Q8_0 files have no Q4_K weights; they are read the same way so that all files added after the first are
judged by one kind of reading. The same place holds the few limits that are wider for one of these four files, each with
what was measured.

Per-row tensors stand one behind another; `conv_input` holds the first row's three columns of history and then each row's
column; `state_conv`, `state_recurrent`, `state_k` and `state_v` are the first row's. llama.cpp holds nothing back when it
takes one row, so `pend_*` of `r5` are `c5`'s rows of `k`, `v`, `decay` and `beta`, and the states mean what they mean in
the other capture: `state_out` is committed after the last row in `c512` and `c1`, before the first row in `c5`, and after
`c5`'s rows in `r5`, whose `state_recurrent` is the state from before `c5`.

## The files of the plain layer

Devstral Small 2 24B, Llama 3.1 8B, Qwen3 8B and Qwen2.5 Coder 7B have one kind of layer and are captured with `--rows 1`
only, always `"atOnce": 1`, the same cases for layers 0, 1 and the last one, and the output. The 522 tokens begin with the
start token where the vocabulary adds one. No graph lists are written.

| name | shape | meaning |
| --- | --- | --- |
| `input` | [R, W] | the token embedding (layer 0), else the output of the layer before |
| `attn_norm` | [R, W] | RMS norm of `input` (the file's eps) times `attn_norm.weight` |
| `q_norm`, `k_norm` | [R, H, 128], [R, K, 128] | queries and keys before rotary: after the bias (Coder) or the head norm (Qwen3), if any |
| `q`, `k` | [R, H, 128], [R, K, 128] | after rotary |
| `q_attn` | [R, H, 128] | the queries as attention takes them: `q` times any query scale |
| `v` | [R, K, 128] | with its bias, if any |
| `attn_pregate`, `attn_out` | [R, H·128], [R, W] | attention's output, and the output matrix times it |
| `attn_residual`, `post_norm` | [R, W] | `attn_out + input`, and its norm |
| `ffn_gate`, `ffn_up`, `ffn_swiglu`, `ffn_out`, `output` | as below | |
| `state_k`, `state_v` | [D, K, 128] | the stored keys and values of the steps before, as below; absent when D = 0 |

`output.input`, `output.norm`, `output.logits` and `output.top` are as under "Output table".

`capture --long <fixture folder> [--from 8000] [--to 8300]` saves one case, `c<from>`, of layer 0's `q_norm`, `k_norm`, `q`,
`k`, `q_attn` and `v` at those positions of the folder's long text. They depend on the token and its position only, so the
tokens before are read in decodes of 512 and these one at a time. The case has no state and no logits.

## Sizes

The names below stand for what differs between the files (`Shape.swift` reads them from the header):

| name | meaning | 27B | 9B | 4B |
| --- | --- | --- | --- | --- |
| `W` | width | 5120 | 4096 | 2560 |
| `F` | feed-forward width | 17408 | 12288 | 9216 |
| `H` | attention query heads | 24 | 16 | 16 |
| `V` | delta-net value heads | 48 | 32 | 32 |
| `G` | the guessing layer's index: the number of layers without it | 64 | 32 | none here |

The vocabulary has 248320 entries in the 27B; the `logits` files have the file's own. A file without a guessing layer has no
`G.` files, no `h` and no `<case>-mtp.graph.txt`. A file without `output.weight` scores with `token_embd.weight`.

## Files

```
DIR/<case>/index.json
DIR/<case>/<layer>.<name>.f32      layer is 0, 3, G or output
```

`.f32` is raw little-endian Float32, row-major: `shape` in the index runs from the slowest to the fastest axis.
`index.json`:

```json
{"case": "c5", "rows": 5, "depth": 512, "tokens": [..], "positions": [..], "logitRows": [..],
 "tensors": {"0.input": {"shape": [5, 5120]}, ...}}   (the 27B's width)
```

`tokens` and `positions` are those of this step's rows. `depth` is the number of tokens stored before the step.

| case | step | depth |
| --- | --- | --- |
| `c512` | tokens 0..511 from empty, one batch | 0 |
| `c5` | tokens 512..516 after `c512`'s | 512 |
| `c1` | token 512 alone after `c512`'s (not after `c5`) | 512 |
| `r5` | tokens 517..521 after `c512`'s and then `c5`'s, all 5 kept: the delta-net replays 5 pending tokens | 517 |

`R` below is the case's `rows`, `D` its `depth`.

Beside the cases, `DIR/<case>-model.graph.txt` and `<case>-mtp.graph.txt` list every node llama.cpp's graph ran for that step
(op, name, shape, type, inputs), all layers.

## Layers 0, 3 and G: the end of the layer (all three)

| name | shape | meaning |
| --- | --- | --- |
| `input` | [R, W] | what the layer body reads: the token embedding (layer 0), the output of layer 2 (layer 3), `eh_proj`'s output (layer G) |
| `attn_norm` | [R, W] | RMS norm (eps 1e-6) of `input` times `attn_norm.weight` |
| `attn_out` | [R, W] | output of the sequence part's last matrix (`ssm_out` or `attn_output`) |
| `attn_residual` | [R, W] | `attn_out + input` |
| `post_norm` | [R, W] | norm of `attn_residual` |
| `ffn_gate`, `ffn_up` | [R, F] | `ffn_gate · post_norm` and `ffn_up · post_norm` |
| `ffn_swiglu` | [R, F] | `silu(ffn_gate) * ffn_up` |
| `ffn_out` | [R, W] | `ffn_down · ffn_swiglu` |
| `output` | [R, W] | `ffn_out + attn_residual`: the layer's output |

## Layer 0 (delta-net)

16 key heads, `V` value heads, head size 128. The channels are `C` = 4096 + 128·V (10240 in the 27B). Value head `h` uses key head `h % 16` (q and k are tiled, not interleaved).

| name | shape | meaning |
| --- | --- | --- |
| `qkv` | [R, C] | `attn_qkv · attn_norm`: all q (16×128), then all k (16×128), then all v (V×128) |
| `z` | [R, 128·V] | `attn_gate · attn_norm` |
| `beta_raw`, `alpha` | [R, V] | `ssm_beta · attn_norm`, `ssm_alpha · attn_norm` |
| `beta` | [R, V] | `sigmoid(beta_raw)` |
| `softplus` | [R, V] | `softplus(alpha + ssm_dt.bias)` |
| `decay` | [R, V] | `softplus * ssm_a`; the state is multiplied by `exp(decay)` |
| `conv_input` | [C, 3 + R] | per channel: the 3 columns kept from before, then this step's `qkv` |
| `conv_raw` | [R, C] | `conv_raw[t][c] = Σj conv_input[c][t+j] · ssm_conv1d[c][j]`, j in 0..<4 (no bias) |
| `conv_out` | [R, C] | `silu(conv_raw)`, same layout as `qkv` |
| `q`, `k` | [R, 16, 128] | `conv_out`'s q and k, each head L2 normed: `x / sqrt(Σx² + 1e-6)` |
| `v` | [R, V, 128] | `conv_out`'s v, not normed |
| `gdn_out` | [R, V, 128] | the delta-net's output |
| `norm_gated` | [R, 128·V] | RMS norm of each head of `gdn_out` (128 wide, eps 1e-6) times `ssm_norm`, times `silu(z)` |

The delta-net, per token and value head `h`, with state `S` [128 value, 128 key]: `S *= exp(decay[h])`;
`d = (v - S·k) * beta[h]`; `S += d ⊗ k` (`S[j][i] += d[j]·k[i]`); `gdn_out = S·q / sqrt(128)`.

### State before the step

| name | shape | meaning |
| --- | --- | --- |
| `state_conv` | [3, C] | the last 3 committed `qkv` rows, oldest first (before `conv`) |
| `state_recurrent` | [V, 128, 128] | `[head][value j][key i]`, the committed state |
| `pend_k` | [N, 16, 128] | only `r5`: `k` of the tokens kept from the last batch, not yet in `state_recurrent` |
| `pend_v` | [N, V, 128] | only `r5`: their `v` |
| `pend_decay`, `pend_beta` | [N, V] | only `r5`: their `decay` and `beta` |

In `r5` N = 5: llama.cpp first runs those N updates (no output), then the new rows. `state_conv` there is the 3 rows that
follow the replayed ones, that is the last 3 `qkv` rows of `c5`; `state_recurrent` is still the state from before `c5`.

### What the step commits

`state_out` [V, 128, 128]: what llama.cpp writes to its cached state. In `c512` and `c1` (nothing can be rolled back) it is
the state after the last row. In `c5` and `r5` it is the state after the replay, before this step's rows (they stay pending).

## Layers 3 and G (attention)

`H` query heads, 4 key/value heads (query head `h` uses key head `h / (H/4)`), head size 256.

| name | shape | meaning |
| --- | --- | --- |
| `qg` | [R, 512·H] | `attn_q · attn_norm`: per head 256 of query then 256 of gate |
| `gate` | [R, 256·H] | the gate halves of `qg`, before the sigmoid |
| `q_norm` | [R, H, 256] | query halves after `attn_q_norm` (RMS norm, eps 1e-6, times weight), before rotary |
| `k_norm` | [R, 4, 256] | `attn_k · attn_norm` after `attn_k_norm`, before rotary |
| `q`, `k` | [R, H, 256], [R, 4, 256] | after rotary (llama.cpp's `ggml_rope_multi`, IMROPE, sections 11/11/10) |
| `v` | [R, 4, 256] | `attn_v · attn_norm` |
| `attn_pregate` | [R, 256·H] | causal attention, scores scaled by 1/16; rows ordered head, then 256 |
| `gated` | [R, 256·H] | `attn_pregate * sigmoid(gate)` |

### State before the step

Attention gets a list of the sequence's cells (`ggml_flash_attn_ext_rows`): 0..<D+R, padded to a multiple of 256 with -1.

`state_k`, `state_v`: [D, 4, 256], the stored rotated keys and the values of positions 0..<D, the f16 numbers llama.cpp holds,
widened to Float32. Absent in `c512` (D = 0). This step's `k` and `v` are stored after them (rounded to f16), and attention
reads the stored ones.

## Layer G (MTP) only

| name | shape | meaning |
| --- | --- | --- |
| `h` | [R, W] | the model's normed hidden state of the token **before** each row's token; zeros for position 0 |
| `tok_embd` | [R, W] | the embedding of the row's token |
| `hnorm`, `enorm` | [R, W] | `h` and `tok_embd` after `nextn.hnorm` and `nextn.enorm` |
| `input` | [R, W] | `nextn.eh_proj · [enorm, hnorm]` (2·W wide, the embedding first) |
| `head_norm` | [R, W] | `output` after `nextn.shared_head_norm` |
| `logits` | [len(logitRows), vocabulary] | the guess scores of the rows in `logitRows` |
| `top` | [R, 4] | per row: best token id, its score, second id, its score (ids are exact in Float32) |

## Output table

The input is the model's last layer (G − 1, or the last of a file without a guessing layer), which is not captured otherwise.

| name | shape | meaning |
| --- | --- | --- |
| `input` | [R, W] | output of the model's last layer |
| `norm` | [R, W] | RMS norm times `output_norm.weight` |
| `logits` | [len(logitRows), vocabulary] | `output · norm` |
| `top` | [R, 4] | per row: best token id, its score, second id, its score |

`logitRows` are all rows in the small cases; in `c512` every 16th row (15, 31, …, 511), to keep the size down.
