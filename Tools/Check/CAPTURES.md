# Captured values

`dendrite-check capture --model M --out DIR` runs a fixed public-domain text through llama.cpp b13468, configured as Bismuth
runs it with MTP (f16 KV cache, flash attention, rollback snapshots: `n_rs_seq` 4, so the delta-net layers run their replay graph),
and saves what goes through layers 0 (delta-net), 3 (attention), 64 (MTP) and the output table.

## Files

```
DIR/<case>/index.json
DIR/<case>/<layer>.<name>.f32      layer is 0, 3, 64 or output
```

`.f32` is raw little-endian Float32, row-major: `shape` in the index runs from the slowest to the fastest axis.
`index.json`:

```json
{"case": "c5", "rows": 5, "depth": 512, "tokens": [..], "positions": [..], "logitRows": [..],
 "tensors": {"0.input": {"shape": [5, 5120]}, ...}}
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

## Layers 0, 3 and 64: the end of the layer (all three)

| name | shape | meaning |
| --- | --- | --- |
| `input` | [R, 5120] | what the layer body reads: the token embedding (layer 0), the output of layer 2 (layer 3), `eh_proj`'s output (layer 64) |
| `attn_norm` | [R, 5120] | RMS norm (eps 1e-6) of `input` times `attn_norm.weight` |
| `attn_out` | [R, 5120] | output of the sequence part's last matrix (`ssm_out` or `attn_output`) |
| `attn_residual` | [R, 5120] | `attn_out + input` |
| `post_norm` | [R, 5120] | norm of `attn_residual` |
| `ffn_gate`, `ffn_up` | [R, 17408] | `ffn_gate · post_norm` and `ffn_up · post_norm` |
| `ffn_swiglu` | [R, 17408] | `silu(ffn_gate) * ffn_up` |
| `ffn_out` | [R, 5120] | `ffn_down · ffn_swiglu` |
| `output` | [R, 5120] | `ffn_out + attn_residual`: the layer's output |

## Layer 0 (delta-net)

16 key heads, 48 value heads, head size 128. Value head `h` uses key head `h % 16` (q and k are tiled, not interleaved).

| name | shape | meaning |
| --- | --- | --- |
| `qkv` | [R, 10240] | `attn_qkv · attn_norm`: all q (16×128), then all k (16×128), then all v (48×128) |
| `z` | [R, 6144] | `attn_gate · attn_norm` |
| `beta_raw`, `alpha` | [R, 48] | `ssm_beta · attn_norm`, `ssm_alpha · attn_norm` |
| `beta` | [R, 48] | `sigmoid(beta_raw)` |
| `softplus` | [R, 48] | `softplus(alpha + ssm_dt.bias)` |
| `decay` | [R, 48] | `softplus * ssm_a`; the state is multiplied by `exp(decay)` |
| `conv_input` | [10240, 3 + R] | per channel: the 3 columns kept from before, then this step's `qkv` |
| `conv_raw` | [R, 10240] | `conv_raw[t][c] = Σj conv_input[c][t+j] · ssm_conv1d[c][j]`, j in 0..<4 (no bias) |
| `conv_out` | [R, 10240] | `silu(conv_raw)`, same layout as `qkv` |
| `q`, `k` | [R, 16, 128] | `conv_out`'s q and k, each head L2 normed: `x / sqrt(Σx² + 1e-6)` |
| `v` | [R, 48, 128] | `conv_out`'s v, not normed |
| `gdn_out` | [R, 48, 128] | the delta-net's output |
| `norm_gated` | [R, 6144] | RMS norm of each head of `gdn_out` (128 wide, eps 1e-6) times `ssm_norm`, times `silu(z)` |

The delta-net, per token and value head `h`, with state `S` [128 value, 128 key]: `S *= exp(decay[h])`;
`d = (v - S·k) * beta[h]`; `S += d ⊗ k` (`S[j][i] += d[j]·k[i]`); `gdn_out = S·q / sqrt(128)`.

### State before the step

| name | shape | meaning |
| --- | --- | --- |
| `state_conv` | [3, 10240] | the last 3 committed `qkv` rows, oldest first (before `conv`) |
| `state_recurrent` | [48, 128, 128] | `[head][value j][key i]`, the committed state |
| `pend_k` | [N, 16, 128] | only `r5`: `k` of the tokens kept from the last batch, not yet in `state_recurrent` |
| `pend_v` | [N, 48, 128] | only `r5`: their `v` |
| `pend_decay`, `pend_beta` | [N, 48] | only `r5`: their `decay` and `beta` |

In `r5` N = 5: llama.cpp first runs those N updates (no output), then the new rows. `state_conv` there is the 3 rows that
follow the replayed ones, that is the last 3 `qkv` rows of `c5`; `state_recurrent` is still the state from before `c5`.

### What the step commits

`state_out` [48, 128, 128]: what llama.cpp writes to its cached state. In `c512` and `c1` (nothing can be rolled back) it is
the state after the last row. In `c5` and `r5` it is the state after the replay, before this step's rows (they stay pending).

## Layers 3 and 64 (attention)

24 query heads, 4 key/value heads (query head `h` uses key head `h / 6`), head size 256.

| name | shape | meaning |
| --- | --- | --- |
| `qg` | [R, 12288] | `attn_q · attn_norm`: per head 256 of query then 256 of gate |
| `gate` | [R, 6144] | the gate halves of `qg`, before the sigmoid |
| `q_norm` | [R, 24, 256] | query halves after `attn_q_norm` (RMS norm, eps 1e-6, times weight), before rotary |
| `k_norm` | [R, 4, 256] | `attn_k · attn_norm` after `attn_k_norm`, before rotary |
| `q`, `k` | [R, 24, 256], [R, 4, 256] | after rotary (llama.cpp's `ggml_rope_multi`, IMROPE, sections 11/11/10) |
| `v` | [R, 4, 256] | `attn_v · attn_norm` |
| `attn_pregate` | [R, 6144] | causal attention, scores scaled by 1/16; rows ordered head, then 256 |
| `gated` | [R, 6144] | `attn_pregate * sigmoid(gate)` |

### State before the step

Attention gets a list of the sequence's cells (`ggml_flash_attn_ext_rows`): 0..<D+R, padded to a multiple of 256 with -1.

`state_k`, `state_v`: [D, 4, 256], the stored rotated keys and the values of positions 0..<D, the f16 numbers llama.cpp holds,
widened to Float32. Absent in `c512` (D = 0). This step's `k` and `v` are stored after them (rounded to f16), and attention
reads the stored ones.

## Layer 64 (MTP) only

| name | shape | meaning |
| --- | --- | --- |
| `h` | [R, 5120] | the model's normed hidden state of the token **before** each row's token; zeros for position 0 |
| `tok_embd` | [R, 5120] | the embedding of the row's token |
| `hnorm`, `enorm` | [R, 5120] | `h` and `tok_embd` after `nextn.hnorm` and `nextn.enorm` |
| `input` | [R, 5120] | `nextn.eh_proj · [enorm, hnorm]` (10240 wide, the embedding first) |
| `head_norm` | [R, 5120] | `output` after `nextn.shared_head_norm` |
| `logits` | [len(logitRows), 248320] | the guess scores of the rows in `logitRows` |
| `top` | [R, 4] | per row: best token id, its score, second id, its score (ids are exact in Float32) |

## Output table

The input is the model's last layer (63), which is not captured otherwise.

| name | shape | meaning |
| --- | --- | --- |
| `input` | [R, 5120] | output of layer 63 |
| `norm` | [R, 5120] | RMS norm times `output_norm.weight` |
| `logits` | [len(logitRows), 248320] | `output · norm` |
| `top` | [R, 4] | per row: best token id, its score, second id, its score |

`logitRows` are all rows in the small cases; in `c512` every 16th row (15, 31, …, 511), to keep the size down.
