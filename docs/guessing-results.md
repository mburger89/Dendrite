# Guessing: results

**Dendrite writes about 32 % more tokens per second than llama.cpp, both guessing with the model's own guessing layer,**
over 22 replies. Without guessing it is 5 % ahead. Guessing leaves the text as plain writing gives it, except at near ties.

## Speed

### How it was measured

    scripts/guess-compare.sh RAW
    .build/release/dendrite-proof guess-summary --file RAW

Qwen3.8 27B IQ4_XS on an M6, code at 72f568b, 24 December 2026, llama.cpp b13468.

- Both engines follow the same recorded text (llama.cpp's own), 199 timed tokens a reply, so they do the same work. Each
  still guesses, checks and picks for itself.
- Both use the same planner, which chooses 0 to 7 guesses a round from the measured times. Dendrite guesses with its quick
  scoring, llama.cpp with its full scoring.
- Eleven kinds of reply, greedy and with the chat settings. Every reply is run twice by each engine, in turns.
- A figure is all tokens over all seconds. Reading the prompt is not in it.

### Result

| | Dendrite | llama.cpp | ratio |
| --- | --: | --: | --: |
| guessing, greedy, 11 replies twice | 187.4 s | 250.4 s | 1.336 |
| guessing, chat settings, 11 replies twice | 193.8 s | 255.9 s | 1.321 |
| **guessing, all** | **381.2 s** | **506.3 s** | **1.328** |
| no guessing, 6 replies twice | 235.2 s | 247.5 s | 1.052 |

Tokens per second for each reply:

| reply | greedy: Dendrite | llama.cpp | ratio | sampled: Dendrite | llama.cpp | ratio |
| --- | --: | --: | --: | --: | --: | --: |
| code | 28.5 | 19.3 | 1.48 | 30.7 | 22.4 | 1.37 |
| code editing | 35.9 | 24.1 | 1.49 | 29.7 | 22.1 | 1.34 |
| explanation | 19.0 | 14.6 | 1.30 | 19.1 | 14.7 | 1.29 |
| story | 18.3 | 14.2 | 1.28 | 17.2 | 13.9 | 1.24 |
| structured data | 42.7 | 26.7 | 1.60 | 37.7 | 23.7 | 1.59 |
| tool call | 46.1 | 29.0 | 1.59 | 46.2 | 30.3 | 1.52 |
| thinking | 39.4 | 27.0 | 1.46 | 38.3 | 25.2 | 1.52 |
| German | 19.2 | 14.8 | 1.29 | 16.8 | 13.0 | 1.29 |
| Spanish | 15.8 | 12.8 | 1.24 | 15.8 | 12.9 | 1.22 |
| Japanese | 17.1 | 14.0 | 1.22 | 17.0 | 13.2 | 1.29 |
| Chinese | 17.7 | 14.1 | 1.26 | 18.4 | 14.6 | 1.26 |

Single replies are rough: the planner follows measured times, so an engine's two turns make different numbers of guesses,
and eleven of the 22 lines have turns more than 5 % apart. A few turns of llama.cpp also ran 3 to 9 % slower than its
usual round times. That is worth less than a point of the total, hence "about 32 %".

| a round with | Dendrite: guessing, check, round | llama.cpp: guessing, check, round |
| --- | --: | --: |
| 3 guesses | 8.9, 115.8, 124.7 ms | 28.8, 130.0, 159.1 ms |
| 5 guesses | 14.8, 117.7, 132.7 ms | 46.3, 131.5, 178.3 ms |
| 7 guesses | 20.6, 118.1, 139.2 ms | 63.9, 137.6, 203.4 ms |

Medians. Cheap guesses let Dendrite make more of them, so a smaller share is kept (36 % against 47 %).

Memory after the last reply, guessing: 1.79 GB counted to the process against 1.09 GB, and 15.9 GB against 16.0 GB
allocated in Metal. Without guessing Dendrite has 15.4 GB there, so guessing costs it about 0.5 GB. The model file's clean pages are likely not in the first figure.

### What it does not show

- Newer builds and forks of llama.cpp. One that scores its guesses with a smaller table would close much of the gap, as
  the quick scoring is a large part of it.
- Other models, other Macs, long contexts.

## The same text

- Guesses with full scoring against llama.cpp's: 1,038 of 1,039 equal, the other a near tie.
- Quick scoring picks llama.cpp's guess in 99.56 % of 456 states, from German and Japanese replies. A different guess costs speed, never text.
- Replies with guessing against plain ones, quick scoring: 26 replies, 24 equal, 2 part at a near tie, none fails. Four
  end by themselves, three of these at a guess inside a round. With full scoring: 22 replies, 20 equal, the same 2 near
  ties. After a near tie the rest of a reply is not compared.

## Open

- The model's own scores could use quick scoring too: the full table takes about 7 ms of a check, so about 5 % is the most
  it could bring. There a missed token would change the text. It needs a proof that none can be missed, or a decision to
  accept a measured share.
- Taking kept tokens into the guessing layer costs 0.6 ms a round, not the 0.3 that was estimated.
