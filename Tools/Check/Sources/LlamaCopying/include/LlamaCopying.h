// llama.cpp's n-gram methods of drafting behind a C interface, one object for one reply.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct llama_copying llama_copying;

// ngram-simple, with its size_n and size_m.
llama_copying *llama_copying_simple(uint16_t size_n, uint16_t size_m);
// ngram-map-k (key_only) and ngram-map-k4v, with size_n, size_m and min_hits.
llama_copying *llama_copying_map(uint16_t size_n, uint16_t size_m, bool key_only, uint16_t min_hits);
// ngram-mod, with n_match, n_max and n_min.
llama_copying *llama_copying_mod(int32_t n_match, int32_t n_max, int32_t n_min);
void llama_copying_free(llama_copying *copying);

// The start of the reply, with its prompt.
void llama_copying_begin(llama_copying *copying, const int32_t *prompt, size_t count);
// `text` is the prompt and every token written: its last one is the one just picked, llama.cpp's `id_last`, which the
// model has not read; those before it are llama.cpp's history. A text only grows, so only what is new is taken in.
// Writes at most `limit` drafted tokens to `draft` and returns how many.
size_t llama_copying_draft(llama_copying *copying, const int32_t *text, size_t count, int32_t *draft, size_t limit);
// After a draft was checked: how many of its tokens were right.
void llama_copying_accept(llama_copying *copying, uint16_t n_accepted);

#ifdef __cplusplus
}
#endif
