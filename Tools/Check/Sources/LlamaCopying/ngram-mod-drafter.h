#pragma once
#include "llama.cpp/common.h"
#include "llama.cpp/ngram-mod.h"

// How ngram-mod drafts, learns and clears itself: llama.cpp keeps that in common/speculative.cpp, around its store.
struct ngram_mod_drafter {
    int n_max;
    int n_min;
    common_ngram_mod mod;
    size_t i_last = 0;
    size_t n_draft_last = 0;
    int n_low = 0;

    ngram_mod_drafter(int n_match, int n_max, int n_min)
        : n_max(n_max), n_min(n_min), mod(n_match, 4*1024*1024) {}

    void begin(const llama_tokens & prompt);
    void draft(const llama_tokens & prompt, llama_token id_last, llama_tokens & result);
    void accept(uint16_t n_accepted);
};
