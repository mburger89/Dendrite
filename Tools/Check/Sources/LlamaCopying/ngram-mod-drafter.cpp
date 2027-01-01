// Taken from llama.cpp b13468, common/speculative.cpp, `common_speculative_impl_ngram_mod`: begin, draft_one and accept,
// for one sequence. Changed only where they reached into the server's structures: the settings and the sequence's state
// are members here, the drafting parameters are arguments, and the trace and warning lines are left out. The MIT licence
// of llama.cpp is in llama.cpp/LICENSE.
#include "ngram-mod-drafter.h"

void ngram_mod_drafter::begin(const llama_tokens & prompt) {
    i_last = 0;
    n_draft_last = 0;

    const size_t n = mod.get_n();
    if (prompt.size() < n) {
        return;
    }

    for (size_t i = 0; i < prompt.size() - n; ++i) {
        mod.add(prompt.data() + i);
    }

    i_last = prompt.size() - n;

    const double f = (double)mod.get_used() / (double)mod.size();

    constexpr double f_thold = 0.25;
    if (f > f_thold) {
        mod.reset();
    }
}

void ngram_mod_drafter::draft(const llama_tokens & prompt, llama_token id_last, llama_tokens & result) {
    n_draft_last = 0;

    const size_t cur_len = prompt.size();
    if (cur_len < mod.get_n()) {
        return;
    }

    const size_t n = mod.get_n();

    // add new ngrams in chunks
    if (i_last + 32 < cur_len) {
        for (size_t i = i_last; i < cur_len - n; ++i) {
            mod.add(prompt.data() + i);
        }

        i_last = cur_len - n;
    }

    result.resize(n + n_max);
    for (size_t i = 0; i < n - 1; ++i) {
        result[i] = prompt.at(cur_len - n + 1 + i);
    }
    result[n - 1] = id_last;

    for (int i = 0; i < n_max; ++i) {
        const llama_token token = mod.get(result.data() + i);
        if (token == common_ngram_mod::EMPTY) {
            if (i < n_min) {
                result.clear();
                return;
            }

            result.resize(n + i);
            break;
        }
        result[n + i] = token;
    }

    // only return the m tokens that were drafted
    for (size_t i = 0; n + i < result.size(); ++i) {
        result[i] = result[n + i];
    }
    result.resize(result.size() - n);

    // store length of drafted n-gram for later acceptance analysis
    n_draft_last = result.size();
}

void ngram_mod_drafter::accept(uint16_t n_accepted) {
    // compute acceptance fraction if we have a recorded draft length
    if (n_draft_last > 0) {
        const double f_acc = (double)n_accepted / (double)n_draft_last;
        if (f_acc < 0.25) {
            n_low++;
            if (n_low >= 5) {
                mod.reset();
                n_low = 0;
                i_last = 0;
            }
        } else {
            n_low = 0;
        }
    }
}
