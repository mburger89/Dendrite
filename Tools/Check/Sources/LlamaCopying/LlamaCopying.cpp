#include "LlamaCopying.h"

#include "llama.cpp/ngram-map.h"
#include "ngram-mod-drafter.h"

#include <algorithm>
#include <memory>

// What llama.cpp's server keeps for one request, so that each method is called as `common_speculative` calls it.
struct llama_copying {
    enum class method { simple, map, mod } which;
    common_ngram_simple_config simple = {};
    std::unique_ptr<common_ngram_map> map;
    // The map as set up, to begin each reply with a fresh one.
    std::unique_ptr<common_ngram_map> fresh_map;
    std::unique_ptr<ngram_mod_drafter> mod;
    // llama.cpp's `prompt` when it drafts: everything but the token just picked.
    llama_tokens history;
};

llama_copying *llama_copying_simple(uint16_t size_n, uint16_t size_m) {
    auto *copying = new llama_copying{llama_copying::method::simple};
    copying->simple = {size_n, size_m};
    return copying;
}

llama_copying *llama_copying_map(uint16_t size_n, uint16_t size_m, bool key_only, uint16_t min_hits) {
    auto *copying = new llama_copying{llama_copying::method::map};
    copying->fresh_map = std::make_unique<common_ngram_map>(size_n, size_m, key_only, min_hits);
    copying->map = std::make_unique<common_ngram_map>(*copying->fresh_map);
    return copying;
}

llama_copying *llama_copying_mod(int32_t n_match, int32_t n_max, int32_t n_min) {
    auto *copying = new llama_copying{llama_copying::method::mod};
    copying->mod = std::make_unique<ngram_mod_drafter>(n_match, n_max, n_min);
    return copying;
}

void llama_copying_free(llama_copying *copying) {
    delete copying;
}

void llama_copying_begin(llama_copying *copying, const int32_t *prompt, size_t count) {
    copying->history.assign(prompt, prompt + count);
    switch (copying->which) {
    case llama_copying::method::simple:
        break;
    case llama_copying::method::map:
        copying->map = std::make_unique<common_ngram_map>(*copying->fresh_map);
        common_ngram_map_begin(*copying->map, copying->history);
        break;
    case llama_copying::method::mod:
        // llama.cpp's store lasts as long as its server; here every reply starts with an empty one.
        copying->mod->mod.reset();
        copying->mod->n_low = 0;
        copying->mod->begin(copying->history);
        break;
    }
}

size_t llama_copying_draft(llama_copying *copying, const int32_t *text, size_t count, int32_t *draft, size_t limit) {
    if (count == 0) {
        return 0;
    }
    llama_tokens &history = copying->history;
    if (history.size() < count - 1) {
        history.insert(history.end(), text + history.size(), text + count - 1);
    }
    const llama_token id_last = text[count - 1];
    llama_tokens result;
    switch (copying->which) {
    case llama_copying::method::simple:
        result = common_ngram_simple_draft(copying->simple, history, id_last);
        break;
    case llama_copying::method::map:
        common_ngram_map_draft(*copying->map, history, id_last, result);
        break;
    case llama_copying::method::mod:
        copying->mod->draft(history, id_last, result);
        break;
    }
    // As `common_speculative_draft` cuts a draft to the room there is, after the method has made it.
    const size_t made = std::min(result.size(), limit);
    std::copy_n(result.begin(), made, draft);
    return made;
}

void llama_copying_accept(llama_copying *copying, uint16_t n_accepted) {
    switch (copying->which) {
    case llama_copying::method::simple:
        break;
    case llama_copying::method::map:
        common_ngram_map_accept(*copying->map, n_accepted);
        break;
    case llama_copying::method::mod:
        copying->mod->accept(n_accepted);
        break;
    }
}
