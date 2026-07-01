#pragma once

#include <string_view>
#include <vector>

#include "bpe.h"
#include "pretok.h"
#include "vocab.h"

namespace cppbpe {

// Full cl100k_base encoder: pretokenize -> per-piece byte-pair-encode, with the
// whole-piece fast path (and the vocab itself acting as the cache). The
// pretokenizer is injected, so the same encoder runs with either the PCRE2
// baseline or Peek2. `encode_ordinary` ignores special tokens, matching
// tiktoken's method of the same name.
class Encoder {
public:
    Encoder(const Vocab& vocab, const IPretokenizer& pretok)
        : vocab_(vocab), pretok_(pretok) {}

    std::vector<Rank> encode_ordinary(std::string_view text) const;

    // Encode many documents in parallel across `nthreads` worker threads (dynamic
    // load balancing via an atomic index; documents are independent). Thread-safe:
    // the vocab is shared read-only, and per-encode scratch is thread-local.
    std::vector<std::vector<Rank>> encode_batch(const std::vector<std::string_view>& docs,
                                                unsigned nthreads) const;

private:
    const Vocab& vocab_;
    const IPretokenizer& pretok_;
};

} // namespace cppbpe
