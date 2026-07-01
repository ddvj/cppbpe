#include "encoder.h"

#include <atomic>
#include <thread>

namespace cppbpe {

std::vector<Rank> Encoder::encode_ordinary(std::string_view text) const {
    std::vector<std::pair<std::size_t, std::size_t>> pieces;
    pretok_.split(text, pieces);

    std::vector<Rank> out;
    out.reserve(pieces.size());
    for (auto [off, len] : pieces) {
        std::string_view piece = text.substr(off, len);
        // Whole-piece fast path: if the piece is itself a token, skip BPE.
        auto it = vocab_.encoder.find(piece);
        if (it != vocab_.encoder.end()) {
            out.push_back(it->second);
        } else {
            std::vector<Rank> toks = byte_pair_encode(piece, vocab_);
            out.insert(out.end(), toks.begin(), toks.end());
        }
    }
    return out;
}

std::vector<std::vector<Rank>> Encoder::encode_batch(const std::vector<std::string_view>& docs,
                                                     unsigned nthreads) const {
    std::vector<std::vector<Rank>> out(docs.size());
    if (nthreads <= 1 || docs.size() <= 1) {
        for (std::size_t i = 0; i < docs.size(); ++i) out[i] = encode_ordinary(docs[i]);
        return out;
    }

    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        std::size_t i;
        while ((i = next.fetch_add(1, std::memory_order_relaxed)) < docs.size())
            out[i] = encode_ordinary(docs[i]);
    };

    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (unsigned t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    return out;
}

} // namespace cppbpe
