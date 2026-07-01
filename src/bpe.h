#pragma once

#include <string_view>
#include <vector>

#include "vocab.h"

namespace cppbpe {

// Byte-pair-encode a single pretokenized piece into token ranks, following
// tiktoken's algorithm: repeatedly merge the adjacent pair whose concatenated
// bytes have the lowest rank in the vocab. Dispatches to a linear min-rank scan
// for short pieces (<100 bytes) and a heap with lazy invalidation for long ones.
std::vector<Rank> byte_pair_encode(std::string_view piece, const Vocab& vocab);

namespace detail {
// Both produce identical output; exposed for cross-validation and benchmarking.
std::vector<Rank> bpe_linear(std::string_view piece, const Vocab& vocab);
std::vector<Rank> bpe_heap(std::string_view piece, const Vocab& vocab);
} // namespace detail

} // namespace cppbpe
