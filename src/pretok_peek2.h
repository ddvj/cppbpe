#pragma once

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include "pretok.h"

namespace cppbpe {

// Regex-free cl100k_base pretokenizer (Peek2, arXiv 2601.05833). Decides the
// branch from the categories of the current and next codepoint via a 7x7 table,
// then a per-branch consumer reproduces that regex alternative bug-for-bug.
class Peek2Pretokenizer : public IPretokenizer {
public:
    void split(std::string_view text,
               std::vector<std::pair<std::size_t, std::size_t>>& out) const override;
};

} // namespace cppbpe
