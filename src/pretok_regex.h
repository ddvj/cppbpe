#pragma once

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

#include "pretok.h"

namespace cppbpe {

// cl100k_base pretokenizer, implemented with PCRE2 (needs lookahead + possessive
// quantifiers, which RE2 / std::regex cannot do). This is the regex baseline that
// Peek2 must reproduce bug-for-bug.
class RegexPretokenizer : public IPretokenizer {
public:
    RegexPretokenizer();
    ~RegexPretokenizer() override;
    RegexPretokenizer(const RegexPretokenizer&) = delete;
    RegexPretokenizer& operator=(const RegexPretokenizer&) = delete;

    void split(std::string_view text,
               std::vector<std::pair<std::size_t, std::size_t>>& out) const override;

private:
    void* code_;      // pcre2_code*
    bool jit_ = false; // whether JIT compilation succeeded
};

} // namespace cppbpe
