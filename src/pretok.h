#pragma once

#include <cstddef>
#include <string_view>
#include <utility>
#include <vector>

namespace cppbpe {

// A pretokenizer splits text into pieces (byte ranges). cl100k feeds each piece
// to byte_pair_encode independently.
struct IPretokenizer {
    virtual ~IPretokenizer() = default;
    // Append (byte offset, byte length) of each piece into `out`.
    virtual void split(std::string_view text,
                       std::vector<std::pair<std::size_t, std::size_t>>& out) const = 0;
};

} // namespace cppbpe
