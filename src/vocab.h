#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

namespace cppbpe {

using Rank = std::uint32_t;
inline constexpr Rank RANK_MAX = UINT32_MAX;

// Transparent hash/eq so we can probe the encoder with a byte-substring
// (std::string_view) without allocating a std::string for every lookup.
struct ByteStrHash {
    using is_transparent = void;
    using is_avalanching = void;
    [[nodiscard]] std::uint64_t operator()(std::string_view sv) const noexcept {
        return ankerl::unordered_dense::hash<std::string_view>{}(sv);
    }
};
struct ByteStrEq {
    using is_transparent = void;
    [[nodiscard]] bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

// token bytes -> rank. The rank IS the merge priority (tiktoken convention):
// there is no separate merges list.
using RankMap = ankerl::unordered_dense::map<std::string, Rank, ByteStrHash, ByteStrEq>;

struct Vocab {
    RankMap encoder;                  // token bytes -> rank
    std::vector<std::string> decoder; // rank -> token bytes (dense, indexed by rank)

    // Parse an OpenAI `.tiktoken` file: each line is `base64(token_bytes) <space> rank`.
    static Vocab load_tiktoken(const std::string& path);

    [[nodiscard]] std::size_t size() const noexcept { return encoder.size(); }
};

} // namespace cppbpe
