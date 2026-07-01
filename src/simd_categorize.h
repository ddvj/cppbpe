#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cppbpe {

// Marker written to continuation-byte positions in the category buffer (distinct
// from the 0..6 categories). Lead bytes carry the codepoint's Peek2 category.
inline constexpr std::uint8_t CAT_CONT = 0xFF;

// Fill cats[0..text.size()) so that cats[i] is the Peek2 category of the codepoint
// starting at byte i (lead byte), and CAT_CONT for UTF-8 continuation bytes.
// ASCII runs are categorized with SIMD (NEON when available); multibyte codepoints
// fall back to scalar decode + utf8proc classification.
void categorize_bytes(std::string_view text, std::uint8_t* cats);

} // namespace cppbpe
