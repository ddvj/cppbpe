#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cppbpe {

// Peek2 categories (paper §3.1). Smaller subsets take precedence.
enum Category : std::uint8_t {
    CAT_OTHER = 0,  // all other scalars (incl. ASCII punctuation/symbols)
    CAT_SPACE = 1,  // ASCII space ' '
    CAT_QUOTE = 2,  // ASCII single quote '\''
    CAT_CRLF = 3,   // ASCII CR or LF
    CAT_LETTER = 4, // Unicode Letter
    CAT_UNIWS = 5,  // Unicode Whitespace other than space/CR/LF (\t, \v, \f, ...)
    CAT_NUMBER = 6, // Unicode Number
};

// The 7x7 branch decision table (paper Table 1). BRANCH_TABLE[cat0][cat1] ->
// branch index 0..4 (0=contraction, 1=word, 2=number, 3=punct, 4=whitespace).
extern const std::uint8_t BRANCH_TABLE[7][7];

// Decode one UTF-8 codepoint at text[pos]; returns its byte length (>=1) and
// writes the codepoint to `cp`. On invalid UTF-8, consumes one byte.
std::size_t decode_cp(std::string_view text, std::size_t pos, std::int32_t& cp);

// PeekCategorize (paper Fig. 3).
Category categorize(std::int32_t cp);

} // namespace cppbpe
