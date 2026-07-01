#include "pretok_peek2.h"

#include <cstdint>
#include <vector>

#include "categorize.h"
#include "simd_categorize.h"

namespace cppbpe {

namespace {

// Advance one codepoint from a lead byte at i by skipping continuation markers.
inline std::size_t adv(const std::uint8_t* c, std::size_t i, std::size_t n) {
    std::size_t l = 1;
    while (i + l < n && c[i + l] == CAT_CONT) ++l;
    return l;
}

inline char ascii_lower(unsigned char b) {
    return (b >= 'A' && b <= 'Z') ? static_cast<char>(b - 'A' + 'a') : static_cast<char>(b);
}

// All consumers read the precomputed category buffer `c` (length n); only the
// contraction consumer needs the raw text bytes (to identify s/d/m/t, ll/ve/re).

std::size_t consume_word(const std::uint8_t* c, std::size_t n, std::size_t pos) {
    std::uint8_t c0 = c[pos];
    std::size_t l0 = adv(c, pos, n);
    std::size_t end = pos;
    if (c0 != CAT_CRLF && c0 != CAT_LETTER && c0 != CAT_NUMBER) end += l0; // optional leading
    while (end < n && c[end] == CAT_LETTER) end += adv(c, end, n);
    return end > pos ? end : pos + l0;
}

std::size_t consume_number(const std::uint8_t* c, std::size_t n, std::size_t pos) {
    std::size_t l0 = adv(c, pos, n);
    std::size_t end = pos;
    int count = 0;
    while (end < n && count < 3 && c[end] == CAT_NUMBER) { end += adv(c, end, n); ++count; }
    return end > pos ? end : pos + l0;
}

std::size_t consume_punct(const std::uint8_t* c, std::size_t n, std::size_t pos) {
    std::uint8_t c0 = c[pos];
    std::size_t l0 = adv(c, pos, n);
    std::size_t end = pos;
    if (c0 == CAT_SPACE) end += 1; // optional single leading ASCII space
    while (end < n && (c[end] == CAT_OTHER || c[end] == CAT_QUOTE)) end += adv(c, end, n);
    while (end < n && c[end] == CAT_CRLF) end += adv(c, end, n);
    return end > pos ? end : pos + l0;
}

std::size_t consume_contraction(std::string_view t, const std::uint8_t* c, std::size_t n,
                                std::size_t pos) {
    std::size_t p1 = pos + 1; // apostrophe is ASCII
    if (p1 < n) {
        char lo1 = ascii_lower(static_cast<unsigned char>(t[p1]));
        if (lo1 == 's' || lo1 == 'd' || lo1 == 'm' || lo1 == 't') return p1 + 1;
        if (lo1 == 'l' || lo1 == 'v' || lo1 == 'r') {
            std::size_t p2 = p1 + 1;
            if (p2 < n) {
                char lo2 = ascii_lower(static_cast<unsigned char>(t[p2]));
                if ((lo1 == 'l' && lo2 == 'l') || (lo1 == 'v' && lo2 == 'e') ||
                    (lo1 == 'r' && lo2 == 'e'))
                    return p2 + 1;
            }
        }
    }
    return consume_word(c, n, pos); // apostrophe becomes Branch 1's optional leading char
}

// Branch 4 (whitespace): \s++$ | \s*[\r\n] | \s+(?!\S) | \s
std::size_t consume_whitespace(const std::uint8_t* c, std::size_t n, std::size_t pos) {
    std::size_t run_end = pos;
    while (run_end < n) {
        std::uint8_t cc = c[run_end];
        if (cc == CAT_SPACE || cc == CAT_CRLF || cc == CAT_UNIWS) run_end += adv(c, run_end, n);
        else break;
    }

    if (run_end == n) return run_end; // alt A: \s++$

    // alt B: \s*[\r\n] — up to and including the last CR/LF in the run (single bytes)
    for (std::size_t p = run_end; p > pos;) {
        std::size_t q = p - 1;
        if (c[q] == CAT_CRLF) return q + 1;
        p = q;
    }

    // alt C: \s+(?!\S) — leave the last ws char for the following word to snap
    {
        std::size_t last_start = pos, k = pos;
        while (k < run_end) { last_start = k; k += adv(c, k, n); }
        if (last_start > pos) return last_start;
    }

    // alt D: \s
    return pos + adv(c, pos, n);
}

// Reusable per-thread category buffer (avoids an allocation per split call).
thread_local std::vector<std::uint8_t> g_cats;

} // namespace

void Peek2Pretokenizer::split(std::string_view text,
                              std::vector<std::pair<std::size_t, std::size_t>>& out) const {
    const std::size_t n = text.size();
    if (n == 0) return;

    if (g_cats.size() < n) g_cats.resize(n);
    std::uint8_t* c = g_cats.data();
    categorize_bytes(text, c); // SIMD pre-pass

    std::size_t pos = 0;
    while (pos < n) {
        std::uint8_t c0 = c[pos];
        std::size_t l0 = adv(c, pos, n);
        std::uint8_t c1 = (pos + l0 < n) ? c[pos + l0] : static_cast<std::uint8_t>(CAT_OTHER);
        std::uint8_t branch = BRANCH_TABLE[c0][c1];

        std::size_t end;
        switch (branch) {
            case 0: end = consume_contraction(text, c, n, pos); break;
            case 1: end = consume_word(c, n, pos); break;
            case 2: end = consume_number(c, n, pos); break;
            case 3: end = consume_punct(c, n, pos); break;
            default: end = consume_whitespace(c, n, pos); break;
        }
        if (end <= pos) end = pos + l0; // safety
        out.emplace_back(pos, end - pos);
        pos = end;
    }
}

} // namespace cppbpe
