#include "categorize.h"

#include <utf8proc.h>

namespace cppbpe {

// Rows = cat0 (current char), cols = cat1 (next char). Filled in regex priority
// order so the highest-priority branch claims each cell (paper §3.2).
const std::uint8_t BRANCH_TABLE[7][7] = {
    /* cat0=0 OTHER  */ {3, 3, 3, 3, 1, 3, 3},
    /* cat0=1 SPACE  */ {3, 4, 3, 4, 1, 4, 4},
    /* cat0=2 QUOTE  */ {3, 3, 3, 3, 0, 3, 3},
    /* cat0=3 CRLF   */ {4, 4, 4, 4, 4, 4, 4},
    /* cat0=4 LETTER */ {1, 1, 1, 1, 1, 1, 1},
    /* cat0=5 UNIWS  */ {4, 4, 4, 4, 1, 4, 4},
    /* cat0=6 NUMBER */ {2, 2, 2, 2, 2, 2, 2},
};

std::size_t decode_cp(std::string_view text, std::size_t pos, std::int32_t& cp) {
    utf8proc_int32_t c = 0;
    utf8proc_ssize_t r = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(text.data() + pos),
        static_cast<utf8proc_ssize_t>(text.size() - pos), &c);
    if (r < 1) {
        cp = static_cast<unsigned char>(text[pos]);
        return 1;
    }
    cp = c;
    return static_cast<std::size_t>(r);
}

// Non-ASCII members of the Unicode White_Space property (matches PCRE2 `\s`
// under PCRE2_UCP). ASCII whitespace is handled directly in categorize().
static bool is_unicode_ws(std::int32_t cp) {
    switch (cp) {
        case 0x85:   case 0xA0:   case 0x1680:
        case 0x2000: case 0x2001: case 0x2002: case 0x2003: case 0x2004:
        case 0x2005: case 0x2006: case 0x2007: case 0x2008: case 0x2009: case 0x200A:
        case 0x2028: case 0x2029: case 0x202F: case 0x205F: case 0x3000:
            return true;
        default:
            return false;
    }
}

Category categorize(std::int32_t cp) {
    if (cp == ' ') return CAT_SPACE;
    if (cp == '\'') return CAT_QUOTE;
    if (cp == '\r' || cp == '\n') return CAT_CRLF;
    if (cp == '\t' || cp == 0x0B || cp == 0x0C) return CAT_UNIWS; // HT, VT, FF

    if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return CAT_LETTER;
        if (cp >= '0' && cp <= '9') return CAT_NUMBER;
        return CAT_OTHER;
    }

    if (is_unicode_ws(cp)) return CAT_UNIWS;

    switch (utf8proc_category(cp)) {
        case UTF8PROC_CATEGORY_LU:
        case UTF8PROC_CATEGORY_LL:
        case UTF8PROC_CATEGORY_LT:
        case UTF8PROC_CATEGORY_LM:
        case UTF8PROC_CATEGORY_LO:
            return CAT_LETTER;
        case UTF8PROC_CATEGORY_ND:
        case UTF8PROC_CATEGORY_NL:
        case UTF8PROC_CATEGORY_NO:
            return CAT_NUMBER;
        default:
            return CAT_OTHER;
    }
}

} // namespace cppbpe
