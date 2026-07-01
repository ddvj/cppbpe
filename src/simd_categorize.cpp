#include "simd_categorize.h"

#include "categorize.h"

#if defined(__ARM_NEON) && !defined(CPPBPE_NO_SIMD)
#include <arm_neon.h>
#endif

namespace cppbpe {

namespace {

// Categorize one non-ASCII (or tail) codepoint scalar-ly, writing its category at
// the lead byte and CAT_CONT at continuation bytes. Returns the codepoint length.
inline std::size_t scalar_cp(std::string_view text, std::size_t i, std::uint8_t* cats) {
    std::int32_t cp;
    std::size_t len = decode_cp(text, i, cp);
    cats[i] = static_cast<std::uint8_t>(categorize(cp));
    for (std::size_t k = 1; k < len; ++k) cats[i + k] = CAT_CONT;
    return len;
}

#if defined(__ARM_NEON) && !defined(CPPBPE_NO_SIMD)
// Categorize 16 ASCII bytes at once. Classes are mutually exclusive, so masked
// constants are simply OR-ed / selected together. Must match categorize() exactly.
inline void categorize16(const std::uint8_t* p, std::uint8_t* out) {
    uint8x16_t v = vld1q_u8(p);
    uint8x16_t cat = vdupq_n_u8(0); // CAT_OTHER

    cat = vbslq_u8(vceqq_u8(v, vdupq_n_u8(0x20)), vdupq_n_u8(1), cat); // space
    cat = vbslq_u8(vceqq_u8(v, vdupq_n_u8(0x27)), vdupq_n_u8(2), cat); // '\''

    uint8x16_t crlf = vorrq_u8(vceqq_u8(v, vdupq_n_u8(0x0D)), vceqq_u8(v, vdupq_n_u8(0x0A)));
    cat = vbslq_u8(crlf, vdupq_n_u8(3), cat); // CR/LF

    uint8x16_t tvf = vorrq_u8(vorrq_u8(vceqq_u8(v, vdupq_n_u8(0x09)),
                                       vceqq_u8(v, vdupq_n_u8(0x0B))),
                              vceqq_u8(v, vdupq_n_u8(0x0C)));
    cat = vbslq_u8(tvf, vdupq_n_u8(5), cat); // tab/VT/FF

    uint8x16_t upper = vandq_u8(vcgeq_u8(v, vdupq_n_u8(0x41)), vcleq_u8(v, vdupq_n_u8(0x5A)));
    uint8x16_t lower = vandq_u8(vcgeq_u8(v, vdupq_n_u8(0x61)), vcleq_u8(v, vdupq_n_u8(0x7A)));
    cat = vbslq_u8(vorrq_u8(upper, lower), vdupq_n_u8(4), cat); // letters

    uint8x16_t digit = vandq_u8(vcgeq_u8(v, vdupq_n_u8(0x30)), vcleq_u8(v, vdupq_n_u8(0x39)));
    cat = vbslq_u8(digit, vdupq_n_u8(6), cat); // digits

    vst1q_u8(out, cat);
}
#endif

} // namespace

void categorize_bytes(std::string_view text, std::uint8_t* cats) {
    const std::uint8_t* d = reinterpret_cast<const std::uint8_t*>(text.data());
    const std::size_t n = text.size();
    std::size_t i = 0;

#if defined(__ARM_NEON) && !defined(CPPBPE_NO_SIMD)
    while (i + 16 <= n) {
        uint8x16_t v = vld1q_u8(d + i);
        if (vmaxvq_u8(v) < 0x80) { // whole 16-byte chunk is ASCII
            categorize16(d + i, cats + i);
            i += 16;
        } else {
            i += scalar_cp(text, i, cats); // one codepoint, then re-check the window
        }
    }
#endif

    while (i < n) {
        unsigned char b = d[i];
        if (b < 0x80) {
            cats[i] = static_cast<std::uint8_t>(categorize(static_cast<std::int32_t>(b)));
            i += 1;
        } else {
            i += scalar_cp(text, i, cats);
        }
    }
}

} // namespace cppbpe
