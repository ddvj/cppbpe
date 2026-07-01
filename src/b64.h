#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace cppbpe {

// Standard (padded) base64 decode. Used for `.tiktoken` vocab tokens and for
// the oracle TSV (which base64-encodes raw UTF-8 document text).
inline std::string b64_decode(std::string_view in) {
    static const std::array<std::int8_t, 256> table = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        const std::string_view alpha =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (std::size_t i = 0; i < alpha.size(); ++i)
            t[static_cast<unsigned char>(alpha[i])] = static_cast<std::int8_t>(i);
        return t;
    }();

    std::string out;
    out.reserve(in.size() * 3 / 4 + 1);
    int val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        std::int8_t d = table[c];
        if (d < 0) continue;
        val = (val << 6) | d;
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<char>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

inline std::string b64_encode(std::string_view in) {
    static const char* A =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    std::size_t i = 0;
    for (; i + 3 <= in.size(); i += 3) {
        unsigned v = (static_cast<unsigned char>(in[i]) << 16) |
                     (static_cast<unsigned char>(in[i + 1]) << 8) |
                     static_cast<unsigned char>(in[i + 2]);
        out.push_back(A[(v >> 18) & 63]);
        out.push_back(A[(v >> 12) & 63]);
        out.push_back(A[(v >> 6) & 63]);
        out.push_back(A[v & 63]);
    }
    if (i + 1 == in.size()) {
        unsigned v = static_cast<unsigned char>(in[i]) << 16;
        out.push_back(A[(v >> 18) & 63]);
        out.push_back(A[(v >> 12) & 63]);
        out += "==";
    } else if (i + 2 == in.size()) {
        unsigned v = (static_cast<unsigned char>(in[i]) << 16) |
                     (static_cast<unsigned char>(in[i + 1]) << 8);
        out.push_back(A[(v >> 18) & 63]);
        out.push_back(A[(v >> 12) & 63]);
        out.push_back(A[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

} // namespace cppbpe
