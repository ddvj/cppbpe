#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "pretok_regex.h"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace cppbpe {

// Exact cl100k_base pattern (tiktoken openai_public.py). Raw string literal so the
// regex escapes (\r \n \p \s \S) are passed through verbatim.
static const char* CL100K_PATTERN =
    R"('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s)";

RegexPretokenizer::RegexPretokenizer() {
    int errcode = 0;
    PCRE2_SIZE erroffset = 0;
    pcre2_code* code = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(CL100K_PATTERN), PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroffset, nullptr);
    if (code == nullptr) {
        PCRE2_UCHAR buf[256];
        pcre2_get_error_message(errcode, buf, sizeof(buf));
        throw std::runtime_error("pcre2_compile failed at offset " +
                                 std::to_string(erroffset) + ": " +
                                 reinterpret_cast<const char*>(buf));
    }
    // JIT-compile for throughput (orders of magnitude faster than the interpreter
    // for this pattern). rc == 0 means JIT is available and was used.
    int jit_rc = pcre2_jit_compile(code, PCRE2_JIT_COMPLETE);
    jit_ = (jit_rc == 0);
    if (!jit_)
        std::fprintf(stderr, "[pcre2] JIT unavailable (rc=%d); using interpreter\n", jit_rc);
    code_ = code;
}

RegexPretokenizer::~RegexPretokenizer() {
    pcre2_code_free(static_cast<pcre2_code*>(code_));
}

void RegexPretokenizer::split(std::string_view text,
                              std::vector<std::pair<std::size_t, std::size_t>>& out) const {
    auto* code = static_cast<pcre2_code*>(code_);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(code, nullptr);
    auto subject = reinterpret_cast<PCRE2_SPTR>(text.data());
    PCRE2_SIZE len = text.size();
    PCRE2_SIZE start = 0;

    while (start <= len) {
        int rc = jit_ ? pcre2_jit_match(code, subject, len, start, 0, md, nullptr)
                      : pcre2_match(code, subject, len, start, 0, md, nullptr);
        if (rc < 0) break; // no further match
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        PCRE2_SIZE s = ov[0];
        PCRE2_SIZE e = ov[1];
        if (e == s) { // empty match: advance to avoid an infinite loop
            start = s + 1;
            continue;
        }
        out.emplace_back(static_cast<std::size_t>(s), static_cast<std::size_t>(e - s));
        start = e;
    }
    pcre2_match_data_free(md);
}

} // namespace cppbpe
