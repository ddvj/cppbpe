// Peek2 validation: (1) segment boundaries identical to the PCRE2 baseline over
// the oracle documents, (2) end-to-end token IDs identical to the oracle, and
// (3) a differential fuzzer comparing Peek2 vs PCRE2 segmentation over random
// valid-UTF-8 strings. Exits non-zero on any divergence.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "b64.h"
#include "encoder.h"
#include "pretok_peek2.h"
#include "pretok_regex.h"
#include "vocab.h"

using namespace cppbpe;

namespace {

using Segs = std::vector<std::pair<std::size_t, std::size_t>>;

std::string append_utf8(std::string& s, std::int32_t cp) {
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

std::string show(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else if (c < 0x20 || c >= 0x7F) { char b[8]; std::snprintf(b, sizeof b, "\\x%02X", c); o += b; }
        else o += static_cast<char>(c);
    }
    return o;
}

} // namespace

int main(int argc, char** argv) {
    std::string vocab_path = argc > 1 ? argv[1] : "data/cl100k_base.tiktoken";
    std::string oracle_path = argc > 2 ? argv[2] : "data/oracle.tsv";

    RegexPretokenizer regex;
    Peek2Pretokenizer peek2;

    std::size_t seg_total = 0, seg_pass = 0;
    std::size_t e2e_total = 0, e2e_pass = 0;
    bool have_vocab = false;
    Vocab vocab;
    {
        std::ifstream vf(vocab_path, std::ios::binary);
        if (vf) { have_vocab = true; }
    }
    if (have_vocab) vocab = Vocab::load_tiktoken(vocab_path);

    // (1)+(2) over oracle documents
    std::ifstream f(oracle_path);
    if (f) {
        std::string line;
        Encoder enc_regex = have_vocab ? Encoder(vocab, regex) : Encoder(vocab, regex);
        Encoder enc_peek2(vocab, peek2);
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::size_t tab = line.find('\t');
            std::string text = b64_decode(std::string_view(line).substr(0, tab));

            Segs a, b;
            regex.split(text, a);
            peek2.split(text, b);
            ++seg_total;
            if (a == b) {
                ++seg_pass;
            } else {
                std::cerr << "SEG MISMATCH (\"" << show(text) << "\")\n";
                std::cerr << "  regex " << a.size() << " segs, peek2 " << b.size() << " segs\n";
            }

            if (have_vocab) {
                ++e2e_total;
                if (enc_regex.encode_ordinary(text) == enc_peek2.encode_ordinary(text)) ++e2e_pass;
                else std::cerr << "E2E MISMATCH (\"" << show(text) << "\")\n";
            }
        }
    }

    // (3) differential fuzzer over a curated alphabet (valid UTF-8 codepoints)
    std::vector<std::int32_t> alphabet = {
        ' ', '\t', '\n', '\r', 0x0B, 0x0C, '\'', '"', '.', ',', '!', '?', '-', '_',
        '/', '\\', '#', '@', '(', ')', '[', ']', '{', '}', '+', '=', '*', '&', '%', '$',
        'a', 'b', 'c', 'A', 'B', 'C', 'z', 'Q',
        '0', '1', '2', '5', '9',
        0xE9 /*é*/, 0xDF /*ß*/, 0x4E2D /*中*/, 0x3042 /*あ*/, 0x1F600 /*😀*/,
        0xA0 /*nbsp*/, 0x3000 /*ideographic space*/, 0x2009 /*thin space*/,
    };
    std::mt19937 rng(12345);
    std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
    std::uniform_int_distribution<int> lendist(0, 24);

    const int FUZZ_N = 200000;
    std::size_t fuzz_pass = 0;
    int shown = 0;
    for (int it = 0; it < FUZZ_N; ++it) {
        std::string s;
        int len = lendist(rng);
        for (int i = 0; i < len; ++i) append_utf8(s, alphabet[pick(rng)]);
        Segs a, b;
        regex.split(s, a);
        peek2.split(s, b);
        if (a == b) {
            ++fuzz_pass;
        } else if (shown++ < 10) {
            std::cerr << "FUZZ MISMATCH (\"" << show(s) << "\")\n";
            auto dump = [&](const char* tag, const Segs& segs) {
                std::cerr << "  " << tag << ":";
                for (auto [o, l] : segs) std::cerr << " [" << show(s.substr(o, l)) << "]";
                std::cerr << "\n";
            };
            dump("regex", a);
            dump("peek2", b);
        }
    }

    std::cout << "segments:  " << seg_pass << "/" << seg_total << " docs match PCRE2\n";
    std::cout << "end-to-end: " << e2e_pass << "/" << e2e_total << " docs match (Peek2 vs regex ids)\n";
    std::cout << "fuzz:      " << fuzz_pass << "/" << FUZZ_N << " random strings match\n";

    bool ok = (seg_pass == seg_total) && (e2e_pass == e2e_total) &&
              (fuzz_pass == static_cast<std::size_t>(FUZZ_N));
    std::cout << (ok ? "  ✓ PEEK2 VALIDATION PASSED\n" : "  ✗ FAILED\n");
    return ok ? 0 : 1;
}
