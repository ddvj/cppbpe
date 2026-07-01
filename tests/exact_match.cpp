// Exact-match correctness gate: re-encode every document in data/oracle.tsv and
// assert the token IDs are identical to tiktoken's. Exits non-zero on any mismatch.
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "b64.h"
#include "encoder.h"
#include "pretok_regex.h"
#include "vocab.h"

using namespace cppbpe;

namespace {

std::vector<Rank> parse_ids(const std::string& csv) {
    std::vector<Rank> ids;
    if (csv.empty()) return ids;
    std::size_t pos = 0;
    while (pos < csv.size()) {
        std::size_t comma = csv.find(',', pos);
        if (comma == std::string::npos) comma = csv.size();
        ids.push_back(static_cast<Rank>(std::stoul(csv.substr(pos, comma - pos))));
        pos = comma + 1;
    }
    return ids;
}

std::string snippet(const std::string& s, std::size_t max = 60) {
    std::string out;
    for (std::size_t i = 0; i < s.size() && out.size() < max; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') out += "\\r";
        else if (c < 0x20) out += '?';
        else out += static_cast<char>(c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string vocab_path = argc > 1 ? argv[1] : "data/cl100k_base.tiktoken";
    std::string oracle_path = argc > 2 ? argv[2] : "data/oracle.tsv";

    Vocab vocab = Vocab::load_tiktoken(vocab_path);
    RegexPretokenizer pretok;
    Encoder enc(vocab, pretok);

    std::ifstream f(oracle_path);
    if (!f) {
        std::cerr << "cannot open oracle: " << oracle_path << "\n";
        return 2;
    }

    std::size_t total = 0, passed = 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::size_t tab = line.find('\t');
        std::string text = b64_decode(std::string_view(line).substr(0, tab));
        std::vector<Rank> expected =
            parse_ids(tab == std::string::npos ? std::string() : line.substr(tab + 1));

        std::vector<Rank> got = enc.encode_ordinary(text);
        ++total;
        if (got == expected) {
            ++passed;
            continue;
        }

        std::cerr << "MISMATCH doc #" << total << " (\"" << snippet(text) << "\")\n";
        std::size_t n = std::min(expected.size(), got.size());
        std::size_t d = 0;
        while (d < n && expected[d] == got[d]) ++d;
        std::cerr << "  first divergence at token " << d << " (expected "
                  << expected.size() << " tokens, got " << got.size() << ")\n";
        auto dump = [](const char* tag, const std::vector<Rank>& v, std::size_t at) {
            std::cerr << "  " << tag << ":";
            for (std::size_t i = (at > 3 ? at - 3 : 0); i < v.size() && i < at + 4; ++i)
                std::cerr << ' ' << v[i];
            std::cerr << "\n";
        };
        dump("expected", expected, d);
        dump("got     ", got, d);
    }

    std::cout << passed << "/" << total << " documents exact-match";
    if (passed == total) {
        std::cout << "  ✓ CORRECTNESS GATE PASSED\n";
        return 0;
    }
    std::cout << "  ✗ FAILED\n";
    return 1;
}
