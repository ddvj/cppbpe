#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include <algorithm>
#include <fstream>
#include <string>

#include "bpe.h"
#include "vocab.h"

using namespace cppbpe;

namespace {
Vocab make_vocab(std::initializer_list<std::pair<std::string, Rank>> items) {
    Vocab v;
    Rank mx = 0;
    for (const auto& [s, r] : items) {
        v.encoder.emplace(s, r);
        mx = std::max(mx, r);
    }
    v.decoder.assign(static_cast<std::size_t>(mx) + 1, std::string());
    for (const auto& [s, r] : v.encoder) v.decoder[r] = s;
    return v;
}
} // namespace

// Mirrors tiktoken's own byte_pair_split unit cases (src/lib.rs).
TEST_CASE("merge core: abcd -> ab|cd") {
    Vocab v = make_vocab({{"ab", 0}, {"cd", 1}});
    CHECK(byte_pair_encode("abcd", v) == std::vector<Rank>{0, 1});
}

TEST_CASE("merge core: abab -> ab|ab") {
    Vocab v = make_vocab({{"ab", 0}, {"cd", 1}});
    CHECK(byte_pair_encode("abab", v) == std::vector<Rank>{0, 0});
}

TEST_CASE("merge core: rank order decides the merge") {
    // Both "ab" and "bc" exist; lower rank wins first.
    Vocab v = make_vocab({{"a", 0}, {"b", 1}, {"c", 2}, {"bc", 3}, {"ab", 4}});
    // "abc": pairs ab(4), bc(3) -> merge bc first -> a|bc
    CHECK(byte_pair_encode("abc", v) == std::vector<Rank>{0, 3});
}

TEST_CASE("merge core: single byte and empty") {
    Vocab v = make_vocab({{"a", 7}});
    CHECK(byte_pair_encode("a", v) == std::vector<Rank>{7});
    CHECK(byte_pair_encode("", v).empty());
}

TEST_CASE("linear and heap paths agree on long pieces") {
    const std::string path = std::string(PROJECT_DATA_DIR) + "/cl100k_base.tiktoken";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        MESSAGE("cl100k vocab not found, skipping: " << path);
        return;
    }
    f.close();
    Vocab v = Vocab::load_tiktoken(path);

    std::vector<std::string> longs = {
        std::string(200, 'a'),
        std::string(150, ' '),
        "abcabcabc" + std::string(120, 'x') + "yzyzyz",
        "supercalifragilisticexpialidocious" + std::string(80, '!'),
        std::string(64, 'a') + std::string(64, 'b') + std::string(64, 'c'),
        "0123456789" + std::string(100, '0') + "abcdefghij",
    };
    for (const auto& s : longs) {
        REQUIRE(s.size() >= 100); // exercises the heap dispatch
        auto lin = detail::bpe_linear(s, v);
        auto hep = detail::bpe_heap(s, v);
        CHECK(lin == hep);
        CHECK(byte_pair_encode(s, v) == hep);
    }
}

TEST_CASE("load cl100k vocab") {
    const std::string path = std::string(PROJECT_DATA_DIR) + "/cl100k_base.tiktoken";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        MESSAGE("cl100k vocab not found, skipping: " << path);
        return;
    }
    f.close();
    Vocab v = Vocab::load_tiktoken(path);
    CHECK(v.size() == 100256);
    // Every single byte must be a token (byte-level vocab).
    for (int b = 0; b < 256; ++b) {
        std::string one(1, static_cast<char>(b));
        CHECK(v.encoder.find(std::string_view(one)) != v.encoder.end());
    }
}
