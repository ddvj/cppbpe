// Direct one-shot timing probe (sanity check for the nanobench numbers).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "encoder.h"
#include "pretok_peek2.h"
#include "pretok_regex.h"
#include "vocab.h"

using namespace cppbpe;
using clk = std::chrono::steady_clock;

static std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char** argv) {
    std::string vocab_path = argc > 1 ? argv[1] : "data/cl100k_base.tiktoken";
    std::string corpus = argc > 2 ? argv[2] : "data/bench_en.txt";
    std::string text = read_file(corpus);
    double mb = static_cast<double>(text.size()) / 1e6;

    Vocab vocab = Vocab::load_tiktoken(vocab_path);
    RegexPretokenizer rx;
    Peek2Pretokenizer pk;
    std::vector<std::pair<std::size_t, std::size_t>> segs;

    // Best-of-N (peak throughput), matching the Rust baseline's methodology.
    constexpr int REPS = 5;
    auto timeit = [&](const char* name, auto&& fn) {
        fn(); // warm
        double best = 1e300;
        for (int i = 0; i < REPS; ++i) {
            auto t0 = clk::now();
            fn();
            auto t1 = clk::now();
            best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
        }
        std::printf("%-16s %8.2f ms   %7.1f MB/s\n", name, best * 1e3, mb / best);
    };

    std::printf("corpus %s (%.2f MB)\n", corpus.c_str(), mb);
    timeit("PCRE2 pretok", [&] { segs.clear(); rx.split(text, segs); });
    std::printf("   (%zu segments)\n", segs.size());
    timeit("Peek2 pretok", [&] { segs.clear(); pk.split(text, segs); });
    std::printf("   (%zu segments)\n", segs.size());

    Encoder er(vocab, rx), ep(vocab, pk);
    std::vector<Rank> ids;
    timeit("encode (PCRE2)", [&] { ids = er.encode_ordinary(text); });
    std::printf("   (%zu tokens)\n", ids.size());
    timeit("encode (Peek2)", [&] { ids = ep.encode_ordinary(text); });
    std::printf("   (%zu tokens)\n", ids.size());
    return 0;
}
