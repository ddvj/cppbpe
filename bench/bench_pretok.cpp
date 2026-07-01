// Throughput benchmarks: Peek2 vs PCRE2 pretokenization, and full encode, per
// corpus. Reports MB/s, the Peek2 speedup, and the Amdahl decomposition
// (pretokenization as a fraction of total encode time).
#define ANKERL_NANOBENCH_IMPLEMENT
#include <nanobench.h>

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
using ankerl::nanobench::Bench;
using ankerl::nanobench::Result;

static std::string read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char** argv) {
    std::string vocab_path = argc > 1 ? argv[1] : "data/cl100k_base.tiktoken";
    std::vector<std::string> corpora;
    for (int i = 2; i < argc; ++i) corpora.emplace_back(argv[i]);
    if (corpora.empty()) corpora = {"data/bench_en.txt", "data/bench_code.txt"};

    Vocab vocab = Vocab::load_tiktoken(vocab_path);
    RegexPretokenizer regex;
    Peek2Pretokenizer peek2;
    Encoder enc_regex(vocab, regex);
    Encoder enc_peek2(vocab, peek2);

    auto mbps = [](const Result& r, std::size_t bytes) {
        double secs = r.average(Result::Measure::elapsed); // seconds per op
        return (static_cast<double>(bytes) / secs) / 1e6;
    };

    for (const auto& path : corpora) {
        std::string text = read_file(path);
        if (text.empty()) {
            std::fprintf(stderr, "skip missing/empty corpus: %s\n", path.c_str());
            continue;
        }
        std::printf("\n=== %s (%.2f MB) ===\n", path.c_str(),
                    static_cast<double>(text.size()) / 1e6);

        std::vector<std::pair<std::size_t, std::size_t>> segs;
        std::vector<Rank> ids;

        Bench b;
        b.batch(text.size()).unit("B").relative(true).warmup(1).epochs(5).minEpochIterations(1);
        b.run("PCRE2 pretok", [&] {
            segs.clear();
            regex.split(text, segs);
            ankerl::nanobench::doNotOptimizeAway(segs.size());
        });
        b.run("Peek2 pretok", [&] {
            segs.clear();
            peek2.split(text, segs);
            ankerl::nanobench::doNotOptimizeAway(segs.size());
        });
        b.run("encode (PCRE2)", [&] {
            ids = enc_regex.encode_ordinary(text);
            ankerl::nanobench::doNotOptimizeAway(ids.size());
        });
        b.run("encode (Peek2)", [&] {
            ids = enc_peek2.encode_ordinary(text);
            ankerl::nanobench::doNotOptimizeAway(ids.size());
        });

        const auto& rs = b.results();
        double pcre_pre = mbps(rs[0], text.size());
        double peek_pre = mbps(rs[1], text.size());
        double enc_pcre = mbps(rs[2], text.size());
        double enc_peek = mbps(rs[3], text.size());

        double t_pcre_pre = rs[0].average(Result::Measure::elapsed);
        double t_peek_pre = rs[1].average(Result::Measure::elapsed);
        double t_enc_pcre = rs[2].average(Result::Measure::elapsed);
        double t_enc_peek = rs[3].average(Result::Measure::elapsed);

        std::printf("  pretokenize : PCRE2 %.1f MB/s | Peek2 %.1f MB/s | speedup %.2fx\n",
                    pcre_pre, peek_pre, peek_pre / pcre_pre);
        std::printf("  encode      : PCRE2 %.1f MB/s | Peek2 %.1f MB/s | speedup %.2fx\n",
                    enc_pcre, enc_peek, enc_peek / enc_pcre);
        std::printf("  pretok %% of encode: PCRE2 %.1f%% -> Peek2 %.1f%%\n",
                    100.0 * t_pcre_pre / t_enc_pcre, 100.0 * t_peek_pre / t_enc_peek);
    }
    return 0;
}
