// Multi-threaded batch encoding scaling: aggregate throughput (MB/s) at
// 1/2/4/8/hw threads, for both the Peek2 and PCRE2 encoders. Documents are the
// corpus chunked at ~4 KB boundaries (identical rule to the Rust baseline).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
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

// Split into documents: cut at the first '\n' at/after each `target`-byte boundary.
static std::vector<std::string_view> chunk(const std::string& t, std::size_t target = 4096) {
    std::vector<std::string_view> docs;
    std::size_t n = t.size(), start = 0;
    while (start < n) {
        std::size_t end = std::min(start + target, n);
        if (end < n) {
            while (end < n && t[end] != '\n') ++end;
            if (end < n) ++end;
        }
        docs.emplace_back(t.data() + start, end - start);
        start = end;
    }
    return docs;
}

int main(int argc, char** argv) {
    std::string vocab_path = argc > 1 ? argv[1] : "data/cl100k_base.tiktoken";
    std::string corpus_path = argc > 2 ? argv[2] : "data/bench_en.txt";

    std::string text = read_file(corpus_path);
    auto docs = chunk(text);
    double mb = static_cast<double>(text.size()) / 1e6;

    Vocab vocab = Vocab::load_tiktoken(vocab_path);
    RegexPretokenizer regex;
    Peek2Pretokenizer peek2;
    Encoder enc_regex(vocab, regex);
    Encoder enc_peek2(vocab, peek2);

    unsigned hw = std::thread::hardware_concurrency();
    std::vector<unsigned> thread_counts = {1, 2, 4, 8};
    if (hw > 8) thread_counts.push_back(hw);

    std::printf("corpus %s: %.2f MB in %zu docs; hardware_concurrency=%u\n\n",
                corpus_path.c_str(), mb, docs.size(), hw);

    auto run = [&](const char* name, const Encoder& enc) {
        std::printf("%-16s  threads |   MB/s | scaling\n", name);
        double base = 0;
        for (unsigned nt : thread_counts) {
            enc.encode_batch(docs, nt); // warm
            double best = 1e300;
            for (int r = 0; r < 3; ++r) {
                auto t0 = clk::now();
                auto res = enc.encode_batch(docs, nt);
                double s = std::chrono::duration<double>(clk::now() - t0).count();
                best = std::min(best, s);
            }
            double mbps = mb / best;
            if (nt == 1) base = mbps;
            std::printf("%-16s  %6u  | %6.1f | %5.2fx\n", "", nt, mbps, mbps / base);
        }
        std::printf("\n");
    };

    run("Peek2 (NEON)", enc_peek2);
    run("PCRE2-JIT", enc_regex);
    return 0;
}
