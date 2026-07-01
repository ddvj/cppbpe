// E-core hypothesis test: run the same batch encode under two QoS classes so the
// scheduler places worker threads on P-cores (USER_INITIATED) vs E-cores
// (BACKGROUND), and compare Peek2 (NEON SIMD) vs PCRE2-JIT (scalar) on each.
// If Peek2 leads on P-cores but not on E-cores, that explains the 4->8 crossover.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <pthread/qos.h>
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

static std::vector<std::string_view> chunk(const std::string& t, std::size_t target = 4096) {
    std::vector<std::string_view> docs;
    std::size_t n = t.size(), start = 0;
    while (start < n) {
        std::size_t end = std::min(start + target, n);
        if (end < n) { while (end < n && t[end] != '\n') ++end; if (end < n) ++end; }
        docs.emplace_back(t.data() + start, end - start);
        start = end;
    }
    return docs;
}

static double run(const Encoder& enc, const std::vector<std::string_view>& docs,
                  unsigned nthreads, qos_class_t qos) {
    std::vector<std::vector<Rank>> out(docs.size());
    auto body = [&](std::atomic<std::size_t>& next) {
        pthread_set_qos_class_self_np(qos, 0); // bias this worker to P- or E-cores
        std::size_t i;
        while ((i = next.fetch_add(1, std::memory_order_relaxed)) < docs.size())
            out[i] = enc.encode_ordinary(docs[i]);
    };
    double best = 1e300;
    for (int r = 0; r < 4; ++r) {
        std::atomic<std::size_t> next{0};
        auto t0 = clk::now();
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < nthreads; ++t) pool.emplace_back(body, std::ref(next));
        for (auto& th : pool) th.join();
        best = std::min(best, std::chrono::duration<double>(clk::now() - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    std::string vocab_path = argc > 1 ? argv[1] : "data/cl100k_base.tiktoken";
    std::string corpus = argc > 2 ? argv[2] : "data/bench_en.txt";
    unsigned nthreads = argc > 3 ? static_cast<unsigned>(std::stoul(argv[3])) : 4;

    std::string text = read_file(corpus);
    auto docs = chunk(text);
    double mb = static_cast<double>(text.size()) / 1e6;

    Vocab vocab = Vocab::load_tiktoken(vocab_path);
    RegexPretokenizer regex;
    Peek2Pretokenizer peek2;
    Encoder enc_regex(vocab, regex), enc_peek2(vocab, peek2);

    std::printf("%s: %.2f MB, %zu docs, %u threads/run\n\n", corpus.c_str(), mb, docs.size(), nthreads);

    struct Q { const char* name; qos_class_t q; };
    Q qoses[] = {{"P-cores (USER_INITIATED)", QOS_CLASS_USER_INITIATED},
                 {"E-cores (BACKGROUND)", QOS_CLASS_BACKGROUND}};

    for (auto& qo : qoses) {
        double tp = mb / run(enc_peek2, docs, nthreads, qo.q);
        double tr = mb / run(enc_regex, docs, nthreads, qo.q);
        std::printf("%-26s  Peek2 %6.1f MB/s | PCRE2 %6.1f MB/s | Peek2/PCRE2 %.2fx\n",
                    qo.name, tp, tr, tp / tr);
    }
    return 0;
}
