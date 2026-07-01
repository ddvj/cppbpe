// Merge-isolation harness: pretokenize a corpus, write the pieces (base64, one per
// line) to a file for the Rust side, and time cppbpe's byte_pair_encode over the
// SAME pieces. Comparing this to tiktoken's byte_pair_encode on the identical file
// isolates the BPE merge core from the pretokenizer.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "b64.h"
#include "bpe.h"
#include "pretok_peek2.h"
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
    std::string out_path = argc > 3 ? argv[3] : "/tmp/pieces.b64";

    std::string text = read_file(corpus);
    Vocab vocab = Vocab::load_tiktoken(vocab_path);
    Peek2Pretokenizer pk;

    std::vector<std::pair<std::size_t, std::size_t>> segs;
    pk.split(text, segs);

    // Materialize pieces and write them base64, one per line.
    std::vector<std::string> pieces;
    pieces.reserve(segs.size());
    std::ofstream out(out_path, std::ios::binary);
    for (auto [off, len] : segs) {
        pieces.emplace_back(text.substr(off, len));
        out << b64_encode(pieces.back()) << '\n';
    }
    out.close();

    // Time cppbpe byte_pair_encode over every piece (merge core only).
    double best = 1e300;
    std::size_t ntok = 0;
    for (int r = 0; r < 5; ++r) {
        std::size_t tk = 0;
        auto t0 = clk::now();
        for (const auto& p : pieces) tk += byte_pair_encode(p, vocab).size();
        best = std::min(best, std::chrono::duration<double>(clk::now() - t0).count());
        ntok = tk;
    }
    std::printf("cppbpe merge: %zu pieces -> %zu tokens in %.2f ms  (%.2f M pieces/s)\n",
                pieces.size(), ntok, best * 1e3,
                pieces.size() / best / 1e6);
    std::printf("wrote pieces to %s\n", out_path.c_str());
    return 0;
}
