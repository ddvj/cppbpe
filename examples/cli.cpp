// Minimal CLI: encode text to cl100k_base token IDs with the Peek2 pretokenizer.
//
//   cppbpe "hello world"            -> 15339 1917
//   echo "hello world" | cppbpe
//   cppbpe --vocab path/to.tiktoken "text"
//
// Vocab defaults to $CPPBPE_VOCAB or data/cl100k_base.tiktoken.
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "encoder.h"
#include "pretok_peek2.h"
#include "vocab.h"

using namespace cppbpe;

int main(int argc, char** argv) {
    std::string vocab_path;
    if (const char* env = std::getenv("CPPBPE_VOCAB")) vocab_path = env;
    if (vocab_path.empty()) vocab_path = "data/cl100k_base.tiktoken";

    std::vector<std::string> words;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--vocab" && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (a == "-h" || a == "--help") {
            std::cerr << "usage: cppbpe [--vocab FILE] [TEXT]   (reads stdin if TEXT omitted)\n";
            return 0;
        } else {
            words.push_back(std::move(a));
        }
    }

    std::string text;
    if (!words.empty()) {
        for (std::size_t i = 0; i < words.size(); ++i) text += (i ? " " : "") + words[i];
    } else {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        text = ss.str();
    }

    Vocab vocab;
    try {
        vocab = Vocab::load_tiktoken(vocab_path);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what()
                  << "\n(run scripts/fetch_vocab.sh, or pass --vocab)\n";
        return 1;
    }

    Peek2Pretokenizer pretok;
    Encoder enc(vocab, pretok);
    std::vector<Rank> ids = enc.encode_ordinary(text);

    for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i ? " " : "") << ids[i];
    std::cout << "\n";
    std::cerr << ids.size() << " tokens\n";
    return 0;
}
