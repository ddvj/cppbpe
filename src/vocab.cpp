#include "vocab.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "b64.h"

namespace cppbpe {

Vocab Vocab::load_tiktoken(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open vocab file: " + path);

    Vocab v;
    Rank max_rank = 0;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::size_t sp = line.find(' ');
        if (sp == std::string::npos)
            throw std::runtime_error("malformed vocab line: " + line);

        std::string token = b64_decode(std::string_view(line).substr(0, sp));
        Rank rank = static_cast<Rank>(std::stoul(line.substr(sp + 1)));
        max_rank = std::max(max_rank, rank);
        v.encoder.emplace(std::move(token), rank);
    }

    // cl100k ranks are dense 0..N-1, so a flat vector is the right decoder.
    v.decoder.assign(static_cast<std::size_t>(max_rank) + 1, std::string());
    for (const auto& [bytes, rank] : v.encoder) v.decoder[rank] = bytes;
    return v;
}

} // namespace cppbpe
