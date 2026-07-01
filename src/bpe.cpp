#include "bpe.h"

#include <cstddef>
#include <limits>
#include <queue>
#include <utility>

namespace cppbpe {

namespace {

inline Rank rank_of(const Vocab& v, std::string_view bytes) {
    auto it = v.encoder.find(bytes);
    return it == v.encoder.end() ? RANK_MAX : it->second;
}

constexpr std::size_t SZ_MAX = std::numeric_limits<std::size_t>::max();

} // namespace

namespace detail {

// Linear min-rank scan. Port of tiktoken's `_byte_pair_merge`: O(m*n), but n is
// small for pretokenized pieces so cache locality wins.
std::vector<Rank> bpe_linear(std::string_view piece, const Vocab& v) {
    // parts[i] = (byte start offset, rank of the pair starting at this part)
    std::vector<std::pair<std::size_t, Rank>> parts;
    parts.reserve(piece.size() + 1);

    std::pair<Rank, std::size_t> min_rank{RANK_MAX, SZ_MAX};
    for (std::size_t i = 0; i + 1 < piece.size(); ++i) {
        Rank r = rank_of(v, piece.substr(i, 2));
        if (r < min_rank.first) min_rank = {r, i};
        parts.push_back({i, r});
    }
    parts.push_back({piece.size() - 1, RANK_MAX});
    parts.push_back({piece.size(), RANK_MAX});

    // Rank of the pair starting at part i AFTER its successor is merged away.
    // The +3 mirrors tiktoken: evaluated before parts[i+1] is erased.
    auto get_rank = [&](std::size_t i) -> Rank {
        if (i + 3 < parts.size())
            return rank_of(v, piece.substr(parts[i].first, parts[i + 3].first - parts[i].first));
        return RANK_MAX;
    };

    while (min_rank.first != RANK_MAX) {
        std::size_t i = min_rank.second;
        if (i > 0) parts[i - 1].second = get_rank(i - 1);
        parts[i].second = get_rank(i);
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(i + 1));

        min_rank = {RANK_MAX, SZ_MAX};
        for (std::size_t j = 0; j + 1 < parts.size(); ++j)
            if (parts[j].second < min_rank.first) min_rank = {parts[j].second, j};
    }

    std::vector<Rank> out;
    out.reserve(parts.size());
    for (std::size_t w = 0; w + 1 < parts.size(); ++w)
        out.push_back(rank_of(v, piece.substr(parts[w].first, parts[w + 1].first - parts[w].first)));
    return out;
}

// Heap path. Port of tiktoken's `_byte_pair_merge_large`: O(m log n) with a
// doubly-linked `State` array and lazy invalidation of stale heap entries.
std::vector<Rank> bpe_heap(std::string_view piece, const Vocab& v) {
    struct State {
        std::size_t prev;
        std::size_t end;
        std::size_t next_end;
        Rank next_rank;
        Rank cur_rank;
    };
    struct Merge {
        std::size_t start;
        Rank rank;
    };
    struct MergeCmp {
        bool operator()(const Merge& a, const Merge& b) const {
            if (a.rank != b.rank) return a.rank > b.rank; // smaller rank = higher priority
            return a.start > b.start;                     // tie: smaller start first
        }
    };

    const std::size_t n = piece.size();
    std::vector<State> state;
    state.reserve(n);
    std::priority_queue<Merge, std::vector<Merge>, MergeCmp> heap;

    state.push_back({SZ_MAX, 1, 2, RANK_MAX, RANK_MAX});
    for (std::size_t i = 0; i + 1 < n; ++i) {
        Rank r = rank_of(v, piece.substr(i, 2));
        if (r != RANK_MAX) {
            heap.push({i, r});
            state[i].next_rank = r;
        }
        state.push_back({i, i + 2, i + 3, RANK_MAX, RANK_MAX});
    }

    auto potential_merge = [&](std::size_t start, std::size_t next_end_item) {
        state[start].next_end = next_end_item;
        state[start].next_rank = RANK_MAX; // always invalidate the old merge
        if (next_end_item <= n) {
            Rank r = rank_of(v, piece.substr(start, next_end_item - start));
            if (r != RANK_MAX) {
                heap.push({start, r});
                state[start].next_rank = r;
            }
        }
    };

    while (!heap.empty()) {
        Merge left = heap.top();
        heap.pop();
        if (left.rank == RANK_MAX) break;
        if (left.rank != state[left.start].next_rank) continue; // stale entry

        std::size_t left_start = left.start;
        std::size_t right_start = state[left_start].end;
        std::size_t right_end = state[left_start].next_end;
        std::size_t right_next_end = state[right_start].next_end;

        // Merge left and right into one token spanning [left_start, right_end).
        state[left_start].cur_rank = state[left_start].next_rank;
        state[left_start].end = right_end;
        potential_merge(left_start, right_next_end);
        if (right_end < state.size()) state[right_end].prev = left_start;
        if (left_start > 0) potential_merge(state[left_start].prev, right_end);
        state[right_start].next_rank = RANK_MAX; // invalidate merge at right_start
    }

    std::vector<Rank> out;
    std::size_t i = 0;
    while (i < state.size()) {
        if (state[i].cur_rank != RANK_MAX)
            out.push_back(state[i].cur_rank);
        else
            out.push_back(rank_of(v, piece.substr(i, state[i].end - i)));
        i = state[i].end;
    }
    return out;
}

} // namespace detail

std::vector<Rank> byte_pair_encode(std::string_view piece, const Vocab& v) {
    if (piece.empty()) return {};
    if (piece.size() == 1) return {rank_of(v, piece)};
    if (piece.size() < 100) return detail::bpe_linear(piece, v);
    return detail::bpe_heap(piece, v);
}

} // namespace cppbpe
