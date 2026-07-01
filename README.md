# cppbpe — a fast cl100k_base BPE encoder with a regex-free pretokenizer

A C++20 byte-level BPE **encoder** that is **token-for-token identical to OpenAI
`tiktoken` (cl100k_base)** — the tokenizer used by GPT-3.5/4, and the same family
used by LLaMa-3 and Qwen-2.5 — with a **regex-free pretokenizer (Peek2)** that
replaces the cl100k splitting regex with a branch-decision table.

- **Correct:** 100% token-ID parity with `tiktoken` across English, code, math,
  CJK, emoji, and whitespace edge cases.
- **Validated pretokenizer:** Peek2 reproduces the PCRE2 regex *bug-for-bug*,
  confirmed by a differential fuzzer over 200,000 random strings (zero divergences).
- **Faster pretokenization:** Peek2 replaces NFA-style regex backtracking with an
  O(n) / O(1)-space table lookup, **SIMD-vectorized (ARM NEON)** — **~2.1–2.6× faster
  than JIT-compiled PCRE2**, and ~2× over its own scalar categorization.
- **Faster than tiktoken's Rust core:** end-to-end encode is **3–5× faster than
  OpenAI tiktoken's own Rust core** on the same vocab and corpora — and the advantage
  **holds at matched thread counts (1/2/4)** via a parallel `encode_batch` (see
  benchmarks + the honest caveats below).

> Scope: encode-only. The Peek2 algorithm is from *"Peek2: Regex-free Byte-level
> BPE Pretokenizer for LLM Inference on Edge Devices"* (arXiv 2601.05833); this
> repo is an independent C++ implementation + benchmarking, not the original work.

## How it works

```
text ──▶ pretokenizer ──▶ pieces ──▶ byte_pair_encode(piece) ──▶ token ids
         (Peek2 or PCRE2)            (per piece, vocab = merge priority)
```

The encode core follows `tiktoken`: the `bytes → rank` map *is* both the vocabulary
and the merge priority (there is no separate merges list). A pair merge looks up the
concatenated bytes of two adjacent parts; the lower rank merges first. Short pieces
(<100 bytes) use a linear min-rank scan; long pieces use a heap with lazy
invalidation. There is no separate cache — the vocabulary itself plus a whole-piece
fast path serve that role.

**Peek2** decides each segment's branch from the categories of the current and next
codepoint (a 7×7 lookup table), then a per-branch consumer reproduces that regex
alternative. This avoids the regex engine's branch-by-branch backtracking.

## Layout

```
src/        vocab, bpe (linear+heap), pretok_regex (PCRE2), categorize + pretok_peek2, encoder
examples/   cli.cpp -> the `cppbpe` command
tests/      unit_tests, exact_match (vs tiktoken), peek2_match (segments + fuzz)
bench/      probe, bench_batch (scaling), bench_qos, dump_pieces, tiktoken_baseline (Rust)
scripts/    fetch_vocab.sh, dump_tiktoken.py (oracle)
third_party/  vendored single-header libs (doctest, nanobench, unordered_dense)
```

## Build

```bash
# deps (macOS): cmake, pcre2, utf8proc
brew install cmake pcre2 utf8proc

scripts/fetch_vocab.sh            # downloads cl100k_base.tiktoken (sha256-verified)
cmake -S . -B build && cmake --build build -j
```

## Usage

```bash
./build/cppbpe "hello world"      # -> 15339 1917
echo "tokenize me" | ./build/cppbpe
```

As a library (link the `cppbpe_core` CMake target):

```cpp
#include "vocab.h"
#include "pretok_peek2.h"
#include "encoder.h"
using namespace cppbpe;

Vocab vocab = Vocab::load_tiktoken("data/cl100k_base.tiktoken");
Peek2Pretokenizer pretok;                 // or RegexPretokenizer (PCRE2)
Encoder enc(vocab, pretok);

std::vector<uint32_t> ids = enc.encode_ordinary("hello world");
auto batch = enc.encode_batch(docs, /*nthreads=*/8);   // parallel
```

## Test

```bash
# tests need the tiktoken oracle (Python) for the exact-match check:
python3 -m venv .venv && .venv/bin/pip install tiktoken
.venv/bin/python scripts/dump_tiktoken.py
cd build && ctest --output-on-failure
```

## Correctness

| Check | Result |
|---|---|
| Token-ID parity vs tiktoken cl100k_base (oracle docs) | 43/43 exact |
| Peek2 vs PCRE2 segmentation (oracle docs) | 43/43 exact |
| Peek2 vs PCRE2 end-to-end IDs | 43/43 exact |
| Peek2 vs PCRE2 differential fuzz | 200,000/200,000 exact |

## Benchmarks

Apple Silicon (macOS), Release `-O3`, PCRE2 JIT enabled, measured with
[nanobench](https://github.com/martinus/nanobench). Throughput in MB/s; Peek2
speedup is relative to the PCRE2 baseline within this same codebase.

All figures from one consistent session (same machine, same corpora, best-of-5
warm). **Ratios are the robust metric** — absolute MB/s vary with laptop thermal
state; measure the ratios yourself with the reproduce commands below.

**Pretokenization — Peek2 (SIMD) vs the in-repo PCRE2-JIT baseline:**

| corpus | PCRE2-JIT | Peek2 (NEON) | speedup |
|---|---:|---:|---:|
| English prose (2 MB) | 118 MB/s | 250 MB/s | **2.1×** |
| source code (0.5 MB) | 87 MB/s | 224 MB/s | **2.6×** |

Peek2's categorization is **SIMD-vectorized (ARM NEON, 16 bytes/step)**. A
same-session A/B (toggling `CPPBPE_NO_SIMD`) shows the NEON pre-pass is **~2× faster
than the equivalent scalar categorization**: English 250 vs 127 MB/s, code 230 vs
121 MB/s — while producing byte-identical segmentation (fuzz-verified).

**End-to-end encode (single-threaded, cl100k, same vocab + corpora):**

| corpus | tiktoken Rust core | cppbpe (PCRE2) | cppbpe (Peek2) | Peek2 vs tiktoken |
|---|---:|---:|---:|---:|
| English prose | 12.3 MB/s | 34.0 MB/s | 39.4 MB/s | **3.2×** |
| source code | 9.1 MB/s | 37.2 MB/s | 48.7 MB/s | **5.4×** |

All three implementations emit identical token IDs (English 451,780 tokens; code
131,751 tokens).

**Multi-threaded batch scaling** — the way throughput is actually maximized (batch
tokenization is embarrassingly parallel). cppbpe's `encode_batch` uses a thread pool
with dynamic load-balancing (atomic work index) + thread-local scratch; the tiktoken
baseline uses rayon. Documents = corpus chunked at ~4 KB boundaries. Aggregate MB/s
on an 8-core (4P+4E) Apple Silicon chip, English prose (2 MB, 477 docs):

| threads | tiktoken (rayon) | cppbpe Peek2 | cppbpe PCRE2 |
|---:|---:|---:|---:|
| 1 | 10.3 | 40.3 | 34.0 |
| 2 | 20.6 | 78.6 | 67.8 |
| 4 | 39.9 | 153.7 | 133.8 |

- **cppbpe is ~3.8–3.9× faster than tiktoken at 1/2/4 threads**, scaling ~linearly to
  4 threads (~3.9×). These counts are stable and reproducible.
- **8 threads is excluded — it's noise on this machine.** Saturating all 8 cores of a
  thermally-constrained laptop makes best-of-3 wall-clock swing ±2–4× run-to-run
  (e.g. PCRE2 8t measured anywhere from 61 to 217 MB/s), so no valid conclusion can be
  drawn there without a quiet/dedicated box or hardware counters. An earlier draft
  reported an "8-thread crossover" (PCRE2 overtaking Peek2) and theorized about it —
  controlled re-measurement showed that was a measurement artifact, not a real effect.
- **Controlled core-type check (QoS pinning, 4 threads each):** forcing workers onto
  P-cores (`USER_INITIATED`) vs E-cores (`BACKGROUND`) shows **Peek2 beats PCRE2 on
  both** — P: 157 vs 135 MB/s (1.17×), E: 124 vs 94 MB/s (1.32×). So the SIMD path is
  not disadvantaged on efficiency cores (it wins by more there), refuting the earlier
  E-core theory. See `bench/bench_qos.cpp`.

**Why cppbpe beats tiktoken here — the honest breakdown:**

- The win is **entirely pretokenization** — and, notably, *not* the merge core.
  Isolating the merge (identical pieces fed to both) shows **tiktoken's merge is
  ~1.4× faster than cppbpe's** (106 ms vs 148 ms for English). cppbpe wins anyway
  because tiktoken is pretokenization-bound: it uses a backtracking `fancy_regex`
  (no JIT) that OpenAI's own source calls the dominant cost, while Peek2/PCRE2-JIT
  pretokenize ~10× faster — more than enough to overcome the slower merge.
  Cross-checked: the official `pip install tiktoken` package measures 11.5 MB/s here,
  matching this Rust baseline (12.3), so the comparison is faithful.
- The advantage **holds under parallelism** (see the scaling table): cppbpe beats
  tiktoken's rayon-parallel Rust core at 1, 2, and 4 threads, so this is not a
  single-thread artifact.
- So the fair claim is: *cppbpe encodes 3–5× faster than tiktoken's Rust core at
  matched thread counts (1–4), primarily by replacing the backtracking pretokenizer
  regex.*

The Peek2-over-PCRE2 win itself comes from replacing regex backtracking and
per-codepoint Unicode lookups with a branch table + an inline ASCII fast path (no
UTF-8 decode for bytes < 0x80, the common case). End-to-end gains are smaller than
the pretok speedup because byte-pair merging dominates total encode time —
consistent with the paper's reported 2.48× (pretok) → 1.03–1.14× (end-to-end).

### Reproduce

```bash
cmake --build build --target bench_probe bench_batch
./build/bench_probe data/cl100k_base.tiktoken data/bench_en.txt data/bench_code.txt  # 1-thread
./build/bench_batch data/cl100k_base.tiktoken data/bench_en.txt                       # 1→8 threads

# tiktoken Rust-core baseline (needs Rust). The crate path-depends on tiktoken, so
# clone it there first (it is gitignored, not redistributed):
git clone --depth 1 https://github.com/openai/tiktoken bench/tiktoken_baseline/tiktoken
cd bench/tiktoken_baseline && cargo run --release -- \
  ../../data/cl100k_base.tiktoken ../../data/bench_en.txt ../../data/bench_code.txt

# merge-core isolation (feeds identical pieces to both byte_pair_encode functions):
./build/dump_pieces data/cl100k_base.tiktoken data/bench_en.txt /tmp/pieces.b64
cd bench/tiktoken_baseline && cargo run --release -- --merge \
  ../../data/cl100k_base.tiktoken /tmp/pieces.b64
```

> Methodology: Apple Silicon (8-core, 4P+4E), C++ `-O3` / Rust `--release` (LTO),
> best-of-N warm, identical vocab + corpora + document chunking. The PCRE2 baseline
> lives in the same codebase, so the Peek2/PCRE2 ratio isolates the pretokenization
> algorithm. Absolute MB/s vary with thermal state; ratios within a session are robust.

### Hardware counters

`perf` is unavailable on macOS; use **Instruments → CPU Counters** to capture branch
mispredictions / cache misses (the table-lookup design should show far fewer branch
mispredictions than regex backtracking).

## Prior art

- **Peek2** — *"Peek2: Regex-free Byte-level BPE Pretokenizer for LLM Inference on
  Edge Devices"* ([arXiv 2601.05833](https://arxiv.org/abs/2601.05833); reference impl
  [omegacoleman/tokenizers_peek2](https://github.com/omegacoleman/tokenizers_peek2)).
  This repo is an independent C++ implementation, not the authors' work.
- **tiktoken** — OpenAI's BPE tokenizer ([openai/tiktoken](https://github.com/openai/tiktoken)),
  source of the cl100k_base vocab, the split pattern, and the merge algorithm followed here.
- **HuggingFace tokenizers** ([huggingface/tokenizers](https://github.com/huggingface/tokenizers))
  and Karpathy's **minbpe** ([karpathy/minbpe](https://github.com/karpathy/minbpe)) —
  studied as references for the general BPE algorithm.

## Third-party

Vendored single-header libraries under `third_party/` are MIT-licensed and retain their
license headers: [doctest](https://github.com/doctest/doctest),
[nanobench](https://github.com/martinus/nanobench),
[unordered_dense](https://github.com/martinus/unordered_dense). Runtime deps
[PCRE2](https://github.com/PCRE2Project/pcre2) (BSD) and
[utf8proc](https://github.com/JuliaStrings/utf8proc) (MIT) are installed via Homebrew.

## Status

A personal project, provided **as-is** under the MIT License. It works and is tested,
but it isn't a maintained package — feel free to fork and use it. Scope is encode-only,
cl100k_base, and macOS/Apple-Silicon is the only environment it's been built and
benchmarked on (the core is portable C++20; the SIMD path has a scalar fallback).

## License

[MIT](LICENSE) © 2026 ddvj
