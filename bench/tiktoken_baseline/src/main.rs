// Head-to-head baseline: OpenAI tiktoken's Rust core (pure Rust, no Python) on
// the same cl100k vocab and corpora as the C++ encoder. Reports best-of-N
// throughput (peak MB/s), matching bench/probe.cpp's methodology.
use std::fs;
use std::time::Instant;

use base64::{engine::general_purpose::STANDARD, Engine};
use rayon::prelude::*;
use tiktoken::CoreBPE;

// Split into documents: cut at the first '\n' at/after each `target`-byte boundary
// (identical rule to the C++ bench_batch).
fn chunk(text: &str, target: usize) -> Vec<&str> {
    let b = text.as_bytes();
    let n = b.len();
    let mut docs = Vec::new();
    let mut start = 0;
    while start < n {
        let mut end = (start + target).min(n);
        if end < n {
            while end < n && b[end] != b'\n' {
                end += 1;
            }
            if end < n {
                end += 1;
            }
        }
        docs.push(&text[start..end]);
        start = end;
    }
    docs
}

const CL100K: &str = r#"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"#;

fn load_vocab(path: &str) -> Vec<(Vec<u8>, u32)> {
    let text = fs::read_to_string(path).expect("read vocab");
    let mut v = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut it = line.split(' ');
        let tok = it.next().unwrap();
        let rank: u32 = it.next().unwrap().parse().unwrap();
        v.push((STANDARD.decode(tok).unwrap(), rank));
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    // Merge-isolation mode: --merge <vocab> <pieces.b64>
    // Times tiktoken's own byte_pair_encode over pieces produced by cppbpe, so both
    // sides run the merge core on identical inputs.
    if args.get(1).map(|s| s == "--merge").unwrap_or(false) {
        let ranks: rustc_hash::FxHashMap<Vec<u8>, u32> =
            load_vocab(&args[2]).into_iter().collect();
        let content = fs::read_to_string(&args[3]).expect("read pieces");
        let pieces: Vec<Vec<u8>> = content
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| STANDARD.decode(l).unwrap())
            .collect();
        let mut best = f64::MAX;
        let mut ntok = 0usize;
        for _ in 0..5 {
            let mut tk = 0usize;
            let t0 = Instant::now();
            for p in &pieces {
                tk += tiktoken::byte_pair_encode(p, &ranks).len();
            }
            best = best.min(t0.elapsed().as_secs_f64());
            ntok = tk;
        }
        println!(
            "tiktoken merge: {} pieces -> {} tokens in {:.2} ms  ({:.2} M pieces/s)",
            pieces.len(),
            ntok,
            best * 1e3,
            pieces.len() as f64 / best / 1e6
        );
        return;
    }

    let vocab_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "data/cl100k_base.tiktoken".to_string());
    let corpora: Vec<String> = if args.len() > 2 {
        args[2..].to_vec()
    } else {
        vec![
            "data/bench_en.txt".to_string(),
            "data/bench_code.txt".to_string(),
        ]
    };

    let encoder = load_vocab(&vocab_path);
    let specials: Vec<(String, u32)> = Vec::new();
    let bpe = CoreBPE::new::<_, _, Vec<(String, (u32, u32))>>(encoder, specials, CL100K)
        .expect("build CoreBPE");

    const REPS: usize = 5;
    for path in &corpora {
        let text = fs::read_to_string(path).expect("read corpus");
        let mb = text.len() as f64 / 1e6;
        let _ = bpe.encode_ordinary(&text); // warm
        let mut best = f64::MAX;
        let mut ntok = 0usize;
        for _ in 0..REPS {
            let t0 = Instant::now();
            let ids = bpe.encode_ordinary(&text);
            let s = t0.elapsed().as_secs_f64();
            ntok = ids.len();
            best = best.min(s);
        }
        println!(
            "tiktoken-rs encode   {:<22} {:8.2} ms   {:7.1} MB/s   ({} tokens)",
            path,
            best * 1e3,
            mb / best,
            ntok
        );
    }

    // Multi-threaded batch scaling (rayon), matching bench_batch's methodology.
    let hw = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let mut thread_counts = vec![1usize, 2, 4, 8];
    if hw > 8 {
        thread_counts.push(hw);
    }
    for path in &corpora {
        let text = fs::read_to_string(path).expect("read corpus");
        let docs = chunk(&text, 4096);
        let mb = text.len() as f64 / 1e6;
        println!(
            "\ntiktoken-rs batch  {}  ({:.2} MB, {} docs, hw={})",
            path,
            mb,
            docs.len(),
            hw
        );
        let mut base = 0.0;
        for &nt in &thread_counts {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .build()
                .unwrap();
            pool.install(|| {
                let _: Vec<_> = docs.par_iter().map(|d| bpe.encode_ordinary(d)).collect(); // warm
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let _: Vec<_> = docs.par_iter().map(|d| bpe.encode_ordinary(d)).collect();
                    best = best.min(t0.elapsed().as_secs_f64());
                }
                let mbps = mb / best;
                if nt == 1 {
                    base = mbps;
                }
                println!("    threads {:>2}  | {:6.1} MB/s | {:.2}x", nt, mbps, mbps / base);
            });
        }
    }
}
