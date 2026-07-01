#!/usr/bin/env python3
"""Oracle generator: encode a set of documents with tiktoken cl100k_base and dump
them as `data/oracle.tsv` (base64(utf8 text) <TAB> comma-separated ids).

Run from the project root with the venv python:
    .venv/bin/python scripts/dump_tiktoken.py
"""
import base64
import os
import sys

import tiktoken

EDGE_CASES = [
    "", " ", "  ", "   ", "\n", "\n\n", "\t", " \n ", "\r\n",
    "hello world",
    "Hello, World!",
    "don't can't won't I'll we've you're it's she'd they're",
    "'Does it work?' She asked.",          # the contraction 'D quirk
    "The year was 2024, and 1,234.56 dollars.",
    "1234567890",
    "100 200 300 1000 12345",
    "def foo(x): return x+1  # comment",
    "x = [1, 2, 3]; y = {'a': 1, 'b': 2}",
    "café naïve résumé Zürich",
    "héllo 🌍 world 🚀🚀 emoji 👍🏽",
    "你好世界，这是中文。",
    "こんにちは世界 カタカナ ひらがな 漢字",
    "한국어 텍스트입니다",
    "Здравствуй, мир! Γειά σου Κόσμε!",
    "mixed 中文 and English 123 text",
    "a   b\t\tc\n\n\nd",
    "   leading spaces",
    "trailing spaces   ",
    "MixedCaseCamelCase snake_case kebab-case",
    "https://example.com/path?q=1&x=2#frag",
    "e=mc^2 and the sum_{i=0}^n i = n(n+1)/2",
    "UPPERCASE lowercase MiXeD CaSe",
    "tabs\tand\nnewlines\r\nmixed",
]


def main() -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    docs = list(EDGE_CASES)

    corpus_path = os.path.join("data", "corpus.txt")
    if os.path.exists(corpus_path):
        with open(corpus_path, "r", encoding="utf-8") as f:
            text = f.read()
        docs.append(text)  # whole corpus as one document
        for para in text.split("\n\n"):
            if para.strip():
                docs.append(para)

    out_path = os.path.join("data", "oracle.tsv")
    with open(out_path, "w", encoding="ascii") as out:
        for d in docs:
            ids = enc.encode_ordinary(d)
            b = base64.b64encode(d.encode("utf-8")).decode("ascii")
            out.write(b + "\t" + ",".join(map(str, ids)) + "\n")

    print(f"wrote {len(docs)} docs to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
