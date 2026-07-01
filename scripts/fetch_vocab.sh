#!/usr/bin/env bash
# Download the cl100k_base vocab and verify its SHA-256 (hash from
# tiktoken's openai_public.py). Idempotent; safe to re-run.
set -euo pipefail

URL="https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
EXPECT="223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
OUT="data/cl100k_base.tiktoken"

mkdir -p data
if [ ! -f "$OUT" ]; then
  echo "downloading cl100k_base.tiktoken ..."
  curl -sSL -o "$OUT" "$URL"
fi

GOT="$(shasum -a 256 "$OUT" | cut -d' ' -f1)"
if [ "$GOT" != "$EXPECT" ]; then
  echo "ERROR: hash mismatch for $OUT" >&2
  echo "  expected $EXPECT" >&2
  echo "  got      $GOT" >&2
  exit 1
fi
echo "OK: $OUT ($(wc -c < "$OUT") bytes, sha256 verified)"
