#!/usr/bin/env bash
# Download the 185M chat model into models/ (never vendored in git) and check it.
#
#   scripts/fetch_model.sh
#   ./anni chat --model models/anni-185m-chat.bin
set -euo pipefail

cd "$(dirname "$0")/.."
NAME=anni-185m-chat.bin
URL="${MODEL_URL:-https://github.com/vincent-abel/ANNI/releases/download/v0.1/$NAME}"
SHA256=a2e646f9ae6f8cf22f2a1975a62a1e6ef1845bab5c8a9a33fe8ef63854ca14d0
OUT="models/$NAME"

command -v curl >/dev/null || { echo "fetch_model: curl is required" >&2; exit 1; }
check() { echo "$SHA256  $1" | sha256sum --check --status; }

if [ -s "$OUT" ] && check "$OUT"; then
	echo "fetch_model: $OUT is already here"
	exit 0
fi
mkdir -p models
echo "fetch_model: $URL (739 MB) -> $OUT"
curl -fL --retry 3 -C - -o "$OUT.part" "$URL"
if ! check "$OUT.part"; then
	echo "fetch_model: wrong checksum; delete $OUT.part and try again" >&2
	exit 1
fi
mv "$OUT.part" "$OUT"
echo "fetch_model: done. Now run: ./anni chat --model $OUT"
