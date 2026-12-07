#!/usr/bin/env bash
# Encode the decay mix of scripts/fetch_decay.py with the run's 100k vocab.
#
#   DATA=data/docs VOCAB_FILE=data/mix100k.vocab scripts/build_decay.sh
#
# Output (gitignored), in DATA:
#   decay100k_train_ids.bin   web, code and French ids, int32 LE, documents
#                             ending in VOCAB_EOS; the trainer shuffles windows,
#                             so the order is harmless
#
# Same pieces as scripts/build_code.sh: the text is split at document
# separators and encoded JOBS pieces at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
PIECE_MB="${PIECE_MB:-512}"
DATA="${DATA:-data}"
VOCAB_FILE="${VOCAB_FILE:-$DATA/mix100k.vocab}"
WORK="${WORK:-$DATA/decay_work}"
OUT="$DATA/decay100k_train_ids.bin"
CFLAGS="-O2 -std=c99 -I. -Ilang -Inum -Icompat"
BPE_SRC="lang/bpe.c lang/vocab.c lang/tokenize.c"

for f in "$VOCAB_FILE" "$DATA/decay_web.txt" "$DATA/decay_code.txt" "$DATA/decay_fr.txt"; do
	[ -s "$f" ] || { echo "build_decay: missing $f" >&2; exit 1; }
done
gcc $CFLAGS scripts/pretok_ids.c $BPE_SRC -o scripts/pretok_ids -lm

# encode SRC OUT
encode() {
	rm -rf "$WORK"
	mkdir -p "$WORK"
	split -t $'\x1e' -C "${PIECE_MB}M" -d -a 3 "$1" "$WORK/piece_"
	ls "$WORK"/piece_* | xargs -P "$JOBS" -I{} sh -c \
	    'scripts/pretok_ids "$2" "$1" "$1.ids" >/dev/null && rm -f "$1"' _ {} "$VOCAB_FILE"
	cat "$WORK"/piece_*.ids > "$2"
	rm -rf "$WORK"
	echo "build_decay: $1 $(( $(stat -c %s "$2") / 4 )) ids"
}
rm -f "$OUT.part"
for src in web code fr; do
	encode "$DATA/decay_$src.txt" "$DATA/decay_$src.ids"
	cat "$DATA/decay_$src.ids" >> "$OUT.part"
	rm -f "$DATA/decay_$src.ids"
done
mv "$OUT.part" "$OUT"
echo "build_decay: $OUT $(( $(stat -c %s "$OUT") / 4 )) ids"
