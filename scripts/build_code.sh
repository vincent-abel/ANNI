#!/usr/bin/env bash
# Train the 100k vocab on the whole 555M mix and encode everything with it.
#
#   scripts/build_code.sh                # after scripts/fetch_code.py
#   JOBS=4 SAMPLE_MB=1500 CODE_PCT=35 FR_PCT=15 VOCAB=100000 scripts/build_code.sh
#
# run1b rebuild, with VOCAB_EOS between documents (text from fetch_mix.py and
# fetch_code.py run with --data data/docs, then scripts/dedup_docs.py):
#   DATA=data/docs VOCAB_FILE=data/mix100k.vocab scripts/build_code.sh
#
# Output (gitignored):
#   data/mix100k.vocab               BPE trained on a web/code/French sample
#   data/mix100k_train_ids.bin       all train text, int32 LE; the trainer
#                                    shuffles windows, so the order is harmless
#   data/mix100k_val_ids.bin         held-out web + code + French
#   data/mix100k_val_web_ids.bin     held-out web only (per-source loss)
#   data/mix100k_val_code_ids.bin    held-out code only
#   data/mix100k_val_fr_ids.bin      held-out French only
#   data/chat100k_{train,val}_mids.bin   chat fine-tune set
#
# pretok_ids reads a whole file and counts ids in an int, so the text is
# encoded in pieces, JOBS at a time. Pieces end at a document separator
# (0x1E, see fetch_mix.py), or at a line end in older text without one.
# DATA is the text directory and holds the outputs; the chat set stays in data/.
set -euo pipefail

cd "$(dirname "$0")/.."
JOBS="${JOBS:-4}"
PIECE_MB="${PIECE_MB:-512}"
SAMPLE_MB="${SAMPLE_MB:-1500}"
CODE_PCT="${CODE_PCT:-35}"
FR_PCT="${FR_PCT:-15}"
VOCAB="${VOCAB:-100000}"
DATA="${DATA:-data}"
WORK="${WORK:-$DATA/code2_work}"
OUT="$DATA/mix100k"
VOCAB_FILE="${VOCAB_FILE:-$OUT.vocab}"
CFLAGS="-O2 -std=c99 -I. -Ilang -Inum -Icompat"
BPE_SRC="lang/bpe.c lang/vocab.c lang/tokenize.c"

for f in "$DATA/code2.txt" "$DATA/web2.txt" "$DATA/fr2.txt" "$DATA/fr2_val.txt" \
    "$DATA/mix_web.txt" "$DATA/mix_code.txt" "$DATA/mix_val_web.txt" "$DATA/mix_val_code.txt" \
    data/chat_train.txt data/chat_val.txt; do
	[ -s "$f" ] || { echo "build_code: missing $f" >&2; exit 1; }
done
for tool in bpe_train pretok_ids pretok_chat; do
	gcc $CFLAGS "scripts/$tool.c" $BPE_SRC -o "scripts/$tool" -lm
done

# sample_slices SRC MB: ten evenly spaced slices.
sample_slices() {
	local size step i
	size=$(stat -c %s "$1")
	step=$((size / 10))
	for i in $(seq 0 9); do
		dd if="$1" iflag=skip_bytes,count_bytes skip=$((i * step)) \
		    count=$(($2 * 1024 * 1024 / 10)) status=none
	done
}
if [ ! -s "$VOCAB_FILE" ]; then
	rm -rf "$WORK"
	mkdir -p "$WORK"
	code_mb=$((SAMPLE_MB * CODE_PCT / 100))
	fr_mb=$((SAMPLE_MB * FR_PCT / 100))
	{ sample_slices "$DATA/web2.txt" $((SAMPLE_MB - code_mb - fr_mb))
	  sample_slices "$DATA/code2.txt" "$code_mb"
	  sample_slices "$DATA/fr2.txt" "$fr_mb"; } > "$WORK/sample.txt"
	echo "build_code: training BPE vocab $VOCAB on $(du -h "$WORK/sample.txt" | cut -f1) sample"
	scripts/bpe_train "$WORK/sample.txt" "$VOCAB" "$VOCAB_FILE.part"
	mv "$VOCAB_FILE.part" "$VOCAB_FILE"
	rm -rf "$WORK"
fi

# encode SRC OUT
encode() {
	[ -s "$2" ] && return
	rm -rf "$WORK"
	mkdir -p "$WORK"
	# grep -c reads all of head's output: with pipefail, grep -q could
	# stop early and fail the pipeline on head's SIGPIPE.
	if head -c 1048576 "$1" | grep -c $'\x1e' >/dev/null; then
		split -t $'\x1e' -C "${PIECE_MB}M" -d -a 3 "$1" "$WORK/piece_"
	else
		split -C "${PIECE_MB}M" -d -a 3 "$1" "$WORK/piece_"
	fi
	ls "$WORK"/piece_* | xargs -P "$JOBS" -I{} sh -c \
	    'scripts/pretok_ids "$2" "$1" "$1.ids" >/dev/null && rm -f "$1"' _ {} "$VOCAB_FILE"
	cat "$WORK"/piece_*.ids > "$2.part"
	mv "$2.part" "$2"
	rm -rf "$WORK"
	echo "build_code: $2 $(( $(stat -c %s "$2") / 4 )) ids"
}
encode "$DATA/mix_val_web.txt" "${OUT}_val_web_ids.bin"
encode "$DATA/mix_val_code.txt" "${OUT}_val_code_ids.bin"
encode "$DATA/fr2_val.txt" "${OUT}_val_fr_ids.bin"
cat "${OUT}_val_web_ids.bin" "${OUT}_val_code_ids.bin" "${OUT}_val_fr_ids.bin" \
    > "${OUT}_val_ids.bin"
encode "$DATA/code2.txt" "$DATA/code2_ids.bin"
encode "$DATA/mix_code.txt" "$DATA/code1_ids.bin"
encode "$DATA/web2.txt" "$DATA/web2_ids.bin"
encode "$DATA/mix_web.txt" "$DATA/web1_ids.bin"
encode "$DATA/fr2.txt" "$DATA/fr2_ids.bin"
cat "$DATA/web1_ids.bin" "$DATA/web2_ids.bin" "$DATA/code1_ids.bin" "$DATA/code2_ids.bin" \
    "$DATA/fr2_ids.bin" \
    > "${OUT}_train_ids.bin.part"
mv "${OUT}_train_ids.bin.part" "${OUT}_train_ids.bin"
rm -f "$DATA/web1_ids.bin" "$DATA/web2_ids.bin" "$DATA/code1_ids.bin" "$DATA/code2_ids.bin" \
    "$DATA/fr2_ids.bin"
echo "build_code: ${OUT}_train_ids.bin $(( $(stat -c %s "${OUT}_train_ids.bin") / 4 )) ids"
[ -s data/chat100k_train_mids.bin ] \
    || scripts/pretok_chat "$VOCAB_FILE" data/chat_train.txt data/chat100k_train_mids.bin
[ -s data/chat100k_val_mids.bin ] \
    || scripts/pretok_chat "$VOCAB_FILE" data/chat_val.txt data/chat100k_val_mids.bin
