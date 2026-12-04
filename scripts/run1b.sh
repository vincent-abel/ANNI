#!/usr/bin/env bash
# 1B run (docs/run1b-plan.md): the run1b block recipe, Muon, BF16 masters,
# WSD over a token budget, held-out eval every 100M tokens.
#
#   scripts/run1b.sh --validate      # ~1 h run of a 160M model, same recipe (tmux run1b-val)
#   scripts/run1b.sh --check         # CHECK_SECONDS at the full shape, prints peak VRAM
#   scripts/run1b.sh                 # start (or reattach to) the full run (tmux run1b)
#   tmux attach -t run1b             # watch; Ctrl-b d to detach
#   scripts/dashboard.py --session run1b
#
# The shape and recipe are runtime flags, so the run uses ./anni as built
# from HEAD (make cuda). Pretraining resumes from $OUT when it exists. The
# script never stops other GPU jobs: free the card first.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
ANNI=${ANNI:-./anni}
VOCAB=${VOCAB:-data/mix100k.vocab}
TRAIN=${TRAIN:-data/docs/mix100k_train_ids.bin}
VAL=${VAL:-data/mix100k_val_ids.bin}
WINDOW=${WINDOW:-1024}
# Batch 1 takes the single-sequence path, which runs attention on the host
# beyond T = 256: keep B >= 2 (131,072 tokens per step either way).
BATCH=${BATCH:-2}
ACCUM=${ACCUM:-64}
BUDGET=${BUDGET:-15600000000}
EXTRA=${EXTRA:-}
CHECK_SECONDS=${CHECK_SECONDS:-600}
SHAPE="--d-model 1536 --heads 12 --d-ff 4096 --blocks 30"
SESSION=run1b
LOGS=logs/run1b
OUT=models/run1b.bin
WARMUP=1000
EVAL_EVERY=100000000

if [ "${1:-}" = "--validate" ] || [ "${RUN1B_VALIDATE:-}" = 1 ]; then
	export RUN1B_VALIDATE=1
	# 160M parameters (12 blocks of 6 heads of 128, SwiGLU 2048, 100k
	# table): about 45k tokens/s, so 150M tokens is about an hour. The
	# R1B2 ids may not exist yet: the 555M run's data by default.
	TRAIN=${VAL_TRAIN:-data/mix100k_train_ids.bin}
	SHAPE="--d-model 768 --heads 6 --d-ff 2048 --blocks 12"
	BATCH=2
	ACCUM=16
	BUDGET=${VAL_TOKENS:-150000000}
	SESSION=run1b-val
	LOGS=logs/run1b-val
	OUT=models/run1b-val.bin
	WARMUP=300
	EVAL_EVERY=10000000
fi
mkdir -p "$LOGS" models

log() { echo "[$(date '+%F %T')] $SESSION: $*"; }

need_free_gpu() {
	local vram
	vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
	if [ "$vram" -ge "${GPU_FREE_MIB:-4096}" ]; then
		log "GPU holds ${vram} MiB; free it first (or set GPU_FREE_MIB)"
		exit 1
	fi
}

# train START OUT: the pretraining command.
train() {
	ANN_GNORM_EVERY=50 "$ANNI" lm train $1 --out "$2" $SHAPE \
	    --arch modern --z-loss 1e-4 --muon --bf16-master \
	    --data "$TRAIN" --val-data "$VAL" \
	    --tokenizer bpe --vocab "$VOCAB" --tied \
	    --window "$WINDOW" --stride "$WINDOW" --batch "$BATCH" \
	    --grad-accum "$ACCUM" \
	    --lr 3e-4 --lr-schedule wsd --lr-warmup "$WARMUP" \
	    --decay-frac 0.15 --token-budget "$BUDGET" \
	    --adam-beta2 0.95 --grad-clip 1.0 --weight-decay 0.1 \
	    --flash-attn --bf16 --cuda-graphs --eval-windows 1024 \
	    --eval-every-tokens "$EVAL_EVERY" \
	    --ckpt-minutes 30 --seed 1 $EXTRA -d
}

pretrain() {
	local start=--force
	[ -s "$OUT" ] && start="--resume $OUT"
	train "$start" "$OUT"
}

if [ "${1:-}" = "--check" ]; then
	need_free_gpu
	nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 \
	    > "$LOGS/check_vram.log" &
	smi=$!
	timeout "$CHECK_SECONDS" bash -c "$(declare -f train); $(declare -p ANNI SHAPE TRAIN VAL VOCAB WINDOW BATCH ACCUM WARMUP BUDGET EVAL_EVERY EXTRA); \
	    train --force models/run1b-check.bin" > "$LOGS/check.log" 2>&1 || true
	kill "$smi"
	rm -f models/run1b-check.bin models/run1b-check.bin.manifest.json
	log "peak VRAM $(sort -n "$LOGS/check_vram.log" | tail -1) MiB"
	tail -5 "$LOGS/check.log"
	exit 0
fi
if [ "${1:-}" != "--inside" ]; then
	if tmux has-session -t "=$SESSION" 2>/dev/null; then
		log "already running in tmux session $SESSION"
		exit 0
	fi
	need_free_gpu
	[ -s "$TRAIN" ] || { log "missing $TRAIN"; exit 1; }
	# A tmux server started earlier keeps its own environment: pass the
	# overrides on the command line, or the session falls back to defaults.
	pass=""
	for v in RUN1B_VALIDATE ANNI VOCAB TRAIN VAL VAL_TRAIN VAL_TOKENS \
	    WINDOW BATCH ACCUM BUDGET EXTRA; do
		[ -n "${!v+x}" ] && pass+=" $v=$(printf %q "${!v}")"
	done
	tmux new-session -d -s "$SESSION" \
	    "env$pass $ROOT/scripts/run1b.sh --inside 2>&1 | tee -a $ROOT/$LOGS/driver.log"
	log "started tmux session $SESSION (tmux attach -t $SESSION)"
	exit 0
fi

log "pretrain -> $LOGS/pretrain.log"
set +e
pretrain >> "$LOGS/pretrain.log" 2>&1
rc=$?
set -e
case $rc in
0) log "pretraining done (token budget reached)" ;;
3) log "stopped on request; run again to resume" ;;
*) log "pretraining failed (exit $rc), see $LOGS/pretrain.log" ;;
esac
exit $rc
