#!/usr/bin/env bash
# 1B run (docs/run1b-plan.md): the run1b block recipe, Muon, BF16 masters, FP8,
# WSD over a token budget, held-out eval every 100M tokens.
#
#   scripts/run1b.sh --validate      # ~35 min run of a 160M model, same recipe (tmux run1b-val)
#   scripts/run1b.sh --check         # CHECK_SECONDS at the full shape, prints peak VRAM
#   scripts/run1b.sh                 # start (or reattach to) the full run (tmux run1b)
#   tmux attach -t run1b             # watch; Ctrl-b d to detach
#   scripts/dashboard.py --session run1b
#
# The shape and recipe are runtime flags, so the run uses ./anni as built
# from HEAD (make cuda). Pretraining resumes from $OUT when it exists. The
# script never stops other GPU jobs: free the card first.
#
# Data paths come from run1b.local.env (copy run1b.env and set DATA_DIR);
# TRAIN, VAL, VOCAB and DATA_DIR in the environment override it.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
if [ -f run1b.local.env ]; then
	CONF=run1b.local.env
else
	CONF=run1b.env
	echo "run1b: no run1b.local.env, using the example paths of run1b.env" >&2
fi
DATA_DIR_ENV=${DATA_DIR:-}
# shellcheck source=/dev/null
. "./$CONF"
DATA_DIR=${DATA_DIR_ENV:-$DATA_DIR}
ANNI=${ANNI:-./anni}
VOCAB=${VOCAB:-$DATA_DIR/mix100k.vocab}
TRAIN=${TRAIN:-$DATA_DIR/docs/mix100k_train_ids.bin}
VAL=${VAL:-$DATA_DIR/docs/mix100k_val_ids.bin}
# The high-quality mix the WSD decay reads (scripts/fetch_decay.py, then
# scripts/build_decay.sh); empty for none. It needs an ./anni with
# --decay-data: an older one ignores the option.
DECAY=${DECAY-$DATA_DIR/docs/decay100k_train_ids.bin}
WINDOW=${WINDOW:-1024}
# Batch 1 takes the single-sequence path, which runs attention on the host
# beyond T = 256: keep B >= 2 (131,072 tokens per step either way).
BATCH=${BATCH:-2}
ACCUM=${ACCUM:-64}
BUDGET=${BUDGET:-15600000000}
# Blocks whose activations are recomputed in the backward (30 = all). Keeping
# some (22 keeps 8, +1.6 GB) leaves too little VRAM to instantiate the CUDA
# graph on a 16 GB card, and the graph is worth far more.
CKPT_BLOCKS=${CKPT_BLOCKS:-30}
EXTRA=${EXTRA:-}
CHECK_SECONDS=${CHECK_SECONDS:-600}
# Greedy samples of the live model, on the dashboard (OUT.samples.jsonl).
SAMPLE_MINUTES=${SAMPLE_MINUTES:-5}
SHAPE="--d-model 1536 --heads 12 --d-ff 4096 --blocks 30"
SESSION=run1b
LOGS=logs/run1b
OUT=models/run1b.bin
WARMUP=1000
EVAL_EVERY=100000000

if [ "${1:-}" = "--validate" ] || [ "${RUN1B_VALIDATE:-}" = 1 ]; then
	export RUN1B_VALIDATE=1
	# 160M parameters (12 blocks of 6 heads of 128, SwiGLU 2048, 100k
	# table): about 73k tokens/s in FP8, so 150M tokens is about 35 min.
	# The same data as the full run unless VAL_TRAIN names another file.
	TRAIN=${VAL_TRAIN:-$TRAIN}
	DECAY=${VAL_DECAY:-}
	SHAPE="--d-model 768 --heads 6 --d-ff 2048 --blocks 12"
	BATCH=2
	ACCUM=16
	CKPT_BLOCKS=0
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
	# The 1B shape needs about 15 GB of the 16: only the desktop may stay.
	if [ "$vram" -ge "${GPU_FREE_MIB:-1536}" ]; then
		log "GPU holds ${vram} MiB; free it first (or set GPU_FREE_MIB)"
		exit 1
	fi
}

# train START OUT: the pretraining command.
train() {
	local decay=()
	if [ -n "$DECAY" ] && [ -s "$DECAY" ]; then
		decay=(--decay-data "$DECAY")
	fi
	ANN_GNORM_EVERY=50 "$ANNI" lm train $1 --out "$2" $SHAPE \
	    --arch modern --z-loss 1e-4 --muon --bf16-master \
	    --data "$TRAIN" --val-data "$VAL" "${decay[@]}" \
	    --tokenizer bpe --vocab "$VOCAB" --tied \
	    --window "$WINDOW" --stride "$WINDOW" --batch "$BATCH" \
	    --grad-accum "$ACCUM" \
	    --lr 3e-4 --lr-schedule wsd --lr-warmup "$WARMUP" \
	    --decay-frac 0.15 --token-budget "$BUDGET" \
	    --adam-beta2 0.95 --grad-clip 1.0 --weight-decay 0.1 \
	    --flash-attn --bf16 --fp8 --cuda-graphs \
	    --act-checkpoint-blocks "$CKPT_BLOCKS" --eval-windows 1024 \
	    --eval-every-tokens "$EVAL_EVERY" \
	    --sample-minutes "$SAMPLE_MINUTES" --sample-tokens 32 \
	    --sample-prompts "The capital of France is|Once upon a time|def fibonacci(n):|Il était une fois" \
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
	timeout "$CHECK_SECONDS" bash -c "$(declare -f train); $(declare -p ANNI SHAPE TRAIN VAL DECAY VOCAB WINDOW BATCH ACCUM CKPT_BLOCKS WARMUP BUDGET EVAL_EVERY EXTRA SAMPLE_MINUTES); \
	    train --force models/run1b-check.bin" > "$LOGS/check.log" 2>&1 || true
	kill "$smi"
	rm -f models/run1b-check.bin models/run1b-check.bin.manifest.json models/run1b-check.bin.samples.jsonl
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
	for v in RUN1B_VALIDATE ANNI DATA_DIR VOCAB TRAIN VAL DECAY VAL_TRAIN VAL_DECAY VAL_TOKENS \
	    WINDOW BATCH ACCUM CKPT_BLOCKS BUDGET EXTRA CHECK_SECONDS SAMPLE_MINUTES; do
		[ -n "${!v+x}" ] && pass+=" $v=$(printf %q "${!v}")"
	done
	tmux new-session -d -s "$SESSION" \
	    "env$pass $ROOT/scripts/run1b.sh --inside 2>&1 | tee -a $ROOT/$LOGS/driver.log"
	log "started tmux session $SESSION (tmux attach -t $SESSION)"
	exit 0
fi

log "pretrain -> $LOGS/pretrain.log"
if [ -n "$DECAY" ] && [ ! -s "$DECAY" ]; then
	log "no decay data at $DECAY: the decay reads the main mix"
elif [ -n "$DECAY" ]; then
	log "the decay reads $DECAY"
fi
set +e
pretrain >> "$LOGS/pretrain.log" 2>&1
rc=$?
set -e
case $rc in
0) log "pretraining done (token budget reached)"
   touch "$LOGS/.pretrained" ;;	# scripts/run1b_checks.py runs its last step
3) log "stopped on request; run again to resume" ;;
*) log "pretraining failed (exit $rc), see $LOGS/pretrain.log" ;;
esac
exit $rc
