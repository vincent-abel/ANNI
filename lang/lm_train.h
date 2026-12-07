/*
**	Mini-batch corpus training for the LM
*/
#ifndef LM_TRAIN_H__
#define LM_TRAIN_H__

#include "dataset_stream.h"
#include "dataset_text.h"
#include "lm.h"
#include "lm_adam.h"
#include "train_progress.h"

/*
** Token-parallel packing: batch_size = B parallel sequences per packed
** forward/backward ((B*T) x D GEMMs); batch_size <= 0 (LM_BATCH_AUTO) picks B
** from free VRAM (lm_batch_auto, capped at LM_BATCH_AUTO_MAX). Windows per
** Adam step = B * grad_accum; grads are scaled by 1/windows.
*/
#define LM_BATCH_AUTO		0
#define LM_BATCH_AUTO_MAX	1024	/* R3: fill most of free VRAM on 16GB+ cards */
void	lm_train_set_grad_accum(int k);		/* default 1 */
void	lm_train_set_vram_frac(double f);	/* default 0.85 */
/* E2: warmup steps, then cosine|linear|none over decay_steps (0 = flat). */
void	lm_train_set_lr_schedule(int warmup_steps, int decay_steps,
		const char *kind);
/* Count the schedule's steps from Adam step `from` (continued training from a checkpoint). */
void	lm_train_set_lr_sched_from(int from);
/* Learning rate of Adam step `step` under the schedule above. */
double	lm_train_step_lr(double base_lr, int step);
/*
** R1B7 token budget and warmup-stable-decay. kind "wsd" in
** lm_train_set_lr_schedule selects it: the lr rises linearly over the warmup
** steps, stays at the base lr, then falls linearly to lr_min over the last
** decay_frac of the token budget. It is a function of the tokens done since
** the start of the run (epochs done x windows + window, x T), not of the
** step counter of this process, so a resume lands on the same lr. With a
** budget, lm_train_corpus* stop cleanly there with a checkpoint.
*/
void	lm_train_set_token_budget(long tokens);	/* 0 = none */
long	lm_train_token_budget(void);
/* 1 when the last corpus run ended on the token budget. */
int	lm_train_budget_reached(void);
void	lm_train_set_wsd(double decay_frac, double lr_min);	/* 0.15, 0 */
/* Tokens per Adam step (B x accum x T); the corpus loop sets it. */
void	lm_train_set_step_tokens(long tokens);
int	lm_train_sched_wsd(void);
/* WSD learning rate after `tokens` tokens of the run. */
double	lm_train_tokens_lr(double base_lr, long tokens);
void	lm_train_set_grad_clip(double max_norm);	/* 0 = off */
void	lm_train_set_weight_decay(double wd);		/* AdamW-style; 0 = off */
/* E9: if >0, derive grad_accum from B*T so each Adam ≈ this many tokens. */
void	lm_train_set_tokens_per_step(int n);
/* E15: stop after `patience` evals without val improvement (0 = off). */
void	lm_train_set_early_stop(int patience);
/* E16: abort if train/val NLL rises by more than delta vs best, or non-finite. */
void	lm_train_set_diverge_delta(double delta);
/*
** Corpus training only: save the checkpoint every `minutes` of wall time
** mid-epoch (0 = epoch ends only). The file stores the epoch and window
** reached; lm_train_set_resume_pos(step) makes the next run continue there.
*/
void	lm_train_set_ckpt_minutes(int minutes);
void	lm_train_set_resume_pos(int window_pos);
/*
** Held-out eval every TOKENS tokens (counted from the start of the run, so
** a resume keeps the schedule) on --eval-windows windows of the validation
** file, spread evenly over it: the log perplexity with its standard error.
** 0 keeps the probe at every 5% of the epoch.
*/
void	lm_train_set_eval_every_tokens(long tokens);
/*
** Every MINUTES of training, generate MAX_NEW tokens greedily after each
** prompt (PROMPTS separated by '|') and append one JSON line per prompt to
** PATH: {"time", "tokens", "prompt", "text"}. 0 minutes = off.
*/
void	lm_train_set_samples(double minutes, const char *prompts, int max_new,
		const char *path);
/* Bytes per token of those windows, for bits per byte in the eval line. */
void	lm_train_set_eval_bytes_per_token(double bytes);
/* Index of eval window I of K in a file of NW windows (all if K >= NW). */
int	lm_eval_window(int i, int k, int nw);
/* Seed for the per-epoch window shuffle (from --seed). */
void	lm_train_set_shuffle_seed(unsigned int seed);
/* Fill order[0..nw) with the window order of absolute epoch epoch_num. */
void	lm_train_epoch_order(int *order, int nw, int epoch_num);
/*
** WSD decay data: once the run is past the decay start of the token budget,
** each window is read from this dataset instead, in one fixed shuffled order
** (wrapping if it runs out). The window and token counts stay those of the
** main dataset, so saves, resume, evals and the budget are unchanged, and the
** decay window read follows from the position alone. NULL turns it off.
*/
void	lm_train_set_decay_data(const text_dataset *ds);
/* R9/S11: block activation checkpointing (recompute in bwd). */
void	lm_train_set_act_checkpoint(int on);
void	lm_train_set_act_checkpoint_blocks(int n);
/* E8: emit/pad short EOF windows and mask pad positions in CE (+ fused attn). */
void	lm_train_set_varlen(int on);
/* S4/R12: capture/replay packed fwd+bwd when shapes are steady (0 = off). */
void	lm_train_set_cuda_graphs(int on);
/* S5a/S5b: GPU_PREC_FP32 or GPU_PREC_BF16. */
void	lm_train_set_compute_prec(int prec);
void	lm_train_set_fp8(int on);
void	lm_train_set_fp8_dgrad(int on);
/* Training FLOPs per token (6*(block+head) + 6*L*T*D; ANN_TF_LEGACY=1 for old). */
double	lm_train_flops_per_token(int vocab, int swiglu, int window);
/* S7: Flash-style attn (no persistent B·H·T·T weights). */
void	lm_train_set_flash_attn(int on);
/* S13: optional CPU offload of Adam m/v between steps. */
void	lm_train_set_adam_offload(int on);

/*
** ckpt_path NULL = no mid-train saves. Otherwise overwrite that path after each
** epoch with epoch_base+1..epoch_base+epochs.
** eval_every: 0 = skip window NLL; 1 = every epoch; N = every N epochs.
** eval_windows: 0 = all windows; M>0 = first M windows only.
*/
double	lm_train_corpus(lm *model, text_dataset *ds, lm_adam *opt,
		int epochs, int batch_size, double lr, int debug,
		const char *ckpt_path, int epoch_base,
		int eval_every, int eval_windows);
/*
** Same as lm_train_corpus, but the per-epoch "window NLL" is measured on `val`
** (held-out) when it is non-NULL instead of on the training windows.
*/
double	lm_train_corpus_val(lm *model, text_dataset *ds, lm_adam *opt,
		int epochs, int batch_size, double lr, int debug,
		const char *ckpt_path, int epoch_base,
		int eval_every, int eval_windows, const text_dataset *val);
/*
** Streaming variant: windows come from `train` (rewound each epoch), so the
** corpus is never held in memory. `val` (may be NULL) is a non-shuffled stream
** used for the per-epoch held-out NLL on up to eval_windows windows (0 = all).
** Returns the NLL of the first window of the last epoch, or <0 on failure.
*/
double	lm_train_stream(lm *model, text_stream *train, lm_adam *opt,
		int epochs, int batch_size, double lr, int debug,
		const char *ckpt_path, int epoch_base,
		int eval_every, int eval_windows, text_stream *val);
/* Mean NLL over a stream (rewinds it first); max_windows<=0 means all. */
double	lm_nll_stream(const lm *model, text_stream *st, int max_windows);
/* Mean NLL over training windows; max_windows<=0 means all. */
double	lm_nll_windows(const lm *model, const text_dataset *ds,
		int max_windows);

/*
** R1B8 held-out eval (anni lm eval): the training probe on K windows spread
** over a file (lm_eval_window), mean NLL per token with its standard error,
** perplexity and bits per byte (bytes per token from decoding the same
** windows with the model's vocabulary).
*/
typedef struct	lm_eval_result {
	double	nll;
	double	se;
	double	ppl;
	double	bytes_per_token;	/* 0 = unknown */
	double	bpb;			/* -1 = unknown */
	int	windows;
	int	file_windows;
} lm_eval_result;

/* Bytes per token of eval windows 0..k-1 of ds (0 when unknown). */
double	lm_eval_bytes_per_token(const lm *model, const text_dataset *ds, int k);
int	lm_eval_dataset(const lm *model, const text_dataset *ds, int k,
		lm_eval_result *r);
/*
** Load model_path (weights or checkpoint), evaluate each data file (windows
** of `window` tokens, stride window), print one line per file and, when
** json_path is set, append one JSON line there. res (may be NULL) gets
** n_data results. Returns 0, or -1 when a file or the model failed.
*/
int	lm_eval_run(const char *model_path, const char *const *data,
		int n_data, int window, int k, const char *json_path,
		lm_eval_result *res);

/*
** R1B8 run manifest: CKPT.manifest.json next to the checkpoint, written at
** the start of lm train. Values set through the lm_train_set_* calls (clip,
** weight decay, schedule, budget, eval) come from those; the rest from here.
** On a resume the earlier entries of "starts" are kept and one is added.
*/
typedef struct	lm_run_manifest {
	int		argc;
	char		**argv;
	const char	*data;
	const char	*val_data;
	const char	*resume;	/* NULL = fresh run */
	int		prev_epoch;
	int		prev_step;
	int		adam_t;
	long		tokens_done;
	int		vocab_size;
	int		window;
	int		batch;		/* 0 = auto */
	int		epochs;
	int		seed;
	int		eval_windows;
	double		lr;
	double		beta1;
	double		beta2;
	double		eps;
	int		muon;
	int		bf16_master;
} lm_run_manifest;

int	lm_train_write_manifest(const char *ckpt_path, const lm_run_manifest *m);

/*
** lm bench step: one timed full train step on a fixed packed batch.
** ms covers pack_run (fwd, fused CE, bwd) + Adam, device-synced at both ends.
** Phase times are filled only under profile (else, and on graph replay, -1).
** ce is the microbatch mean CE when sampled, else -1.
*/
typedef struct	lm_step_time {
	double	ms;
	double	fwd_ms;
	double	loss_ms;
	double	bwd_ms;
	double	adam_ms;
	double	ce;
} lm_step_time;

/*
** Run warmup + steps packed train steps on ids[*B * T] (the same batch every
** step) through the production pack_run path. *B shrinks if the packed working
** set does not fit. Fills out[0..steps-1]; returns 0, or -1 on failure.
*/
int	lm_train_bench_packed(lm *model, lm_adam *opt, const int *ids, int *B,
		int T, double lr, int warmup, int steps, int profile,
		lm_step_time *out);

#endif
