/*
**	Mini-batch corpus training for the LM
*/
/* popen for the git commit in the run manifest. */
#ifndef _WIN32
# define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include "ann_posix.h"
#define popen	_popen
#define pclose	_pclose
#else
#include <sys/time.h>
#endif
#include "attn.h"
#include "block.h"
#include "gpu.h"
#include "gradutil.h"
#include "lm_config.h"
#include "lm_serialize.h"
#include "lm_train.h"
#include "mat.h"

static int g_dbg_vocab;
static int g_dbg_swiglu;
static int g_dbg_window;

/*
** Train FLOPs per token: 6 per weight of the blocks (4 D^2 + (2 or 3) D FF)
** and head (D V), plus 6 L T D for causal attention. ANN_TF_LEGACY=1 returns
** the old 6 * L * (12 D^2 + 2 D FF) figure for legacy log parsers.
*/
double lm_train_flops_per_token(int vocab, int swiglu, int window)
{
	const char *leg = getenv("ANN_TF_LEGACY");
	double blk;
	double head;
	double attn;

	if (leg && leg[0] == '1')
		return 6.0 * (double)LM_N_BLOCKS
		    * (12.0 * (double)LM_D_MODEL * (double)LM_D_MODEL
		    + 2.0 * (double)LM_D_MODEL * (double)LM_D_FF);
	blk = 4.0 * (double)LM_D_MODEL * (double)LM_D_MODEL
	    + (swiglu ? 3.0 : 2.0) * (double)LM_D_MODEL * (double)LM_D_FF;
	head = vocab > 0 ? (double)LM_D_MODEL * (double)vocab : 0.0;
	attn = window > 0
	    ? 6.0 * (double)LM_N_BLOCKS * (double)window * (double)LM_D_MODEL
	    : 0.0;
	return 6.0 * ((double)LM_N_BLOCKS * blk + head) + attn;
}

/* E10: tokens/sec, rough TFLOP/s, VRAM used (MB). */
static void fill_throughput(train_progress *tp, long tokens_done, double elapsed)
{
	size_t fr;
	size_t tot;

	tp->tok_sec = -1.0;
	tp->tflops_est = -1.0;
	tp->vram_used_mb = -1.0;
	if (tokens_done > 0 && elapsed > 0.0) {
		tp->tok_sec = (double)tokens_done / elapsed;
		tp->tflops_est = lm_train_flops_per_token(g_dbg_vocab,
		    g_dbg_swiglu, g_dbg_window) * tp->tok_sec / 1e12;
	}
	fr = 0;
	tot = 0;
	/*
	** cudaMemGetInfo stalls the device. The meter calls this every step,
	** so reuse the last sample for a few steps.
	*/
	{
		static unsigned mem_tick;
		static size_t mem_fr;
		static size_t mem_tot;

		if ((++mem_tick & 7u) == 1u && gpu_available()
		    && gpu_mem_info(&mem_fr, &mem_tot) == 0) {
			/* kept */
		}
		fr = mem_fr;
		tot = mem_tot;
	}
	if (tot > 0)
		tp->vram_used_mb = (double)(tot - fr) / 1048576.0;
}

static train_progress_fn g_progress_fn;
static void *g_progress_ud;
static train_control *g_train_ctl;
static int g_train_stopped;	/* last run ended early on quit_save */
static long g_eval_every_tokens;	/* 0 = no token-based held-out eval */
/* Timed generation samples (lm_train_set_samples). */
static double g_sample_sec;
static char g_sample_prompts[1024];
static int g_sample_new = 48;
static char g_sample_path[1024];
static double g_eval_bytes_per_token;	/* of the eval windows; 0 = unknown */
static int g_warmup_steps;
static int g_decay_steps;
static int g_sched_from;
static char g_decay_kind[16] = "none";
/*
** WSD (--lr-schedule wsd): the lr is a function of the tokens done since the
** start of the run, so a resume lands on the same value whatever the step
** counter of this process. Warmup steps become tokens through the tokens per
** Adam step, which the corpus loop sets from B x accum x T.
*/
static long g_token_budget;	/* 0 = no budget */
static double g_decay_frac = 0.15;
static double g_lr_min;
static long g_step_tokens = 1;
static int g_budget_hit;	/* last run stopped on the token budget */
static double g_dbg_lr;		/* lr shown in the -d progress line; 0 = none */
static double g_grad_clip;
static double g_weight_decay;
static int g_tokens_per_step;
static int g_grad_accum = 1;
static double g_vram_frac = 0.85;
static int g_early_stop_patience;
static double g_diverge_delta;
/* Mid-epoch checkpoints: minutes between saves, window to resume at. */
static int g_ckpt_minutes;
static int g_resume_pos;
static unsigned int g_shuffle_seed = 1;
static const text_dataset *g_decay_ds;	/* WSD decay windows, or NULL */
static int g_act_checkpoint;
static int g_varlen;
static int g_cuda_graphs;
static int g_compute_prec;
static int g_bench_prof;		/* lm bench --profile */
static double g_phase_ms[3];	/* fwd, loss, bwd of the last body */

static void dbg_stamp(const char *msg);

void lm_train_set_progress(train_progress_fn fn, void *userdata)
{
	g_progress_fn = fn;
	g_progress_ud = userdata;
}

void lm_train_set_control(train_control *ctl)
{
	g_train_ctl = ctl;
}

int lm_train_stopped(void)
{
	return g_train_stopped;
}

void lm_train_set_eval_every_tokens(long tokens)
{
	g_eval_every_tokens = tokens > 0 ? tokens : 0;
}

void lm_train_set_samples(double minutes, const char *prompts, int max_new,
	const char *path)
{
	g_sample_sec = minutes > 0.0 && prompts && path ? minutes * 60.0 : 0.0;
	snprintf(g_sample_prompts, sizeof(g_sample_prompts), "%s",
	    prompts ? prompts : "");
	snprintf(g_sample_path, sizeof(g_sample_path), "%s", path ? path : "");
	g_sample_new = max_new > 0 ? max_new : 48;
}

void lm_train_set_eval_bytes_per_token(double bytes)
{
	g_eval_bytes_per_token = bytes > 0.0 ? bytes : 0.0;
}

int lm_eval_window(int i, int k, int nw)
{
	if (k <= 0 || k >= nw)
		return i;
	return (int)((long)i * (long)nw / (long)k);
}

/* Mean of N per-window NLLs and its standard error, from their sums. */
static double probe_stats(double sum, double sq, int n, double *se)
{
	double mean;
	double var;

	mean = sum / (double)n;
	if (se) {
		var = n > 1 ? (sq - (double)n * mean * mean) / (double)(n - 1)
		    : 0.0;
		*se = var > 0.0 ? sqrt(var / (double)n) : 0.0;
	}
	return mean;
}

double lm_train_step_lr(double base_lr, int step)
{
	double lr;
	double p;
	int t;

	if (g_train_ctl && g_train_ctl->lr > 0.0)
		return g_train_ctl->lr;
	lr = base_lr;
	step -= g_sched_from;
	if (step < 0)
		step = 0;
	if (g_warmup_steps > 0 && step < g_warmup_steps)
		return lr * ((double)step + 1.0) / (double)g_warmup_steps;
	if (g_decay_steps <= 0 || strcmp(g_decay_kind, "none") == 0)
		return lr;
	t = step - g_warmup_steps;
	if (t < 0)
		t = 0;
	if (t > g_decay_steps)
		t = g_decay_steps;
	p = (double)t / (double)g_decay_steps;
	if (strcmp(g_decay_kind, "linear") == 0)
		return lr * (1.0 - p);
	/* cosine */
	return lr * 0.5 * (1.0 + cos(3.14159265358979323846 * p));
}

void lm_train_set_token_budget(long tokens)
{
	g_token_budget = tokens > 0 ? tokens : 0;
}

long lm_train_token_budget(void)
{
	return g_token_budget;
}

int lm_train_budget_reached(void)
{
	return g_budget_hit;
}

void lm_train_set_wsd(double decay_frac, double lr_min)
{
	g_decay_frac = (decay_frac >= 0.0 && decay_frac <= 1.0) ? decay_frac
	    : 0.15;
	g_lr_min = lr_min > 0.0 ? lr_min : 0.0;
}

void lm_train_set_step_tokens(long tokens)
{
	g_step_tokens = tokens > 0 ? tokens : 1;
}

int lm_train_sched_wsd(void)
{
	return strcmp(g_decay_kind, "wsd") == 0;
}

double lm_train_tokens_lr(double base_lr, long tokens)
{
	double lr;
	double warm;
	double start;
	double p;
	double d;

	if (g_train_ctl && g_train_ctl->lr > 0.0)
		return g_train_ctl->lr;
	if (tokens < 0)
		tokens = 0;
	lr = base_lr;
	/* Warmup: the step-based (step + 1) / warmup with step = tokens / S. */
	warm = (double)g_warmup_steps * (double)g_step_tokens;
	if (warm > 0.0 && (double)tokens < warm)
		lr = base_lr * ((double)tokens + (double)g_step_tokens) / warm;
	/* A window count that is not a multiple of the step can overshoot. */
	if (lr > base_lr)
		lr = base_lr;
	if (g_token_budget <= 0 || g_decay_frac <= 0.0)
		return lr;
	start = (double)g_token_budget * (1.0 - g_decay_frac);
	if ((double)tokens < start)
		return lr;
	p = ((double)tokens - start) / ((double)g_token_budget - start);
	if (p > 1.0)
		p = 1.0;
	d = g_lr_min + (base_lr - g_lr_min) * (1.0 - p);
	/* A warmup that runs into the decay takes the lower of the two. */
	return d < lr ? d : lr;
}

/* The lr of the next Adam step: WSD from tokens, else the step schedule. */
static double train_sched_lr(double base_lr, int adam_t, long tokens)
{
	if (lm_train_sched_wsd())
		return lm_train_tokens_lr(base_lr, tokens);
	return lm_train_step_lr(base_lr, adam_t);
}

static void emit_progress(const train_progress *p)
{
	if (g_progress_fn)
		g_progress_fn(p, g_progress_ud);
}

static void train_sleep_ms(int ms)
{
	struct timespec ts;

	if (ms <= 0)
		return;
	ts.tv_sec = ms / 1000;
	ts.tv_nsec = (long)(ms % 1000) * 1000000L;
	nanosleep(&ts, NULL);
}

/*
** save_now: EPOCHS_DONE full epochs, then STEP windows of the next one, as the
** timed --ckpt-minutes save stores them, so a resume continues where the save
** was taken.
*/
static int train_maybe_save(lm *model, lm_adam *opt, const char *ckpt_path,
	int epochs_done, int step, train_progress *p)
{
	char msg[160];

	if (!g_train_ctl || !g_train_ctl->save_now || !ckpt_path || !model
	    || !opt)
		return 0;
	g_train_ctl->save_now = 0;
	if (lm_save_checkpoint(model, opt, epochs_done, step, ckpt_path) != 0)
		return -1;
	snprintf(msg, sizeof(msg), "saved checkpoint %s on request (epoch %d, "
	    "window %d)", ckpt_path, epochs_done + 1, step);
	if (!g_progress_fn)
		dbg_stamp(msg);
	if (p) {
		p->event = TRAIN_EV_SAVE;
		p->msg = msg;
		p->ckpt_path = ckpt_path;
		emit_progress(p);
		p->msg = NULL;
	}
	return 0;
}

/*
** Between steps: serve save_now, wait while paused (saving there too, and
** calling the progress callback so the TUI can drain keys). Returns 1 when a
** stop was requested, -1 when a save failed, else 0.
*/
static int train_control_point(lm *model, lm_adam *opt, const char *ckpt_path,
	int epochs_done, int step, train_progress *p)
{
	int paused;

	if (!g_train_ctl)
		return 0;
	paused = 0;
	for (;;) {
		if (train_maybe_save(model, opt, ckpt_path, epochs_done, step,
		    p) != 0)
			return -1;
		if (!g_train_ctl->pause || g_train_ctl->quit_save)
			break;
		if (!paused && !g_progress_fn)
			dbg_stamp("paused");
		paused = 1;
		while (g_train_ctl->pause && !g_train_ctl->quit_save
		    && !g_train_ctl->save_now) {
			if (p) {
				p->event = TRAIN_EV_STEP;
				/* WSD keeps the lr of the last step. */
				if (!lm_train_sched_wsd())
					p->lr = lm_train_step_lr(p->lr,
					    p->adam_t);
				emit_progress(p);
			}
			train_sleep_ms(50);
		}
	}
	if (paused && !g_progress_fn)
		dbg_stamp(g_train_ctl->quit_save ? "stop requested while paused"
		    : "resumed");
	return g_train_ctl->quit_save != 0;
}

/* Wall time — clock() freezes while waiting on CUDA. */
static double wall_sec(void)
{
	struct timeval tv;

	gettimeofday(&tv, NULL);
	return (double)tv.tv_sec + 1e-6 * (double)tv.tv_usec;
}

static int g_progress_open;

static void dbg_progress_close(void)
{
	if (!g_progress_open)
		return;
	fputc('\n', stderr);
	fflush(stderr);
	g_progress_open = 0;
}

static void dbg_stamp(const char *msg)
{
	time_t now;
	struct tm *tm;
	char buf[32];

	dbg_progress_close();
	now = time(NULL);
	tm = localtime(&now);
	if (tm)
		strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm);
	else
		snprintf(buf, sizeof(buf), "unknown-time");
	fprintf(stderr, "[%s] %s\n", buf, msg);
}

static void dbg_fmt_eta(char *out, size_t out_n, double sec)
{
	int h;
	int m;
	int s;

	if (!out || out_n == 0)
		return;
	if (sec < 0.0 || sec > 86400.0 * 7.0) {
		snprintf(out, out_n, "--:--");
		return;
	}
	s = (int)(sec + 0.5);
	h = s / 3600;
	s %= 3600;
	m = s / 60;
	s %= 60;
	if (h > 0)
		snprintf(out, out_n, "%dh%02dm", h, m);
	else
		snprintf(out, out_n, "%02d:%02d", m, s);
}

/* Single in-place progress line (\\r). Close it before any stamp/log line. */
static void dbg_progress(int ep, int epochs, int done, int total,
	int epoch_done, int nw, double nll, double win_nll, double t0,
	long tokens_done, int force)
{
	int width;
	int filled;
	int i;
	double ep_pct;
	double elapsed;
	double eta;
	double ms_tok;
	double now;
	char eta_buf[16];
	char bar[16];
	char line[160];
	int nline;
	double tok_sec;
	double tflops;
	size_t fr;
	size_t tot;
	static double last_print;
	static double last_tok_t;
	static long last_tok_n;
	double interval_ts;
	long dtok;
	double dt;

	now = wall_sec();
	/* 0.5s cadence: cudaMemGetInfo each frame can stall the GPU. */
	if (!force && last_print > 0.0 && (now - last_print) < 0.5)
		return;
	/* Interval tok/s between progress frames (gate uses this after warmup). */
	interval_ts = -1.0;
	if (last_tok_t > 0.0 && tokens_done > last_tok_n) {
		dtok = tokens_done - last_tok_n;
		dt = now - last_tok_t;
		if (dt > 0.0)
			interval_ts = (double)dtok / dt;
	}
	last_tok_t = now;
	last_tok_n = tokens_done;
	last_print = now;

	width = 12;
	if (total <= 0)
		total = 1;
	if (epoch_done < 0)
		epoch_done = 0;
	/* nw<=0 means unknown stream total — do not fake N/N at 100%. */
	if (nw > 0) {
		if (epoch_done > nw)
			epoch_done = nw;
		ep_pct = 100.0 * (double)epoch_done / (double)nw;
		filled = (int)((double)width * (double)epoch_done
		    / (double)nw + 0.5);
	} else {
		ep_pct = -1.0;
		filled = 0;
	}
	if (filled > width)
		filled = width;
	for (i = 0; i < width; i++)
		bar[i] = i < filled ? '#' : '-';
	bar[width] = '\0';
	elapsed = now - t0;
	eta = -1.0;
	ms_tok = -1.0;
	tok_sec = -1.0;
	tflops = -1.0;
	if (done > 0 && elapsed > 0.0) {
		if (nw > 0 && total >= done)
			eta = elapsed * (double)(total - done) / (double)done;
		if (tokens_done > 0) {
			ms_tok = 1000.0 * elapsed / (double)tokens_done;
			/* Prefer interval tok/s for the meter; fall back to cum. */
			tok_sec = interval_ts > 0.0
			    ? interval_ts
			    : (double)tokens_done / elapsed;
			tflops = lm_train_flops_per_token(g_dbg_vocab,
			    g_dbg_swiglu, g_dbg_window) * tok_sec / 1e12;
		}
	}
	dbg_fmt_eta(eta_buf, sizeof(eta_buf), eta);
	if (nw > 0)
		nline = snprintf(line, sizeof(line),
		    "ep %d/%d [%s] %4.0f%% %d/%d",
		    ep + 1, epochs, bar, ep_pct, epoch_done, nw);
	else
		nline = snprintf(line, sizeof(line),
		    "ep %d/%d [%s]    ?%% %d/?",
		    ep + 1, epochs, bar, epoch_done);
	if (nline < 0)
		nline = 0;
	if (nll > 0.0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " NLL %.3f", nll);
	if (win_nll > 0.0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " win %.3f", win_nll);
	if (ms_tok > 0.0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " %.2fms/t", ms_tok);
	if (tok_sec > 0.0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " %.0ft/s", tok_sec);
	if (tflops > 0.0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " ~%.2fTF", tflops);
	if (g_dbg_lr > 0.0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " lr %.3g", g_dbg_lr);
	fr = 0;
	tot = 0;
	{
		static double mem_t;
		static size_t mem_fr;
		static size_t mem_tot;

		if (gpu_available() && (mem_t <= 0.0 || (now - mem_t) > 2.0
		    || force)) {
			if (gpu_mem_info(&mem_fr, &mem_tot) == 0)
				mem_t = now;
		}
		fr = mem_fr;
		tot = mem_tot;
	}
	if (tot > 0 && (size_t)nline < sizeof(line))
		nline += snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " %.0fMB", (double)(tot - fr) / 1048576.0);
	if (eta >= 0.0 && (size_t)nline < sizeof(line))
		snprintf(line + nline, sizeof(line) - (size_t)nline,
		    " ETA %s", eta_buf);
	/* Pad/clear leftovers from a longer previous frame. */
	fprintf(stderr, "\r%-160s", line);
	fflush(stderr);
	g_progress_open = 1;
	if (force)
		dbg_progress_close();
}


/* ---- Token-parallel packing -------------------------------------------- */

void lm_train_set_grad_accum(int k)
{
	g_grad_accum = k < 1 ? 1 : k;
}

void lm_train_set_vram_frac(double f)
{
	g_vram_frac = (f > 0.0 && f <= 1.0) ? f : 0.85;
}

void lm_train_set_lr_schedule(int warmup_steps, int decay_steps, const char *kind)
{
	g_warmup_steps = warmup_steps < 0 ? 0 : warmup_steps;
	g_decay_steps = decay_steps < 0 ? 0 : decay_steps;
	if (!kind)
		kind = "none";
	strncpy(g_decay_kind, kind, sizeof(g_decay_kind) - 1);
	g_decay_kind[sizeof(g_decay_kind) - 1] = '\0';
}

void lm_train_set_lr_sched_from(int from)
{
	g_sched_from = from < 0 ? 0 : from;
}

void lm_train_set_grad_clip(double max_norm)
{
	g_grad_clip = max_norm > 0.0 ? max_norm : 0.0;
}

void lm_train_set_weight_decay(double wd)
{
	g_weight_decay = wd > 0.0 ? wd : 0.0;
}

void lm_train_set_tokens_per_step(int n)
{
	g_tokens_per_step = n < 0 ? 0 : n;
}

void lm_train_set_early_stop(int patience)
{
	g_early_stop_patience = patience < 0 ? 0 : patience;
}

void lm_train_set_diverge_delta(double delta)
{
	g_diverge_delta = delta > 0.0 ? delta : 0.0;
}

void lm_train_set_ckpt_minutes(int minutes)
{
	g_ckpt_minutes = minutes > 0 ? minutes : 0;
}

void lm_train_set_resume_pos(int window_pos)
{
	g_resume_pos = window_pos > 0 ? window_pos : 0;
}

void lm_train_set_decay_data(const text_dataset *ds)
{
	g_decay_ds = ds;
}

void lm_train_set_shuffle_seed(unsigned int seed)
{
	g_shuffle_seed = seed ? seed : 1;
}

/*
** Epoch shuffle from its own xorshift32 stream, seeded by --seed and the
** absolute epoch number, so a mid-epoch resume rebuilds the same order.
*/
void lm_train_epoch_order(int *order, int nw, int epoch_num)
{
	unsigned int s;
	int j;
	int r;
	int tmp;

	for (j = 0; j < nw; j++)
		order[j] = j;
	s = g_shuffle_seed * 2654435761u ^ (unsigned int)(epoch_num + 1)
	    * 40503u;
	if (!s)
		s = 1;
	for (j = nw - 1; j > 0; j--) {
		s ^= s << 13;
		s ^= s >> 17;
		s ^= s << 5;
		r = (int)(s % (unsigned int)(j + 1));
		tmp = order[j];
		order[j] = order[r];
		order[r] = tmp;
	}
}

void lm_train_set_act_checkpoint(int on)
{
	g_act_checkpoint = on ? 1 : 0;
	block_set_act_checkpoint(g_act_checkpoint);
}

void lm_train_set_act_checkpoint_blocks(int n)
{
	g_act_checkpoint = n != 0 ? 1 : 0;
	block_set_act_checkpoint_blocks(n);
}

void lm_train_set_flash_attn(int on)
{
	attn_set_flash(on);
	/* New attn launch set invalidates captured graphs. */
	if (g_cuda_graphs)
		lm_train_set_cuda_graphs(1);
}

void lm_train_set_adam_offload(int on)
{
	lm_adam_set_offload(on);
}

void lm_train_set_varlen(int on)
{
	g_varlen = on ? 1 : 0;
}

void lm_train_set_cuda_graphs(int on)
{
	g_cuda_graphs = on ? 1 : 0;
	lm_graph_enable(g_cuda_graphs);
}

void lm_train_set_compute_prec(int prec)
{
	if (prec != GPU_PREC_BF16)
		prec = GPU_PREC_FP32;
	g_compute_prec = prec;
	gpu_set_compute_prec(prec);
	/* Dtype change invalidates captured graphs. */
	if (g_cuda_graphs)
		lm_train_set_cuda_graphs(1);
}

void lm_train_set_fp8(int on)
{
	/* Enables fwd E4M3 + dgrad E5M2 inside gpu_set_fp8. */
	gpu_set_fp8(on);
	if (g_cuda_graphs)
		lm_train_set_cuda_graphs(1);
}

void lm_train_set_fp8_dgrad(int on)
{
	gpu_set_fp8_dgrad(on);
	if (g_cuda_graphs)
		lm_train_set_cuda_graphs(1);
}

static void apply_tokens_per_step(int B, int T)
{
	int tok;

	if (g_tokens_per_step <= 0 || B <= 0 || T <= 0)
		return;
	tok = B * T;
	g_grad_accum = (g_tokens_per_step + tok - 1) / tok;
	if (g_grad_accum < 1)
		g_grad_accum = 1;
}

/*
** One packed microbatch shape: a cache for exactly B sequences plus its
** (B*T) x D dhidden. The last, shorter microbatch of an epoch uses a second
** "tail" slot, so no shape is ever re-allocated inside the step loop.
*/
typedef struct	pack_slot {
	int		B;
	lm_cache	*c;
	mat		*dh;
} pack_slot;

typedef struct	pack_ctx {
	int		Bmax;
	int		T;
	int		*ids;		/* Bmax * T (E4 steady arena) */
	int		*ids_next;	/* E3: prefetch buffer */
	int		*lens;		/* E8: real length per sequence */
	int		*lens_next;
	int		ids_pinned;	/* E5: cudaHostAlloc */
	int		next_bb;	/* E3: windows waiting in ids_next */
	int		next_done;	/* E3: stream exhausted while prefetching */
	unsigned char	*mask;		/* Bmax * T loss mask (masked data only) */
	pack_slot	slot[2];	/* [0] = Bmax, [1] = tail */
} pack_ctx;

static void pack_slot_free(pack_slot *s)
{
	lm_cache_free(&s->c);
	mat_free(&s->dh);
	s->B = 0;
}

static void pack_ctx_free(pack_ctx *p)
{
	if (!p)
		return;
	if (p->ids) {
		if (p->ids_pinned)
			gpu_host_free(p->ids);
		else
			free(p->ids);
	}
	if (p->ids_next) {
		if (p->ids_pinned)
			gpu_host_free(p->ids_next);
		else
			free(p->ids_next);
	}
	free(p->lens);
	free(p->lens_next);
	free(p->mask);
	p->mask = NULL;
	p->ids = NULL;
	p->ids_next = NULL;
	p->lens = NULL;
	p->lens_next = NULL;
	p->ids_pinned = 0;
	p->next_bb = 0;
	p->next_done = 0;
	pack_slot_free(&p->slot[0]);
	pack_slot_free(&p->slot[1]);
}

static int pack_slot_get(pack_slot *s, int B, int T)
{
	if (s->B == B && s->c && s->dh)
		return 0;
	pack_slot_free(s);
	s->c = lm_cache_create_packed(B, T);
	s->dh = mat_create_dev(B * T, LM_D_MODEL);
	if (!s->c || !s->dh) {
		pack_slot_free(s);
		return -1;
	}
	mat_try_pin(s->dh);
	s->B = B;
	return 0;
}

static int pack_ctx_init_once(pack_ctx *p, int Bmax, int T)
{
	size_t nbytes;

	memset(p, 0, sizeof(*p));
	p->Bmax = Bmax;
	p->T = T;
	/* S9: ensure non-blocking copy stream exists for async H2D overlap. */
	(void)gpu_copy_stream();
	nbytes = (size_t)Bmax * (size_t)T * sizeof(int);
	p->ids = (int *)gpu_host_alloc(nbytes);
	if (p->ids)
		p->ids_pinned = 1;
	else
		p->ids = malloc(nbytes);
	if (p->ids_pinned)
		p->ids_next = (int *)gpu_host_alloc(nbytes);
	else
		p->ids_next = malloc(nbytes);
	p->lens = malloc((size_t)Bmax * sizeof(int));
	p->lens_next = malloc((size_t)Bmax * sizeof(int));
	if (!p->ids || !p->ids_next || !p->lens || !p->lens_next
	    || pack_slot_get(&p->slot[0], Bmax, T) != 0) {
		pack_ctx_free(p);
		return -1;
	}
	return 0;
}

/* Halve B until the packed working set can be allocated (host/device OOM). */
static int pack_ctx_init(pack_ctx *p, int *Bmax, int T, int debug)
{
	char msg[96];

	while (pack_ctx_init_once(p, *Bmax, T) != 0) {
		if (*Bmax <= 1)
			return -1;
		*Bmax /= 2;
		if (debug) {
			snprintf(msg, sizeof(msg),
			    "packed alloc failed; falling back to B=%d", *Bmax);
			dbg_stamp(msg);
		}
	}
	return 0;
}

/* Blend microbatch mean CE into a live train-NLL EMA (ema < 0 = unset). */
static void train_ema_ce(double *ema, double ce, int weight)
{
	const double alpha = 0.05;

	if (!ema || weight <= 0 || ce < 0.0 || !isfinite(ce))
		return;
	if (*ema < 0.0)
		*ema = ce;
	else
		*ema = (1.0 - alpha) * (*ema) + alpha * ce;
}

/*
** Default mid-epoch val subsample when --eval-windows is unset (0 = all would
** be too expensive to run 20× per epoch).
*/
#define TRAIN_MID_VAL_DEFAULT_WINS	32

/* Advance *next_pct (5,10,...,95) after a probe; return 1 if due now. */
/*
** Length of the one-sequence NLL probes (start NLL, epoch ctx NLL): the
** training window. That forward keeps T x T attention rows per head and per
** block, about 6 GB at LM_MAX_CTX on the 555M sizes: with less than ~10.4 GB
** of VRAM free at launch it failed and the run went on 12 times slower.
*/
static int ctx_probe_len(const text_dataset *ds)
{
	if (ds->window > 0 && ds->window < LM_MAX_CTX)
		return ds->window;
	return LM_MAX_CTX;
}

static int train_mid_val_due(int done, int total, int *next_pct)
{
	int pct;

	if (!next_pct || total <= 0 || *next_pct <= 0 || *next_pct >= 100)
		return 0;
	pct = (int)(100.0 * (double)done / (double)total);
	if (pct < *next_pct)
		return 0;
	while (*next_pct <= pct && *next_pct < 100)
		*next_pct += 5;
	return 1;
}

/* Forward + loss + backward for the first b sequences already in p->ids.
** mean_ce may be NULL; otherwise receives mean CE over predicting rows.
** --cuda-graphs batches go through lm_graph_step instead (pack_run). */
static int pack_run_body(lm *model, pack_ctx *p, int b, double *mean_ce,
	pack_slot *s, const int *lens)
{
	static int s_prof_left;
	static int s_prof_init;
	struct timeval tv0;
	struct timeval tv1;
	struct timeval tv2;
	struct timeval tv3;
	int rc;
	int prof;

	if (!s_prof_init) {
		const char *e = getenv("ANN_STEP_PROF");

		s_prof_left = (e && e[0] == '1') ? 8 : 0;
		s_prof_init = 1;
	}
	/* lm bench --profile: time every phase into g_phase_ms, no print. */
	prof = s_prof_left > 0 || g_bench_prof;
	/* Keep seqlens through transformer bwd (TC/FA masks). */
	gpu_attn_set_seqlens(lens);
	lm_loss_set_mask(p->mask);
	if (prof)
		gettimeofday(&tv0, NULL);
	if (lm_forward_cache_packed(model, p->ids, b, p->T, s->c) != 0) {
		gpu_attn_set_seqlens(NULL);
		return -1;
	}
	if (prof) {
		gpu_device_sync();
		gettimeofday(&tv1, NULL);
	}
	rc = lm_loss_backward_packed_lens(model, s->c, p->ids, b, p->T, lens,
	    s->dh, mean_ce);
	lm_loss_set_mask(NULL);
	if (rc != 0) {
		gpu_attn_set_seqlens(NULL);
		return -1;
	}
	if (prof) {
		gpu_device_sync();
		gettimeofday(&tv2, NULL);
	}
	rc = lm_backward_packed(model, s->dh, s->c);
	gpu_attn_set_seqlens(NULL);
	if (prof) {
		double ms0;
		double ms1;
		double ms2;

		gpu_device_sync();
		gettimeofday(&tv3, NULL);
		ms0 = (tv1.tv_sec - tv0.tv_sec) * 1e3
		    + (tv1.tv_usec - tv0.tv_usec) / 1e3;
		ms1 = (tv2.tv_sec - tv1.tv_sec) * 1e3
		    + (tv2.tv_usec - tv1.tv_usec) / 1e3;
		ms2 = (tv3.tv_sec - tv2.tv_sec) * 1e3
		    + (tv3.tv_usec - tv2.tv_usec) / 1e3;
		g_phase_ms[0] = ms0;
		g_phase_ms[1] = ms1;
		g_phase_ms[2] = ms2;
		if (s_prof_left > 0) {
			fprintf(stderr,
			    "[stepprof] fwd=%.1fms loss=%.1fms bwd=%.1fms total=%.1fms\n",
			    ms0, ms1, ms2, ms0 + ms1 + ms2);
			s_prof_left--;
		}
	}
	return rc;
}

static int pack_run(lm *model, pack_ctx *p, int b, double *mean_ce)
{
	pack_slot *s;
	const int *lens;
	int i;
	int need_lens;

	/*
	** One live packed slot only. Keeping Bmax + tail slots doubled peak
	** VRAM and OOM'd the last partial batch at B≈120 on 16GB cards.
	*/
	if (b != p->Bmax && p->slot[0].B)
		pack_slot_free(&p->slot[0]);
	if (b == p->Bmax && p->slot[1].B)
		pack_slot_free(&p->slot[1]);
	s = (b == p->Bmax) ? &p->slot[0] : &p->slot[1];
	if (pack_slot_get(s, b, p->T) != 0)
		return -1;
	need_lens = 0;
	lens = NULL;
	if (g_varlen && p->lens) {
		for (i = 0; i < b; i++) {
			if (p->lens[i] < p->T) {
				need_lens = 1;
				break;
			}
		}
		if (need_lens)
			lens = p->lens;
	}
	/*
	** Graphs (lm_graph_step): the loss mask and varlen seqlens are host
	** data read while building targets / masks, so those batches never
	** take the graph path.
	*/
	if (g_cuda_graphs && !lens && !p->mask) {
		gpu_attn_set_seqlens(NULL);
		lm_loss_set_mask(NULL);
		return lm_graph_step(model, s->c, s->dh, p->ids, b, p->T,
		    mean_ce);
	}
	return pack_run_body(model, p, b, mean_ce, s, lens);
}

/*
** Resolve --batch: batch_size > 0 is taken as is; <= 0 means auto (VRAM
** heuristic on CUDA, small fixed fallback on CPU). max_b caps it (windows/epoch).
*/
static int resolve_batch(int batch_size, int T, int vocab, int max_b,
	int debug)
{
	size_t fr;
	size_t tot;
	int have;
	int B;
	char msg[192];

	fr = 0;
	tot = 0;
	have = gpu_available() && gpu_mem_info(&fr, &tot) == 0;
	/* max_b<=0 (stream path) means no window cap — use LM_BATCH_AUTO_MAX. */
	if (max_b <= 0)
		max_b = LM_BATCH_AUTO_MAX;
	if (batch_size > 0)
		B = batch_size;
	else
		B = lm_batch_auto(T, vocab, have ? fr : 0, g_vram_frac,
		    max_b < LM_BATCH_AUTO_MAX ? max_b : LM_BATCH_AUTO_MAX,
		    8);
	if (B > max_b)
		B = max_b;
	if (B < 1)
		B = 1;
	if (debug) {
		if (have)
			snprintf(msg, sizeof(msg),
			    "VRAM free %.0f MB / total %.0f MB (frac %.2f); "
			    "auto cap B<=%d (R3); large fixed --batch halves on OOM (R4)",
			    (double)fr / 1048576.0, (double)tot / 1048576.0,
			    g_vram_frac, LM_BATCH_AUTO_MAX);
		else
			snprintf(msg, sizeof(msg), "VRAM n/a (cpu backend)");
		dbg_stamp(msg);
		if (have && tot >= (size_t)14 * 1024 * 1024 * 1024)
			dbg_stamp("16GB-class card: try --batch auto or --batch 256..1024");
		snprintf(msg, sizeof(msg),
		    "batch %s: B=%d T=%d tokens/step=%d grad_accum=%d "
		    "est activations %.1f MB",
		    batch_size > 0 ? "fixed" : "auto", B, T, B * T,
		    g_grad_accum,
		    (double)lm_packed_bytes(B, T, vocab) / 1048576.0);
		dbg_stamp(msg);
	}
	return B;
}

static double nll_windows_seq(const lm *model, const text_dataset *ds,
	int max_windows, double *se)
{
	int ids[LM_MAX_CTX];
	int n;
	int i;
	int nw;
	int lim;
	double sum;
	double sq;
	double v;

	if (!model || !ds)
		return -1.0;
	nw = text_dataset_n_windows(ds);
	if (nw <= 0)
		return -1.0;
	lim = nw;
	if (max_windows > 0 && max_windows < lim)
		lim = max_windows;
	sum = 0.0;
	sq = 0.0;
	for (i = 0; i < lim; i++) {
		if (text_dataset_window(ds, lm_eval_window(i, lim, nw), ids,
		    &n) != 0)
			return -1.0;
		v = lm_nll(model, ids, n);
		if (v < 0.0 || !isfinite(v))
			return -1.0;
		sum += v;
		sq += v * v;
	}
	return probe_stats(sum, sq, lim, se);
}

static int probe_batch_on(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ANN_PROBE_BATCH");

		on = (e && e[0] == '0') ? 0 : 1;
	}
	return on;
}

/*
** Validation probe on the training's packed cache: Bmax windows per forward
** and one head GEMM, per-row CE on the device in FP32 (lm_nll_packed). The
** value differs from the per-window FP64 path by ~1e-5 (FP32 log-sum-exp,
** head GEMM in the training precision). ANN_PROBE_BATCH=0 restores the
** per-window path; a short tail and any unsupported case use lm_nll.
*/
static double probe_windows_packed(lm *model, const text_dataset *ds,
	int max_windows, pack_ctx *pk, double *se)
{
	int ids[LM_MAX_CTX];
	int *buf;
	double wn[256];
	double sum;
	double sq;
	double v;
	int nw;
	int lim;
	int i;
	int j;
	int n;
	int B;
	int done;

	nw = text_dataset_n_windows(ds);
	if (!probe_batch_on() || !pk || !model || nw <= 0 || ds->window != pk->T
	    || pk->Bmax < 2 || pk->Bmax > 256)
		return -1.0;
	lim = nw;
	if (max_windows > 0 && max_windows < lim)
		lim = max_windows;
	B = pk->Bmax;
	if (lim < B)
		return -1.0;
	/* One live packed slot only (see pack_run). */
	if (pk->slot[1].B)
		pack_slot_free(&pk->slot[1]);
	if (pack_slot_get(&pk->slot[0], B, pk->T) != 0)
		return -1.0;
	buf = pk->ids_next;	/* pinned (B*T) staging; the prefetch is idle here */
	if (pk->next_bb > 0) {
		/* A prefetched batch is waiting in ids_next: do not clobber. */
		buf = malloc((size_t)B * (size_t)pk->T * sizeof(int));
		if (!buf)
			return -1.0;
	}
	sum = 0.0;
	sq = 0.0;
	done = 0;
	while (done + B <= lim) {
		for (j = 0; j < B; j++) {
			if (text_dataset_window(ds,
			    lm_eval_window(done + j, lim, nw),
			    &buf[(size_t)j * pk->T], &n) != 0 || n != pk->T)
				goto bail;
		}
		if (lm_nll_packed(model, pk->slot[0].c, buf, B, pk->T, wn) != 0)
			goto bail;
		for (j = 0; j < B; j++) {
			if (wn[j] < 0.0 || !isfinite(wn[j]))
				goto bail;
			sum += wn[j];
			sq += wn[j] * wn[j];
		}
		done += B;
	}
	for (i = done; i < lim; i++) {
		if (text_dataset_window(ds, lm_eval_window(i, lim, nw), ids,
		    &n) != 0)
			goto bail;
		v = lm_nll(model, ids, n);
		if (v < 0.0 || !isfinite(v))
			goto bail;
		sum += v;
		sq += v * v;
	}
	if (buf != pk->ids_next)
		free(buf);
	/* The probe reused the training cache buffers: recapture the graph. */
	lm_graph_invalidate();
	return probe_stats(sum, sq, lim, se);
bail:
	if (buf != pk->ids_next)
		free(buf);
	lm_graph_invalidate();
	return -1.0;
}

static double probe_windows(lm *model, const text_dataset *ds,
	int max_windows, pack_ctx *pk, double *se)
{
	double v;

	v = probe_windows_packed(model, ds, max_windows, pk, se);
	if (v >= 0.0)
		return v;
	return nll_windows_seq(model, ds, max_windows, se);
}

/*
** Held-out eval every --eval-every-tokens: the same K windows, spread over
** the validation file, each time. Logs the mean NLL per token (the log
** perplexity, in nats), its standard error over the windows, the
** perplexity and, when the vocabulary is known, the bits per byte.
*/
static double train_eval_report(lm *model, const text_dataset *val, int k,
	pack_ctx *pk, long at)
{
	char msg[240];
	double se;
	double v;
	int nw;
	int len;

	v = probe_windows(model, val, k, pk, &se);
	if (v < 0.0) {
		fprintf(stderr, "eval at %ld tokens: probe failed\n", at);
		return v;
	}
	if (g_progress_fn)
		return v;
	nw = text_dataset_n_windows(val);
	len = snprintf(msg, sizeof(msg), "eval at %ld tokens: val NLL %.4f "
	    "+- %.4f (ppl %.2f", at, v, se, exp(v));
	if (g_eval_bytes_per_token > 0.0 && len > 0 && len < (int)sizeof(msg))
		len += snprintf(msg + len, sizeof(msg) - (size_t)len,
		    ", %.4f bits/byte", v / log(2.0) / g_eval_bytes_per_token);
	if (len > 0 && len < (int)sizeof(msg))
		snprintf(msg + len, sizeof(msg) - (size_t)len, ", %d windows)",
		    k > 0 && k < nw ? k : nw);
	dbg_stamp(msg);
	return v;
}

/*
** Standalone probe (lm info / eval): a throwaway packed cache of up to
** PROBE_B windows. Falls back to the per-window path when it cannot be
** allocated.
*/
#define PROBE_B	8

static double nll_windows_se(const lm *model, const text_dataset *ds,
	int max_windows, double *se)
{
	pack_ctx tmp;
	size_t fr;
	size_t tot;
	double v;
	int nw;
	int lim;
	int b;
	int ab;

	if (!model || !ds)
		return -1.0;
	nw = text_dataset_n_windows(ds);
	lim = (max_windows > 0 && max_windows < nw) ? max_windows : nw;
	if (probe_batch_on() && lim >= 2 && ds->window >= 2
	    && ds->window <= LM_MAX_CTX) {
		b = lim < PROBE_B ? lim : PROBE_B;
		if (gpu_available() && gpu_mem_info(&fr, &tot) == 0) {
			ab = lm_batch_auto(ds->window, model->vocab_size, fr,
			    0.50, b, 2);
			if (ab >= 2 && ab < b)
				b = ab;
		}
		for (; b >= 2; b /= 2) {
			if (pack_ctx_init_once(&tmp, b, ds->window) != 0)
				continue;
			v = probe_windows_packed((lm *)model, ds, max_windows,
			    &tmp, se);
			pack_ctx_free(&tmp);
			if (v >= 0.0)
				return v;
		}
	}
	return nll_windows_seq(model, ds, max_windows, se);
}

double lm_nll_windows(const lm *model, const text_dataset *ds, int max_windows)
{
	return nll_windows_se(model, ds, max_windows, NULL);
}

double lm_eval_bytes_per_token(const lm *model, const text_dataset *ds, int k)
{
	int ids[LM_MAX_CTX];
	char *out;
	long bytes;
	long tokens;
	int nw;
	int cap;
	int n;
	int w;
	int i;

	nw = ds ? text_dataset_n_windows(ds) : 0;
	if (!model || nw <= 0)
		return 0.0;
	if (k <= 0 || k > nw)
		k = nw;
	cap = LM_MAX_CTX * 64 + 1;
	out = malloc((size_t)cap);
	if (!out)
		return 0.0;
	bytes = 0;
	tokens = 0;
	for (i = 0; i < k; i++) {
		if (text_dataset_window(ds, lm_eval_window(i, k, nw), ids, &n)
		    != 0)
			break;
		/*
		** Byte or BPE vocabulary: the decoder returns the bytes. Only the
		** n - 1 predicted tokens count, as in the NLL they are compared with.
		*/
		if (n < 2)
			continue;
		if (model->bpe) {
			w = lm_decode(model, ids + 1, n - 1, out, cap);
			if (w < 0)
				continue;
		} else {
			int j;

			w = 0;
			for (j = 1; j < n; j++) {
				if (ids[j] >= VOCAB_SPECIALS
				    && ids[j] < VOCAB_SPECIALS + LM_BYTE_VOCAB)
					w++;
			}
		}
		bytes += w;
		tokens += n - 1;
	}
	free(out);
	return tokens > 0 ? (double)bytes / (double)tokens : 0.0;
}

int lm_eval_dataset(const lm *model, const text_dataset *ds, int k,
	lm_eval_result *r)
{
	int nw;

	if (!model || !ds || !r)
		return -1;
	memset(r, 0, sizeof(*r));
	nw = text_dataset_n_windows(ds);
	if (nw <= 0)
		return -1;
	r->windows = k > 0 && k < nw ? k : nw;
	r->file_windows = nw;
	r->nll = nll_windows_se(model, ds, k, &r->se);
	if (r->nll < 0.0)
		return -1;
	r->ppl = exp(r->nll);
	r->bytes_per_token = lm_eval_bytes_per_token(model, ds, k);
	r->bpb = r->bytes_per_token > 0.0
	    ? r->nll / log(2.0) / r->bytes_per_token : -1.0;
	return 0;
}

/* Write S as a JSON string (quotes included), escaping what JSON needs. */
static void json_str(FILE *fp, const char *s)
{
	const unsigned char *p;

	fputc('"', fp);
	for (p = (const unsigned char *)(s ? s : ""); *p; p++) {
		if (*p == '"' || *p == '\\')
			fprintf(fp, "\\%c", *p);
		else if (*p == '\n')
			fputs("\\n", fp);
		else if (*p == '\t')
			fputs("\\t", fp);
		else if (*p < 32)
			fprintf(fp, "\\u%04x", *p);
		else
			fputc(*p, fp);
	}
	fputc('"', fp);
}

#define SAMPLE_MAX_PROMPTS	16

/*
** Batched greedy continuation of NP prompts by up to MAX_NEW tokens each,
** using one fixed (B, T_pad) packed forward per step (FA2 on GPU, ~4 LT
** algo entries so g_lt_algo never evicts training shapes) with FP8 paused
** so delayed FP8 activation scales are untouched. Reads live device weights
** (aliased BF16 masters) without syncing the optimizer to host.
*/
static int train_sample_batch(lm *model, char *const *prompts, int np,
	int max_new, char outs[][4096], int cap)
{
	int ids[SAMPLE_MAX_PROMPTS][LM_MAX_CTX];
	int len[SAMPLE_MAX_PROMPTS];
	int out_len[SAMPLE_MAX_PROMPTS];
	int done[SAMPLE_MAX_PROMPTS];
	char piece[1024];
	int *batch_ids = NULL;
	lm_cache *c = NULL;
	mat *h_last = NULL;
	mat *logits_m = NULL;
	int B;
	int T_pad;
	int max_p = 0;
	int active = 0;
	int fp8_was;
	int p;
	int step;
	int v;
	int best;
	int pn;
	int rc = -1;

	if (!model || !prompts || np <= 0 || np > SAMPLE_MAX_PROMPTS || max_new <= 0)
		return -1;
	for (p = 0; p < np; p++) {
		outs[p][0] = '\0';
		out_len[p] = 0;
		len[p] = lm_encode(model, prompts[p], ids[p], LM_MAX_CTX);
		done[p] = (len[p] <= 0 || len[p] >= LM_MAX_CTX) ? 1 : 0;
		if (!done[p]) {
			active++;
			if (len[p] > max_p)
				max_p = len[p];
		}
	}
	if (active == 0)
		return 0;
	T_pad = max_p + max_new;
	if (gpu_available())
		T_pad = (T_pad + 63) & ~63;
	if (T_pad > LM_MAX_CTX)
		T_pad = LM_MAX_CTX;
	if (T_pad < 2)
		T_pad = 2;
	B = (np >= 2) ? np : (gpu_available() ? 2 : 1);
	fp8_was = gpu_fp8_pause(1);
	batch_ids = calloc((size_t)B * (size_t)T_pad, sizeof(int));
	c = (B >= 2) ? lm_cache_create_packed(B, T_pad) : lm_cache_create(T_pad);
	h_last = mat_create(np, LM_D_MODEL);
	logits_m = mat_create(np, model->vocab_size);
	if (!batch_ids || !c || !h_last || !logits_m)
		goto out;
	for (step = 0; step < max_new && active > 0; step++) {
		memset(batch_ids, 0, (size_t)B * (size_t)T_pad * sizeof(int));
		for (p = 0; p < np; p++) {
			int cp = len[p] > T_pad ? T_pad : len[p];
			if (cp > 0)
				memcpy(batch_ids + (size_t)p * (size_t)T_pad,
				    ids[p], (size_t)cp * sizeof(int));
		}
		if (B >= 2) {
			if (lm_forward_cache_packed(model, batch_ids, B, T_pad, c) != 0)
				goto out;
		} else {
			if (lm_forward_cache(model, batch_ids, T_pad, c) != 0)
				goto out;
		}
		if (mat_pull_host(c->hidden) != 0 || !c->hidden->data)
			goto out;
		for (p = 0; p < np; p++) {
			int pos = len[p] > 0 ? len[p] - 1 : 0;
			if (pos >= T_pad)
				pos = T_pad - 1;
			memcpy(h_last->data + (size_t)p * (size_t)LM_D_MODEL,
			    c->hidden->data + ((size_t)p * (size_t)T_pad
			    + (size_t)pos) * (size_t)LM_D_MODEL,
			    (size_t)LM_D_MODEL * sizeof(ann_real));
		}
		mat_host_dirty(h_last);
		if (mat_mul(logits_m, h_last, model->w_head) != 0
		    || mat_ensure_host(logits_m) != 0)
			goto out;
		for (p = 0; p < np; p++) {
			const ann_real *row;
			ann_real best_v;

			if (done[p])
				continue;
			row = logits_m->data + (size_t)p * (size_t)model->vocab_size;
			best = 0;
			best_v = row[0] + model->b_head->data[0];
			for (v = 1; v < model->vocab_size; v++) {
				ann_real lv = row[v] + model->b_head->data[v];
				if (lv > best_v) {
					best_v = lv;
					best = v;
				}
			}
			if (best == VOCAB_EOS || len[p] >= T_pad || len[p] >= LM_MAX_CTX) {
				done[p] = 1;
				active--;
				continue;
			}
			ids[p][len[p]++] = best;
			pn = lm_decode(model, &best, 1, piece, (int)sizeof(piece));
			if (pn < 0 || out_len[p] + pn >= cap) {
				done[p] = 1;
				active--;
				continue;
			}
			memcpy(outs[p] + out_len[p], piece, (size_t)pn);
			out_len[p] += pn;
			outs[p][out_len[p]] = '\0';
		}
	}
	rc = 0;
out:
	mat_free(&logits_m);
	mat_free(&h_last);
	lm_cache_free(&c);
	free(batch_ids);
	gpu_fp8_pause(fp8_was);
	gpu_device_sync();
	return rc;
}

/*
** Timed samples: each prompt of g_sample_prompts continued greedily, one
** JSON line per prompt appended to g_sample_path and one log line each.
** Runs between optimizer steps; the captured step graph is recaptured after.
*/
static void train_sample_report(lm *model, lm_adam *opt, long at)
{
	char prompts[sizeof(g_sample_prompts)];
	char *ptrs[SAMPLE_MAX_PROMPTS];
	char outs[SAMPLE_MAX_PROMPTS][4096];
	char msg[600];
	char *p;
	char *bar;
	FILE *fp;
	time_t now;
	int np = 0;
	int i;
	int k;

	(void)opt;
	if (!model || !g_sample_path[0])
		return;
	fp = fopen(g_sample_path, "a");
	if (!fp)
		return;
	now = time(NULL);
	snprintf(prompts, sizeof(prompts), "%s", g_sample_prompts);
	for (p = prompts; p && *p && np < SAMPLE_MAX_PROMPTS; p = bar) {
		bar = strchr(p, '|');
		if (bar)
			*bar++ = '\0';
		if (!*p)
			continue;
		ptrs[np++] = p;
	}
	if (np > 0 && train_sample_batch(model, ptrs, np, g_sample_new, outs,
	    (int)sizeof(outs[0])) < 0) {
		for (i = 0; i < np; i++)
			snprintf(outs[i], sizeof(outs[i]), "(generation failed)");
	}
	for (i = 0; i < np; i++) {
		fprintf(fp, "{\"time\": %ld, \"tokens\": %ld, \"prompt\": ",
		    (long)now, at);
		json_str(fp, ptrs[i]);
		fputs(", \"text\": ", fp);
		json_str(fp, outs[i]);
		fputs("}\n", fp);
		for (k = 0; outs[i][k]; k++)
			if (outs[i][k] == '\n' || outs[i][k] == '\r')
				outs[i][k] = ' ';
		snprintf(msg, sizeof(msg), "sample at %ld tokens: %.120s|%.400s", at,
		    ptrs[i], outs[i]);
		dbg_stamp(msg);
	}
	fclose(fp);
	lm_graph_invalidate();
}

int lm_eval_run(const char *model_path, const char *const *data, int n_data,
	int window, int k, const char *json_path, lm_eval_result *res)
{
	lm *model;
	text_dataset *ds;
	lm_eval_result r;
	FILE *js;
	int rc;
	int i;
	int emitted;
	int prev_flash;
	int prev_prec;
	int prev_sync;

	if (!model_path || !data || n_data <= 0)
		return -1;
	if (window < 2)
		window = 64;
	if (window > LM_MAX_CTX)
		window = LM_MAX_CTX;
	model = lm_load_any(model_path);
	if (!model) {
		fprintf(stderr, "lm eval: cannot load %s\n", model_path);
		return -1;
	}
	js = NULL;
	if (json_path) {
		js = fopen(json_path, "a");
		if (!js) {
			fprintf(stderr, "lm eval: cannot write %s\n", json_path);
			lm_free(&model);
			return -1;
		}
	}
	lm_weights_to_device(model);
	prev_flash = attn_flash_enabled();
	prev_prec = gpu_compute_prec();
	prev_sync = gpu_sync_mode();
	if (gpu_available()) {
		/* Match lm train's held-out probe: BF16 + batch sync + FA2. */
		gpu_set_compute_prec(GPU_PREC_BF16);
		gpu_set_sync_mode(GPU_SYNC_BATCH);
		if (window > 256)
			attn_set_flash(1);
	}
	if (js) {
		fputs("{\"model\": ", js);
		json_str(js, model_path);
		fprintf(js, ", \"window\": %d, \"eval_windows\": %d, "
		    "\"files\": [", window, k);
	}
	rc = 0;
	emitted = 0;
	for (i = 0; i < n_data; i++) {
		/* Same windows as the training probe: stride = window. */
		ds = text_dataset_load_tok(data[i], window, model->bpe);
		if (ds)
			text_dataset_set_stride(ds, window);
		if (!ds || lm_eval_dataset(model, ds, k, &r) != 0) {
			fprintf(stderr, "lm eval: cannot evaluate %s\n", data[i]);
			text_dataset_free(&ds);
			rc = -1;
			continue;
		}
		text_dataset_free(&ds);
		if (res)
			res[i] = r;
		printf("%s: val NLL %.4f +- %.4f (ppl %.2f", data[i], r.nll,
		    r.se, r.ppl);
		if (r.bpb > 0.0)
			printf(", %.4f bits/byte", r.bpb);
		printf(", %d windows)\n", r.windows);
		if (js) {
			/* A file that failed above writes nothing: no stray comma. */
			fputs(emitted++ ? ", {\"path\": " : "{\"path\": ", js);
			json_str(js, data[i]);
			fprintf(js, ", \"nll\": %.6f, \"se\": %.6f, \"ppl\": %.4f, "
			    "\"bytes_per_token\": %.6f, \"bits_per_byte\": %.6f, "
			    "\"windows\": %d, \"file_windows\": %d}", r.nll,
			    r.se, r.ppl, r.bytes_per_token, r.bpb, r.windows,
			    r.file_windows);
		}
	}
	if (js) {
		fputs("]}\n", js);
		fclose(js);
	}
	if (gpu_available()) {
		gpu_device_sync();
		gpu_set_sync_mode(prev_sync);
		gpu_set_compute_prec(prev_prec);
	}
	attn_set_flash(prev_flash);
	lm_free(&model);
	return rc;
}

/* ---- Run manifest ------------------------------------------------------- */

/* First line of a command's stdout, trimmed; "unknown" on failure. */
static void manifest_cmd(const char *cmd, char *buf, size_t cap)
{
	FILE *fp;
	size_t n;

	buf[0] = '\0';
	fp = popen(cmd, "r");
	if (fp) {
		if (!fgets(buf, (int)cap, fp))
			buf[0] = '\0';
		pclose(fp);
	}
	n = strlen(buf);
	while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r'
	    || buf[n - 1] == ' '))
		buf[--n] = '\0';
	if (!buf[0])
		snprintf(buf, cap, "unknown");
}

static long manifest_file_size(const char *path)
{
	FILE *fp;
	long n;

	if (!path)
		return -1;
	fp = fopen(path, "rb");
	if (!fp)
		return -1;
	n = fseek(fp, 0, SEEK_END) == 0 ? ftell(fp) : -1;
	fclose(fp);
	return n;
}

/*
** Entries of the "starts" array of an existing manifest (between its
** brackets), so a resume keeps the earlier starts. Caller frees; NULL when
** the file is missing or has none.
*/
static char *manifest_prev_starts(const char *path)
{
	static const char key[] = "\"starts\": [";
	FILE *fp;
	char *buf;
	char *a;
	char *b;
	long n;

	fp = fopen(path, "rb");
	if (!fp)
		return NULL;
	buf = NULL;
	n = fseek(fp, 0, SEEK_END) == 0 ? ftell(fp) : -1;
	if (n > 0 && fseek(fp, 0, SEEK_SET) == 0)
		buf = malloc((size_t)n + 1);
	if (buf && fread(buf, 1, (size_t)n, fp) != (size_t)n) {
		free(buf);
		buf = NULL;
	}
	fclose(fp);
	if (!buf)
		return NULL;
	buf[n] = '\0';
	a = strstr(buf, key);
	b = a ? strstr(a, "\n\t]") : NULL;
	if (!a || !b) {
		free(buf);
		return NULL;
	}
	a += sizeof(key) - 1;
	*b = '\0';
	memmove(buf, a, strlen(a) + 1);
	if (!strchr(buf, '{')) {
		free(buf);
		return NULL;
	}
	return buf;
}

static void manifest_data(FILE *fp, const char *key, const char *path)
{
	fprintf(fp, "\t\"%s\": ", key);
	if (!path) {
		fputs("null,\n", fp);
		return;
	}
	fputs("{\"path\": ", fp);
	json_str(fp, path);
	fprintf(fp, ", \"bytes\": %ld},\n", manifest_file_size(path));
}

int lm_train_write_manifest(const char *ckpt_path, const lm_run_manifest *m)
{
	char path[1024];
	char tmp[1040];
	char git[128];
	char when[64];
	char *prev;
	char *cmd;
	size_t len;
	time_t now;
	struct tm *tm;
	FILE *fp;
	int i;
	int ga;

	if (!ckpt_path || !m)
		return -1;
	if (snprintf(path, sizeof(path), "%s.manifest.json", ckpt_path)
	    >= (int)sizeof(path))
		return -1;
	snprintf(tmp, sizeof(tmp), "%s.tmp", path);
	manifest_cmd("git rev-parse HEAD 2>/dev/null", git, sizeof(git));
	now = time(NULL);
	tm = gmtime(&now);
	if (!tm || !strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%SZ", tm))
		snprintf(when, sizeof(when), "unknown");
	/* The command line as one string, arguments separated by spaces. */
	len = 1;
	for (i = 0; i < m->argc; i++)
		len += strlen(m->argv[i] ? m->argv[i] : "") + 1;
	cmd = malloc(len);
	if (!cmd)
		return -1;
	cmd[0] = '\0';
	for (i = 0; i < m->argc; i++) {
		if (i)
			strcat(cmd, " ");
		strcat(cmd, m->argv[i] ? m->argv[i] : "");
	}
	prev = m->resume ? manifest_prev_starts(path) : NULL;
	fp = fopen(tmp, "w");
	if (!fp) {
		free(prev);
		free(cmd);
		return -1;
	}
	fputs("{\n\t\"checkpoint\": ", fp);
	json_str(fp, ckpt_path);
	fputs(",\n\t\"git_commit\": ", fp);
	json_str(fp, git);
	fputs(",\n\t\"build\": {\"backend\": ", fp);
	json_str(fp, gpu_backend_name());
	fputs(", \"flags\": ", fp);
#ifdef ANN_BUILD_FLAGS
	json_str(fp, ANN_BUILD_FLAGS);
#else
	json_str(fp, "unknown");
#endif
	fputs("},\n\t\"command\": ", fp);
	json_str(fp, cmd);
	fputs(",\n\t\"argv\": [", fp);
	for (i = 0; i < m->argc; i++) {
		if (i)
			fputs(", ", fp);
		json_str(fp, m->argv[i]);
	}
	fprintf(fp, "],\n\t\"shape\": {\"d_model\": %d, \"n_heads\": %d, "
	    "\"d_ff\": %d, \"n_blocks\": %d, \"vocab\": %d, \"window\": %d},\n",
	    LM_D_MODEL, LM_N_HEADS, LM_D_FF, LM_N_BLOCKS, m->vocab_size,
	    m->window);
	fprintf(fp, "\t\"arch\": {\"rmsnorm\": %d, \"swiglu\": %d, \"rope\": %d, "
	    "\"qk_norm\": %d, \"final_norm\": %d, \"rope_theta\": %.1f},\n",
	    lm_arch_cur.rmsnorm, lm_arch_cur.swiglu, lm_arch_cur.rope,
	    lm_arch_cur.qk_norm, lm_arch_cur.final_norm,
	    (double)lm_arch_cur.rope_theta);
	fprintf(fp, "\t\"z_loss\": %.6g,\n", lm_z_loss());
	ga = g_grad_accum;
	if (g_tokens_per_step > 0 && m->batch > 0 && m->window > 0) {
		int tok = m->batch * m->window;

		ga = (g_tokens_per_step + tok - 1) / tok;
		if (ga < 1)
			ga = 1;
	}
	fprintf(fp, "\t\"optimizer\": {\"lr\": %.6g, \"beta1\": %.6g, "
	    "\"beta2\": %.6g, \"eps\": %.6g, \"weight_decay\": %.6g, "
	    "\"grad_clip\": %.6g, \"muon\": %d, \"bf16_master\": %d, "
	    "\"batch\": %d, \"grad_accum\": %d, \"tokens_per_step\": %d},\n",
	    m->lr, m->beta1, m->beta2, m->eps, g_weight_decay, g_grad_clip,
	    m->muon, m->bf16_master, m->batch, ga,
	    g_tokens_per_step);
	manifest_data(fp, "data", m->data);
	manifest_data(fp, "val_data", m->val_data);
	fprintf(fp, "\t\"schedule\": {\"kind\": ");
	json_str(fp, g_decay_kind);
	fprintf(fp, ", \"token_budget\": %ld, \"warmup_steps\": %d, "
	    "\"decay_steps\": %d, \"decay_frac\": %.6g, \"lr_min\": %.6g, "
	    "\"sched_from\": %d, \"epochs\": %d, \"seed\": %d, "
	    "\"eval_every_tokens\": %ld, \"eval_windows\": %d},\n",
	    g_token_budget, g_warmup_steps, g_decay_steps, g_decay_frac,
	    g_lr_min, g_sched_from, m->epochs, m->seed, g_eval_every_tokens,
	    m->eval_windows);
	fputs("\t\"started_at\": ", fp);
	json_str(fp, when);
	fputs(",\n\t\"resume\": ", fp);
	if (m->resume)
		json_str(fp, m->resume);
	else
		fputs("null", fp);
	fputs(",\n\t\"starts\": [", fp);
	if (prev)
		fprintf(fp, "%s,", prev);
	fputs("\n\t\t{\"started_at\": ", fp);
	json_str(fp, when);
	fputs(", \"git_commit\": ", fp);
	json_str(fp, git);
	fputs(", \"command\": ", fp);
	json_str(fp, cmd);
	fputs(", \"resume\": ", fp);
	if (m->resume)
		json_str(fp, m->resume);
	else
		fputs("null", fp);
	fprintf(fp, ", \"epoch\": %d, \"window\": %d, \"adam_t\": %d, "
	    "\"tokens_done\": %ld}\n\t]\n}\n", m->prev_epoch, m->prev_step,
	    m->adam_t, m->tokens_done);
	free(prev);
	free(cmd);
	if (fclose(fp) != 0 || rename(tmp, path) != 0) {
		remove(tmp);
		return -1;
	}
	return 0;
}

/*
** The decay windows' order, built once per process (one fixed shuffle,
** independent of the epoch), and the main-dataset window index where the WSD
** decay starts. Returns 0 with *order NULL when no decay data is set.
*/
static int decay_setup(const text_dataset *ds, const int **order, int *dnw,
	long *start)
{
	static int *s_order;
	static int s_nw;
	static unsigned int s_seed;
	double tok;

	*order = NULL;
	*dnw = 0;
	*start = 0;
	if (!g_decay_ds)
		return 0;
	if (!lm_train_sched_wsd() || g_token_budget <= 0 || g_decay_frac <= 0.0
	    || g_decay_ds->window != ds->window
	    || g_decay_ds->masked != ds->masked) {
		fprintf(stderr, "lm train: decay data needs WSD with a token "
		    "budget and the window and masking of --data\n");
		return -1;
	}
	*dnw = text_dataset_n_windows(g_decay_ds);
	if (*dnw <= 0) {
		fprintf(stderr, "lm train: decay data has no windows\n");
		return -1;
	}
	if (!s_order || s_nw != *dnw || s_seed != g_shuffle_seed) {
		free(s_order);
		s_order = malloc((size_t)*dnw * sizeof(int));
		if (!s_order) {
			s_nw = 0;
			return -1;
		}
		s_nw = *dnw;
		s_seed = g_shuffle_seed;
		/* Not an epoch number the main data uses. */
		lm_train_epoch_order(s_order, s_nw, 1 << 20);
	}
	*order = s_order;
	/* First window whose tokens are at or past the decay start, as in
	** lm_train_tokens_lr. */
	tok = (double)g_token_budget * (1.0 - g_decay_frac);
	*start = (long)ceil(tok / (double)ds->window);
	return 0;
}

double lm_train_corpus(lm *model, text_dataset *ds, lm_adam *opt,
	int epochs, int batch_size, double lr, int debug,
	const char *ckpt_path, int epoch_base,
	int eval_every, int eval_windows)
{
	return lm_train_corpus_val(model, ds, opt, epochs, batch_size, lr, debug,
	    ckpt_path, epoch_base, eval_every, eval_windows, NULL);
}

double lm_train_corpus_val(lm *model, text_dataset *ds, lm_adam *opt,
	int epochs, int batch_size, double lr, int debug,
	const char *ckpt_path, int epoch_base,
	int eval_every, int eval_windows, const text_dataset *val)
{
	int ep;
	int nw;
	int idx;
	int b;
	int n;
	int total_steps;
	int done_steps;
	long tokens_done;
	long eval_mark = -1;	/* last eval multiple of g_eval_every_tokens */
	double sample_last = -1.0;	/* wall_sec() of the last samples */
	long at_now = 0;	/* tokens since the start of the run */
	int epoch_num;
	int *order;
	int j;
	int k;
	int bb;
	int win_tot;
	const int *dorder;	/* decay windows' order, or NULL */
	int dnw;
	long dstart;	/* first main window of the decay */
	int dsaid = 0;
	int ok;
	pack_ctx pk;
	double last;
	double win;
	double t0;
	double last_ckpt;
	char msg[192];

	if (!model || !ds || !opt || epochs <= 0 || lr <= 0.0)
		return -1.0;
	if (epoch_base < 0)
		epoch_base = 0;
	nw = text_dataset_n_windows(ds);
	if (nw <= 0)
		return -1.0;
	/* Alias weights/grads into optimizer flats before measuring free VRAM. */
	if (lm_adam_to_device(opt) != 0) {
		mat_try_pin(model->dw_head);
		lm_weights_to_device(model);
		lm_adam_invalidate(opt);
	}
	/* batch_size <= 0: auto (see resolve_batch). */
	batch_size = resolve_batch(batch_size, ds->window, model->vocab_size,
	    nw, debug);
	apply_tokens_per_step(batch_size, ds->window);
	order = malloc((size_t)nw * sizeof(int));
	if (!order || pack_ctx_init(&pk, &batch_size, ds->window, debug) != 0) {
		free(order);
		return -1.0;
	}
	if (ds->masked) {
		pk.mask = calloc((size_t)batch_size * (size_t)ds->window, 1);
		if (!pk.mask) {
			free(order);
			pack_ctx_free(&pk);
			return -1.0;
		}
	}
	for (j = 0; j < nw; j++)
		order[j] = j;
	if (decay_setup(ds, &dorder, &dnw, &dstart) != 0) {
		free(order);
		pack_ctx_free(&pk);
		return -1.0;
	}
	/* WSD warmup is in steps of this many tokens (pack_ctx_init set B). */
	lm_train_set_step_tokens((long)batch_size * (long)g_grad_accum
	    * (long)ds->window);
	g_budget_hit = 0;
	g_dbg_lr = 0.0;
	g_dbg_vocab = model->vocab_size;
	g_dbg_swiglu = (model->tr && model->tr->n_blocks > 0
	    && model->tr->blocks[0].ffn->swiglu) ? 1 : 0;
	g_dbg_window = ds->window;
	(void)gpu_copy_stream();	/* R8: create async copy stream if CUDA */
	total_steps = epochs * nw;
	done_steps = 0;
	tokens_done = 0;
	if (eval_every < 0)
		eval_every = 1;
	if (eval_windows < 0)
		eval_windows = 0;
	if (debug && !g_progress_fn)
		dbg_stamp("computing start NLL");
	{
		int head[LM_MAX_CTX];
		int nh = (int)text_dataset_head(ds, head, ctx_probe_len(ds));

		last = lm_nll(model, head, nh);
		gpu_graph_pool_release();
	}
	win = -1.0;
	if (eval_every > 0) {
		if (debug && !g_progress_fn) {
			snprintf(msg, sizeof(msg),
			    "computing start window NLL (eval_windows=%d)",
			    eval_windows);
			dbg_stamp(msg);
		}
		win = probe_windows(model, val ? val : ds, eval_windows, &pk,
		    NULL);
		gpu_graph_pool_release();
	}
	t0 = wall_sec();
	last_ckpt = t0;
	{
		train_progress tp;
		double best_val = -1.0;
		int stall = 0;
		char best_path[640];

		memset(&tp, 0, sizeof(tp));
		tp.epochs = epochs;
		tp.nw = nw;
		tp.total_steps = total_steps;
		tp.nll = last;
		tp.win_nll = win;
		tp.val_nll = val ? win : -1.0;
		tp.lr = lr;
		tp.batch = batch_size;
		tp.grad_accum = g_grad_accum;
		tp.ckpt_path = ckpt_path;
		tp.adam_t = opt->t;
		best_path[0] = '\0';
		if (ckpt_path)
			snprintf(best_path, sizeof(best_path), "%s.best", ckpt_path);
		if (debug && !g_progress_fn) {
			snprintf(msg, sizeof(msg),
			    "train loop: %d epochs, %d windows/epoch, batch %d x accum %d, lr %.4g",
			    epochs, nw, batch_size, g_grad_accum, lr);
			dbg_stamp(msg);
			if (win >= 0.0)
				snprintf(msg, sizeof(msg),
				    "start NLL %.4f  window NLL %.4f", last, win);
			else
				snprintf(msg, sizeof(msg),
				    "start NLL %.4f  window NLL skipped", last);
			dbg_stamp(msg);
		}
		for (ep = 0; ep < epochs; ep++) {
			int quit;
			int next_mid_pct;
			int mid_wins;

			quit = 0;
			next_mid_pct = 5;
			mid_wins = eval_windows > 0 ? eval_windows
			    : TRAIN_MID_VAL_DEFAULT_WINS;
			if (debug && !g_progress_fn) {
				snprintf(msg, sizeof(msg), "epoch %d/%d starting",
				    ep + 1, epochs);
				dbg_stamp(msg);
			}
			lm_train_epoch_order(order, nw, epoch_base + ep);
			idx = 0;
			/* Mid-epoch resume: skip windows the checkpoint covered. */
			if (ep == 0 && g_resume_pos > 0 && g_resume_pos < nw) {
				idx = g_resume_pos;
				/*
				** The start probe just ran: do not fire the
				** mid-epoch probe of the percentage already
				** passed right after it.
				*/
				(void)train_mid_val_due(idx, nw, &next_mid_pct);
				if (debug && !g_progress_fn) {
					snprintf(msg, sizeof(msg),
					    "resuming epoch %d at window %d/%d",
					    epoch_base + 1, idx, nw);
					dbg_stamp(msg);
				}
			}
			g_resume_pos = 0;
			while (idx < nw) {
				double step_lr;
				double elapsed;
				int ctl;
				/* Tokens since the start of the run (survives a resume). */
				long at0 = ((long)(epoch_base + ep) * nw + idx)
				    * (long)ds->window;

				at_now = at0;
				if (g_token_budget > 0 && at0 >= g_token_budget) {
					g_budget_hit = 1;
					quit = 1;
					break;
				}
				tp.epoch = ep;
				tp.epoch_done = idx;
				tp.done_steps = done_steps;
				tp.tokens_done = tokens_done;
				tp.nll = last;
				tp.win_nll = win;
				tp.val_nll = val ? win : -1.0;
				tp.lr = train_sched_lr(lr, opt->t, at0);
				tp.adam_t = opt->t;
				elapsed = wall_sec() - t0;
				tp.elapsed_sec = elapsed;
				tp.ms_tok = (tokens_done > 0 && elapsed > 0.0)
				    ? 1000.0 * elapsed / (double)tokens_done
				    : -1.0;
				fill_throughput(&tp, tokens_done, elapsed);
				ctl = train_control_point(model, opt, ckpt_path,
				    epoch_base + ep, idx, &tp);
				if (ctl > 0) {
					quit = 1;
					break;
				}
				if (ctl < 0) {
					lm_weights_ensure_host(model);
					lm_weights_host_dirty(model);
					free(order);
					pack_ctx_free(&pk);
					return -1.0;
				}
				/*
				** Device grads are aliased into d_grad and zeroed
				** by the Adam kernel. Zeroing each mat here was a
				** stack of sync memsets (~30ms). Host db_head is the
				** one accumulator CE adds on the CPU.
				*/
				vec_zero(model->db_head);
				/* Defer GEMM D2H until the optimizer step boundary. */
				gpu_set_sync_mode(GPU_SYNC_BATCH);
				/*
				** grad_accum packed microbatches of up to batch_size
				** windows each, summed into the grads before one Adam step.
				*/
				win_tot = 0;
				ok = 1;
				{
					double ce_sum = 0.0;
					int ce_w = 0;
					double t_win = 0.0;
					double t_pack = 0.0;
					double ts;

					for (k = 0; k < g_grad_accum && idx < nw
					    && ok; k++) {
						double mb_ce = -1.0;

						bb = nw - idx < batch_size
						    ? nw - idx : batch_size;
						ts = wall_sec();
						for (j = 0; j < bb; j++) {
							const text_dataset *src = ds;
							int wi = order[idx + j];
							long g = (long)(epoch_base + ep)
							    * nw + idx + j;

							if (dorder && g >= dstart) {
								src = g_decay_ds;
								wi = dorder[(g - dstart)
								    % dnw];
								if (!dsaid) {
									fprintf(stderr,
									    "[decay] reading the decay data from window %ld (%d windows)\n",
									    g, dnw);
									dsaid = 1;
								}
							}
							if (text_dataset_window_mask(src,
							    wi,
							    &pk.ids[j * ds->window],
							    pk.mask ? &pk.mask[j
							    * ds->window] : NULL,
							    &n) != 0
							    || n != ds->window) {
								ok = 0;
								break;
							}
						}
						t_win += wall_sec() - ts;
						/*
						** Sample CE every 8 microbatches:
						** skips CE D2H most steps (meter EMA).
						*/
						{
							static unsigned ce_tick;
							double *ce_ptr = NULL;

							if (((++ce_tick) & 7u)
							    == 0u)
								ce_ptr = &mb_ce;
							ts = wall_sec();
							if (!ok || pack_run(model,
							    &pk, bb, ce_ptr)
							    != 0) {
								ok = 0;
								break;
							}
							t_pack += wall_sec() - ts;
						}
						if (mb_ce >= 0.0) {
							ce_sum += mb_ce
							    * (double)bb;
							ce_w += bb;
						}
						idx += bb;
						win_tot += bb;
						done_steps += bb;
						tokens_done += bb * ds->window;
					}
					if (ok && ce_w > 0)
						train_ema_ce(&last,
						    ce_sum / (double)ce_w, 1);
					{
						static int s_loop_log = 6;
						const char *pe = getenv("ANN_STEP_PROF");

						if (s_loop_log > 0 && pe && pe[0] == '1') {
							fprintf(stderr,
							    "[loop] win=%.1fms pack=%.1fms\n",
							    t_win * 1e3, t_pack * 1e3);
							s_loop_log--;
						}
					}
				}
				if (!ok) {
					gpu_set_sync_mode(GPU_SYNC_EAGER);
					lm_weights_ensure_host(model);
					lm_weights_host_dirty(model);
					free(order);
					pack_ctx_free(&pk);
					tp.event = TRAIN_EV_FAIL;
					tp.msg = "train step failed";
					fprintf(stderr, "train step failed: CUDA '%s'\n",
					    gpu_debug_last_error());
					emit_progress(&tp);
					return -1.0;
				}
				b = win_tot;
				if (b <= 0) {
					gpu_set_sync_mode(GPU_SYNC_EAGER);
					break;
				}
				/*
				** Stay in BATCH sync through Adam: gather/update
				** are same-stream D2D after bwd, so a full
				** device sync here only stalls the CPU before
				** the next window pack. Progress/CE already
				** sample infrequently.
				*/
				/*
				** A1: Adam gathers device-authoritative dW D2D and
				** leaves weights device-authoritative.
				*/
				step_lr = train_sched_lr(lr, opt->t, at0);
				g_dbg_lr = step_lr;
				opt->weight_decay = g_weight_decay;
				opt->grad_clip = g_grad_clip;
				{
					double ta = wall_sec();
					static int s_adam_log = 6;
					const char *pe = getenv("ANN_STEP_PROF");

					/*
					** Mean over predicted tokens, so
					** --grad-clip bounds the usual
					** per-token gradient norm.
					*/
					lm_adam_step_scaled(opt, step_lr,
					    1.0 / ((double)b
					    * (double)(ds->window - 1)));
					if (s_adam_log > 0 && pe
					    && pe[0] == '1') {
						fprintf(stderr,
						    "[adam] %.1fms\n",
						    (wall_sec() - ta) * 1e3);
						s_adam_log--;
					}
				}
				/* Stay BATCH into the next microbatch. */
				elapsed = wall_sec() - t0;
				tp.epoch = ep;
				tp.epoch_done = idx;
				tp.done_steps = done_steps;
				tp.tokens_done = tokens_done;
				if (g_sample_sec > 0.0 && (sample_last < 0.0
				    || wall_sec() - sample_last >= g_sample_sec)) {
					train_sample_report(model, opt,
					    ((long)(epoch_base + ep) * nw + idx)
					    * (long)ds->window);
					sample_last = wall_sec();
				}
				if (val && g_eval_every_tokens > 0) {
					long at = ((long)(epoch_base + ep) * nw
					    + idx) * (long)ds->window;

					if (eval_mark < 0)
						eval_mark = at / g_eval_every_tokens;
					else if (at / g_eval_every_tokens > eval_mark) {
						double v;

						eval_mark = at / g_eval_every_tokens;
						v = train_eval_report(model, val,
						    mid_wins, &pk, at);
						if (v >= 0.0)
							win = v;
					}
				} else if (val && eval_every > 0
				    && train_mid_val_due(idx, nw, &next_mid_pct)) {
					double v;
					int pct = (int)(100.0 * (double)idx
					    / (double)nw);

					v = probe_windows(model, val, mid_wins, &pk,
					    NULL);
					if (v >= 0.0)
						win = v;
					if (debug && !g_progress_fn) {
						snprintf(msg, sizeof(msg),
						    "mid-epoch %d%%  val NLL %.4f"
						    " (%d windows)",
						    pct, win, mid_wins);
						dbg_stamp(msg);
					}
				}
				tp.nll = last;
				tp.win_nll = win;
				tp.val_nll = val ? win : -1.0;
				tp.lr = step_lr;
				tp.adam_t = opt->t;
				tp.elapsed_sec = elapsed;
				tp.ms_tok = (tokens_done > 0 && elapsed > 0.0)
				    ? 1000.0 * elapsed / (double)tokens_done
				    : -1.0;
				fill_throughput(&tp, tokens_done, elapsed);
				tp.event = TRAIN_EV_STEP;
				tp.msg = NULL;
				if (g_progress_fn)
					emit_progress(&tp);
				else if (debug)
					dbg_progress(ep, epochs, done_steps,
					    total_steps, idx, nw, last, win, t0,
					    tokens_done, 0);
				if (ckpt_path && g_ckpt_minutes > 0
				    && wall_sec() - last_ckpt
				    >= 60.0 * (double)g_ckpt_minutes) {
					/* Epoch not finished: store it with its window. */
					last_ckpt = wall_sec();
					if (lm_save_checkpoint(model, opt,
					    epoch_base + ep, idx, ckpt_path) == 0)
						snprintf(msg, sizeof(msg),
						    "saved checkpoint %s (epoch %d, "
						    "window %d/%d)", ckpt_path,
						    epoch_base + ep + 1, idx, nw);
					else
						snprintf(msg, sizeof(msg),
						    "mid-epoch checkpoint save failed "
						    "(%s)", ckpt_path);
					if (debug && !g_progress_fn)
						dbg_stamp(msg);
				}
				if (g_train_ctl && g_train_ctl->quit_save) {
					quit = 1;
					break;
				}
				if (g_token_budget > 0) {
					long at1 = ((long)(epoch_base + ep) * nw
					    + idx) * (long)ds->window;

					at_now = at1;
					if (at1 >= g_token_budget) {
						g_budget_hit = 1;
						quit = 1;
						break;
					}
				}
			}
			/*
			** Stopped on request inside the epoch: store the window
			** reached, as the timed save does, and skip the epoch end,
			** which would mark the epoch done.
			*/
			if (quit && idx < nw) {
				/* The budget is a clean end, not a stop to resume. */
				g_train_stopped = !g_budget_hit;
				if (ckpt_path && lm_save_checkpoint(model, opt,
				    epoch_base + ep, idx, ckpt_path) != 0) {
					dbg_stamp("stop: checkpoint save failed");
					lm_weights_ensure_host(model);
					lm_weights_host_dirty(model);
					free(order);
					pack_ctx_free(&pk);
					return -1.0;
				}
				snprintf(msg, sizeof(msg), "%s; saved "
				    "checkpoint %s (epoch %d, window %d/%d)",
				    g_budget_hit ? "token budget reached"
				    : "stopped on request",
				    ckpt_path ? ckpt_path : "(none)",
				    epoch_base + ep + 1, idx, nw);
				if (g_progress_fn) {
					tp.event = TRAIN_EV_SAVE;
					tp.msg = msg;
					emit_progress(&tp);
					tp.msg = NULL;
				} else {
					dbg_stamp(msg);
				}
				break;
			}
			/*
			** Epoch boundary: keep live train-CE EMA in `last`;
			** long-ctx lm_nll is a separate probe (do not clobber).
			*/
			{
				int head[LM_MAX_CTX];
				int nh = (int)text_dataset_head(ds, head,
				    ctx_probe_len(ds));
				double ctx_nll = lm_nll(model, head, nh);

				if (debug && !g_progress_fn && ctx_nll >= 0.0) {
					snprintf(msg, sizeof(msg),
					    "epoch %d ctx NLL %.4f (train EMA %.4f)",
					    ep + 1, ctx_nll, last);
					dbg_stamp(msg);
				}
			}
			if (eval_every > 0 && ((ep + 1) % eval_every) == 0)
				win = probe_windows(model, val ? val : ds,
				    eval_windows, &pk, NULL);
			epoch_num = epoch_base + ep + 1;
			if (ckpt_path) {
				if (lm_save_checkpoint(model, opt, epoch_num, 0,
				    ckpt_path) != 0) {
					if (debug && !g_progress_fn)
						dbg_stamp("checkpoint save failed");
					lm_weights_ensure_host(model);
					lm_weights_host_dirty(model);
					free(order);
					pack_ctx_free(&pk);
					tp.event = TRAIN_EV_FAIL;
					tp.msg = "checkpoint save failed";
					emit_progress(&tp);
					return -1.0;
				}
				snprintf(msg, sizeof(msg),
				    "saved checkpoint %s (epoch %d)",
				    ckpt_path, epoch_num);
				if (g_progress_fn) {
					tp.event = TRAIN_EV_SAVE;
					tp.msg = msg;
					tp.nll = last;
					tp.win_nll = win;
					emit_progress(&tp);
					tp.msg = NULL;
				} else if (debug) {
					dbg_stamp(msg);
				}
			}
			tp.epoch = ep;
			tp.epoch_done = nw;
			tp.done_steps = done_steps;
			tp.tokens_done = tokens_done;
			tp.nll = last;
			tp.win_nll = win;
			tp.val_nll = val ? win : -1.0;
			tp.lr = train_sched_lr(lr, opt->t, at_now);
			tp.adam_t = opt->t;
			tp.elapsed_sec = wall_sec() - t0;
			tp.ms_tok = (tokens_done > 0 && tp.elapsed_sec > 0.0)
			    ? 1000.0 * tp.elapsed_sec / (double)tokens_done
			    : -1.0;
			/* E16 diverge / E15 plateau on val (or train win) NLL. */
			{
				double metric = (val && win >= 0.0) ? win : last;

				if (metric != metric || metric > 1e6) {
					if (debug)
						dbg_stamp("E16 diverge: non-finite NLL");
					quit = 1;
				} else if (g_diverge_delta > 0.0 && best_val >= 0.0
				    && metric > best_val + g_diverge_delta) {
					if (debug)
						dbg_stamp("E16 diverge: NLL rose");
					quit = 1;
				} else if (metric >= 0.0
				    && (best_val < 0.0 || metric < best_val)) {
					best_val = metric;
					stall = 0;
					if (best_path[0])
						(void)lm_save_checkpoint(model, opt,
						    epoch_num, 0, best_path);
				} else if (g_early_stop_patience > 0) {
					stall++;
					if (stall >= g_early_stop_patience) {
						if (debug)
							dbg_stamp("E15 early-stop plateau");
						quit = 1;
					}
				}
			}
			tp.event = TRAIN_EV_EPOCH;
			if (win >= 0.0)
				snprintf(msg, sizeof(msg),
				    "epoch %d/%d done  NLL %.4f  window NLL %.4f",
				    ep + 1, epochs, last, win);
			else
				snprintf(msg, sizeof(msg),
				    "epoch %d/%d done  NLL %.4f  window NLL skipped",
				    ep + 1, epochs, last);
			tp.msg = msg;
			if (g_progress_fn) {
				emit_progress(&tp);
			} else if (debug) {
				dbg_progress(ep, epochs, done_steps, total_steps,
				    nw, nw, last, win, t0, tokens_done, 1);
				dbg_stamp(msg);
			}
			tp.msg = NULL;
			if (quit)
				break;
		}
	}
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	lm_weights_ensure_host(model);	/* A1: single D2H at end of training */
	lm_weights_host_dirty(model);	/* host owns weights again */
	{
		train_progress tp;

		memset(&tp, 0, sizeof(tp));
		tp.event = TRAIN_EV_DONE;
		tp.epochs = epochs;
		tp.epoch = ep < epochs ? ep : epochs - 1;
		tp.nw = nw;
		tp.total_steps = total_steps;
		tp.done_steps = done_steps;
		tp.tokens_done = tokens_done;
		tp.nll = last;
		tp.win_nll = win;
		tp.lr = train_sched_lr(lr, opt->t, at_now);
		tp.batch = batch_size;
		tp.grad_accum = g_grad_accum;
		tp.ckpt_path = ckpt_path;
		tp.adam_t = opt->t;
		tp.elapsed_sec = wall_sec() - t0;
		tp.ms_tok = (tokens_done > 0 && tp.elapsed_sec > 0.0)
		    ? 1000.0 * tp.elapsed_sec / (double)tokens_done : -1.0;
		tp.msg = "train loop finished";
		emit_progress(&tp);
	}
	if (debug && !g_progress_fn)
		dbg_stamp("train loop finished");
	free(order);
	pack_ctx_free(&pk);
	return last;
}

double lm_nll_stream(const lm *model, text_stream *st, int max_windows)
{
	int ids[LM_MAX_CTX];
	int n;
	int cnt;
	int r;
	double sum;
	double v;

	if (!model || !st || text_stream_rewind(st) != 0)
		return -1.0;
	sum = 0.0;
	cnt = 0;
	while ((max_windows <= 0 || cnt < max_windows)
	    && (r = text_stream_next(st, ids, &n)) == 1) {
		v = lm_nll(model, ids, n);
		if (v < 0.0 || !isfinite(v))
			return -1.0;
		sum += v;
		cnt++;
	}
	if (cnt == 0)
		return -1.0;
	return sum / (double)cnt;
}

double lm_train_stream(lm *model, text_stream *train, lm_adam *opt,
	int epochs, int batch_size, double lr, int debug,
	const char *ckpt_path, int epoch_base,
	int eval_every, int eval_windows, text_stream *val)
{
	int ep;
	int b;
	int r;
	int n;
	int n0;
	int ids0[LM_MAX_CTX];
	int k;
	int bb;
	int T;
	pack_ctx pk;
	int epoch_num;
	int done;
	int ok;
	long steps;
	long tokens;
	double last;
	double win;
	double t0;
	double el;
	char msg[192];

	if (!model || !train || !opt || epochs <= 0 || lr <= 0.0)
		return -1.0;
	if (epoch_base < 0)
		epoch_base = 0;
	if (eval_every < 0)
		eval_every = 1;
	T = text_stream_window(train);
	/* batch_size <= 0: auto (see resolve_batch). */
	batch_size = resolve_batch(batch_size, T, model->vocab_size, 0, debug);
	apply_tokens_per_step(batch_size, T);
	if (g_varlen) {
		text_stream_set_varlen(train, 1);
		if (val)
			text_stream_set_varlen(val, 1);
	}
	if (pack_ctx_init(&pk, &batch_size, T, debug) != 0)
		return -1.0;
	if (lm_adam_to_device(opt) != 0) {
		mat_try_pin(model->dw_head);
		lm_weights_to_device(model);
		lm_adam_invalidate(opt);
	}
	last = -1.0;
	win = -1.0;
	t0 = wall_sec();
	{
		train_progress tp;

		memset(&tp, 0, sizeof(tp));
		tp.epochs = epochs;
		tp.nw = 0;
		tp.total_steps = 0;
		tp.lr = lr;
		tp.batch = batch_size;
		tp.grad_accum = g_grad_accum;
		tp.ckpt_path = ckpt_path;
		tp.adam_t = opt->t;
		if (debug && !g_progress_fn) {
			snprintf(msg, sizeof(msg),
			    "stream train: %d epochs, window %d stride %d, batch %d, lr %.4g",
			    epochs, text_stream_window(train),
			    text_stream_stride(train), batch_size, lr);
			dbg_stamp(msg);
		}
		for (ep = 0; ep < epochs; ep++) {
			int quit;
			int next_mid_pct;
			int mid_wins;
			double ep_t0;

			quit = 0;
			next_mid_pct = 5;
			mid_wins = eval_windows > 0 ? eval_windows
			    : TRAIN_MID_VAL_DEFAULT_WINS;
			if ((ep > 0 || text_stream_count(train) > 0)
			    && text_stream_rewind(train) != 0)
				goto fail;
			/* Prefetch EOF flag must not carry across epochs. */
			pk.next_bb = 0;
			pk.next_done = 0;
			steps = 0;
			tokens = 0;
			n0 = 0;
			done = 0;
			/* Throughput must use this-epoch wall time (tokens reset). */
			ep_t0 = wall_sec();
			while (!done) {
				double step_lr;
				int ctl;

				tp.epoch = ep;
				tp.epoch_done = (int)text_stream_count(train);
				{
					long est = text_stream_est_count(train);

					tp.nw = est > 0 ? (int)est : 0;
					if (tp.nw > 0 && tp.epoch_done > tp.nw)
						tp.nw = tp.epoch_done;
				}
				tp.done_steps = (int)steps;
				tp.tokens_done = (long)tokens;
				tp.nll = last;
				tp.win_nll = win;
				tp.val_nll = val ? win : -1.0;
				tp.lr = lm_train_step_lr(lr, opt->t);
				tp.adam_t = opt->t;
				el = wall_sec() - ep_t0;
				tp.elapsed_sec = wall_sec() - t0;
				tp.ms_tok = (tokens > 0 && el > 0.0)
				    ? 1000.0 * el / (double)tokens : -1.0;
				fill_throughput(&tp, (int)tokens, el);
				/* A stream cannot skip windows: restart the epoch. */
				ctl = train_control_point(model, opt, ckpt_path,
				    epoch_base + ep, 0, &tp);
				if (ctl > 0) {
					quit = 1;
					break;
				}
				if (ctl < 0)
					goto fail;
				lm_adam_zero_grad(model);
				gpu_set_sync_mode(GPU_SYNC_BATCH);
				b = 0;
				ok = 1;
				{
					double ce_sum = 0.0;
					int ce_w = 0;
					double t_pack = 0.0;
					double t_pref = 0.0;
					double ts;

					for (k = 0; k < g_grad_accum && !done
					    && ok; k++) {
						double mb_ce = -1.0;

						/* E3: use prefetched ids_next when ready. */
						if (pk.next_bb > 0) {
							int *swap = pk.ids;
							int *swap_l = pk.lens;

							pk.ids = pk.ids_next;
							pk.ids_next = swap;
							pk.lens = pk.lens_next;
							pk.lens_next = swap_l;
							bb = pk.next_bb;
							if (pk.next_done)
								done = 1;
							pk.next_bb = 0;
						} else {
							bb = 0;
							while (bb < batch_size) {
								r = text_stream_next(
								    train,
								    &pk.ids[bb * T],
								    &n);
								if (r < 0)
									ok = 0;
								if (r != 1) {
									done = 1;
									break;
								}
								if (n < 2
								    || (!g_varlen
								    && n != T)) {
									done = 1;
									break;
								}
								pk.lens[bb] = n;
								if (n0 == 0) {
									memcpy(ids0,
									    &pk.ids[
									    bb * T],
									    (size_t)n
									    * sizeof(
									    int));
									n0 = n;
								}
								bb++;
							}
						}
						if (!ok)
							break;
						ts = wall_sec();
						if (bb > 0 && pack_run(model, &pk,
						    bb, &mb_ce) != 0) {
							ok = 0;
							done = 1;
							break;
						}
						t_pack += wall_sec() - ts;
						if (bb > 0 && mb_ce >= 0.0) {
							ce_sum += mb_ce
							    * (double)bb;
							ce_w += bb;
						}
						/*
						** E3: after GPU pack_run returns
						** (BATCH may still be draining), fill
						** the next ids buffer on CPU before
						** the forced device sync below.
						*/
						ts = wall_sec();
						if (!done && ok && pk.ids_next) {
							int nb = 0;
							int nn;

							pk.next_bb = 0;
							while (nb < batch_size) {
								r = text_stream_next(
								    train,
								    &pk.ids_next[
								    nb * T], &nn);
								if (r < 0)
									ok = 0;
								if (r != 1
								    || nn < 2
								    || (!g_varlen
								    && nn != T)) {
									pk.next_done
									    = 1;
									break;
								}
								pk.lens_next[nb]
								    = nn;
								nb++;
							}
							pk.next_bb = nb;
						}
						t_pref += wall_sec() - ts;
						b += bb;
						if (g_varlen) {
							int ti;

							for (ti = 0; ti < bb; ti++)
								tokens +=
								    pk.lens[ti];
						} else {
							tokens += (long)bb * T;
						}
					}
					if (ok && ce_w > 0)
						train_ema_ce(&last,
						    ce_sum / (double)ce_w, 1);
					{
						static int s_loop_log = 6;
						const char *pe = getenv("ANN_STEP_PROF");

						if (s_loop_log > 0 && pe && pe[0] == '1') {
							fprintf(stderr,
							    "[loop] pack=%.1fms pref=%.1fms\n",
							    t_pack * 1e3, t_pref * 1e3);
							s_loop_log--;
						}
					}
				}
				/* BATCH through Adam — same-stream after bwd. */
				if (!ok) {
					gpu_set_sync_mode(GPU_SYNC_EAGER);
					goto fail;
				}
				if (b <= 0) {
					gpu_set_sync_mode(GPU_SYNC_EAGER);
					break;
				}
				step_lr = lm_train_step_lr(lr, opt->t);
				opt->weight_decay = g_weight_decay;
				opt->grad_clip = g_grad_clip;
				{
					double ta = wall_sec();
					static int s_adam_log = 6;
					const char *pe = getenv("ANN_STEP_PROF");

					/* Mean over predicted tokens (see corpus path). */
					lm_adam_step_scaled(opt, step_lr,
					    1.0 / ((double)b * (double)(T - 1)));
					if (s_adam_log > 0 && pe && pe[0] == '1') {
						fprintf(stderr,
						    "[adam] %.1fms\n",
						    (wall_sec() - ta) * 1e3);
						s_adam_log--;
					}
				}
				gpu_set_sync_mode(GPU_SYNC_EAGER);
				steps++;
				el = wall_sec() - ep_t0;
				tp.epoch = ep;
				tp.epoch_done = (int)text_stream_count(train);
				{
					long est = text_stream_est_count(train);

					tp.nw = est > 0 ? (int)est : 0;
					if (tp.nw > 0 && tp.epoch_done > tp.nw)
						tp.nw = tp.epoch_done;
				}
				tp.done_steps = (int)steps;
				tp.tokens_done = (long)tokens;
				/*
				** Mid-epoch val subsample every ~5% (cheap vs train;
				** ~1–2% wall with M=32). Skip 100% — epoch-end does it.
				*/
				if (val && eval_every > 0
				    && train_mid_val_due(tp.epoch_done, tp.nw,
				    &next_mid_pct)) {
					double v;
					int pct = tp.nw > 0
					    ? (int)(100.0
					    * (double)tp.epoch_done
					    / (double)tp.nw) : 0;

					v = lm_nll_stream(model, val, mid_wins);
					if (v >= 0.0)
						win = v;
					if (debug && !g_progress_fn) {
						snprintf(msg, sizeof(msg),
						    "mid-epoch %d%%  val NLL %.4f"
						    " (%d windows)",
						    pct, win, mid_wins);
						dbg_stamp(msg);
					}
				}
				tp.nll = last;
				tp.win_nll = win;
				tp.val_nll = val ? win : -1.0;
				tp.lr = step_lr;
				tp.adam_t = opt->t;
				tp.elapsed_sec = wall_sec() - t0;
				tp.ms_tok = tokens > 0 && el > 0.0
				    ? 1000.0 * el / (double)tokens : -1.0;
				tp.event = TRAIN_EV_STEP;
				tp.msg = NULL;
				if (g_progress_fn) {
					fill_throughput(&tp, (int)tokens, el);
					emit_progress(&tp);
				} else if (debug) {
					/* Live \\r line (throttled); not every-200 stamps. */
					int win_done = tp.epoch_done;
					int win_total = tp.nw;
					int step_total;

					if (win_total > 0)
						step_total = win_total
						    / (batch_size > 0
						    ? batch_size : 1);
					else
						step_total = 0;
					if (step_total < 1 && win_total > 0)
						step_total = 1;
					fill_throughput(&tp, (int)tokens, el);
					dbg_progress(ep, epochs, (int)steps,
					    step_total > 0 ? step_total
					    : (int)steps, win_done, win_total,
					    last, win, ep_t0, (int)tokens, 0);
				}
				if (g_train_ctl && g_train_ctl->quit_save) {
					quit = 1;
					break;
				}
			}
			if (n0 == 0)
				goto fail;	/* empty stream */
			/* Stopped on request: a stream resumes at the epoch start. */
			if (quit) {
				g_train_stopped = 1;
				if (ckpt_path && lm_save_checkpoint(model, opt,
				    epoch_base + ep, 0, ckpt_path) != 0)
					goto fail;
				if (!g_progress_fn)
					dbg_stamp("stopped on request; the epoch "
					    "restarts on resume");
				break;
			}
			/* Keep live train CE EMA; fallback probe only if no steps. */
			if (last < 0.0 && n0 > 0)
				last = lm_nll(model, ids0, n0);
			if (val && eval_every > 0 && ((ep + 1) % eval_every) == 0)
				win = lm_nll_stream(model, val, eval_windows);
			epoch_num = epoch_base + ep + 1;
			if (ckpt_path && lm_save_checkpoint(model, opt, epoch_num, 0,
			    ckpt_path) != 0)
				goto fail;
			tp.epoch = ep;
			tp.nll = last;
			tp.win_nll = win;
			tp.val_nll = val ? win : -1.0;
			tp.tokens_done = (long)tokens;
			tp.done_steps = (int)steps;
			tp.epoch_done = (int)text_stream_count(train);
			{
				long est = text_stream_est_count(train);

				/* Prefer exact count just finished this epoch. */
				tp.nw = tp.epoch_done > 0 ? tp.epoch_done
				    : (est > 0 ? (int)est : 0);
			}
			tp.lr = lm_train_step_lr(lr, opt->t);
			tp.adam_t = opt->t;
			el = wall_sec() - ep_t0;
			tp.elapsed_sec = wall_sec() - t0;
			tp.ms_tok = tokens > 0 && el > 0.0
			    ? 1000.0 * el / (double)tokens : -1.0;
			fill_throughput(&tp, (int)tokens, el);
			tp.event = TRAIN_EV_EPOCH;
			if (win >= 0.0)
				snprintf(msg, sizeof(msg),
				    "epoch %d/%d done: %ld windows  NLL %.4f  val NLL %.4f",
				    ep + 1, epochs, text_stream_count(train),
				    last, win);
			else
				snprintf(msg, sizeof(msg),
				    "epoch %d/%d done: %ld windows  NLL %.4f",
				    ep + 1, epochs, text_stream_count(train), last);
			tp.msg = msg;
			if (g_progress_fn)
				emit_progress(&tp);
			else if (debug)
				dbg_stamp(msg);
			tp.msg = NULL;
			if (quit)
				break;
		}
		tp.event = TRAIN_EV_DONE;
		tp.msg = "train loop finished";
		tp.nll = last;
		emit_progress(&tp);
	}
	lm_weights_ensure_host(model);
	lm_weights_host_dirty(model);
	pack_ctx_free(&pk);
	return last;
fail:
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	lm_weights_ensure_host(model);
	lm_weights_host_dirty(model);
	{
		train_progress tp;

		memset(&tp, 0, sizeof(tp));
		tp.event = TRAIN_EV_FAIL;
		tp.msg = "stream train failed";
		emit_progress(&tp);
	}
	pack_ctx_free(&pk);
	return -1.0;
}

/* ---- lm bench hook ------------------------------------------------------ */

int lm_train_bench_packed(lm *model, lm_adam *opt, const int *ids, int *B,
	int T, double lr, int warmup, int steps, int profile,
	lm_step_time *out)
{
	pack_ctx pk;
	lm_step_time *o;
	double *ce_ptr;
	double ce;
	double t0;
	double ta;
	double t1;
	int Bv;
	int i;
	int rc;

	if (!model || !opt || !ids || !B || *B < 1 || T < 2 || T > LM_MAX_CTX
	    || warmup < 0 || steps < 1 || lr <= 0.0 || !out)
		return -1;
	Bv = *B;
	if (pack_ctx_init(&pk, &Bv, T, 0) != 0)
		return -1;
	*B = Bv;
	memcpy(pk.ids, ids, (size_t)Bv * (size_t)T * sizeof(int));
	for (i = 0; i < Bv; i++)
		pk.lens[i] = T;
	if (lm_adam_to_device(opt) != 0) {
		mat_try_pin(model->dw_head);
		lm_weights_to_device(model);
		lm_adam_invalidate(opt);
	}
	(void)gpu_copy_stream();
	opt->weight_decay = g_weight_decay;
	opt->grad_clip = g_grad_clip;
	g_bench_prof = profile ? 1 : 0;
	rc = -1;
	for (i = 0; i < warmup + steps; i++) {
		o = i >= warmup ? &out[i - warmup] : NULL;
		/*
		** Same pack_run + Adam as lm_train_corpus_val. CE is fetched on
		** the first, last and every 8th timed step only, like the train
		** meter, so the D2H read does not dominate small steps.
		*/
		ce = -1.0;
		ce_ptr = (o && (i == warmup || i == warmup + steps - 1
		    || ((i - warmup) & 7) == 0)) ? &ce : NULL;
		g_phase_ms[0] = -1.0;
		g_phase_ms[1] = -1.0;
		g_phase_ms[2] = -1.0;
		gpu_device_sync();
		t0 = wall_sec();
		vec_zero(model->db_head);
		gpu_set_sync_mode(GPU_SYNC_BATCH);
		if (pack_run(model, &pk, Bv, ce_ptr) != 0)
			goto done;
		if (profile)
			gpu_device_sync();
		ta = wall_sec();
		lm_adam_step_scaled(opt, lr, 1.0 / (double)Bv);
		gpu_device_sync();
		t1 = wall_sec();
		if (!o)
			continue;
		o->ms = 1000.0 * (t1 - t0);
		/* Graph replay skips the timed body: phases stay -1. */
		o->fwd_ms = g_phase_ms[0];
		o->loss_ms = g_phase_ms[1];
		o->bwd_ms = g_phase_ms[2];
		o->adam_ms = profile ? 1000.0 * (t1 - ta) : -1.0;
		o->ce = ce;
	}
	rc = 0;
done:
	g_bench_prof = 0;
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	pack_ctx_free(&pk);
	return rc;
}
