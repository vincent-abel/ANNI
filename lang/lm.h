/*
**	Language model: embed + transformer + next-token head + backward
*/
#ifndef LM_H__
#define LM_H__

#include "block.h"
#include "bpe.h"
#include "embed.h"
#include "mat.h"
#include "vocab.h"

typedef struct	lm {
	vocab		*vocab;
	bpe		*bpe;		/* NULL = byte tokenizer (default) */
	embed		*embed;
	transformer	*tr;
	mat		*w_head;
	vec		*b_head;
	mat		*dw_head;
	vec		*db_head;
	layernorm	*ln_f;		/* lm_arch_cur.final_norm, else NULL */
	int		vocab_size;
} lm;

/*
** z-loss: adds coef * (log Z)^2 per predicting row to the training loss,
** Z the softmax normaliser of the logits (keeps them from drifting). 0 = off.
*/
void	lm_set_z_loss(double coef);
double	lm_z_loss(void);
/*
** coef * mean lse^2 over the predicting rows of the last z-loss CE, -1 when
** none ran. On the device it waits for the stream: call it only to report.
*/
double	lm_z_loss_last(void);

/*
** B sequences of T tokens packed back to back: n = B*T rows. Classic
** (single-window) caches have B = 1, T = n. Packed caches own fat (B*T)
** hidden / LN / FFN buffers plus B per-sequence attention caches.
*/
typedef struct	lm_cache {
	int			*ids;
	int			n;		/* B * T */
	int			B;
	int			T;
	mat			*hidden;
	transformer_cache	*trc;
} lm_cache;

lm	*lm_create(void);
/* Byte-tokenizer model with a vocab_size-row head (bench a BPE-sized head). */
lm	*lm_create_vocab(int vocab_size);
/* Subword model: vocab_size = tok->vocab_size. Takes ownership of tok on success. */
lm	*lm_create_bpe(bpe *tok);
/* Same, with one table for the token embedding and the head (see embed.h). */
lm	*lm_create_bpe_tied(bpe *tok);
/* Attach/replace the tokenizer of an existing model (sizes must match). */
int	lm_attach_bpe(lm *model, bpe *tok);
/* Tokenize with the model's tokenizer (byte or BPE). Same contract as tokenize_*. */
int	lm_encode(const lm *model, const char *text, int *ids, int max_ids);
int	lm_decode(const lm *model, const int *ids, int n_ids, char *out,
		int out_cap);
void	lm_free(lm **model);
void	lm_zero_grad(lm *model);
/*
** GPU residency (no-ops on CPU builds). Weights have persistent device twins
** pinned at create. Training: lm_weights_to_device() uploads them (state
** "synced") so GEMMs read the twin with no per-op H2D; call it once at the
** start of a run (A1: Adam then updates the twins in place, no re-upload).
** lm_grads_ensure_host() pulls device-authoritative dW to host (only the
** host Adam fallback needs it). lm_weights_host_dirty() must be called
** before any host code writes weights again (end of training, load, ...).
*/
void	lm_weights_to_device(lm *model);
void	lm_weights_host_dirty(lm *model);
void	lm_grads_ensure_host(lm *model);
/*
** A1: Adam keeps weights device-authoritative between steps (no per-step
** D2H/H2D). Call lm_weights_ensure_host() before host code reads weight
** ->data directly (save/generate/quantize; end of training does this).
** lm_wgrads_zero_device() zeroes dW host+twin so no zero upload is needed.
*/
void	lm_weights_ensure_host(lm *model);
void	lm_wgrads_zero_device(lm *model);
void	lm_wgrads_free_device(lm *model);
int	lm_forward(mat *hidden, const lm *model, const int *ids, int n);
int	lm_forward_cache(lm *model, const int *ids, int n, lm_cache *c);
int	lm_logits_at(vec *logits, const lm *model, const mat *hidden, int t);
/* mean_ce may be NULL; otherwise receives mean softmax CE over predicting rows. */
int	lm_loss_backward(lm *model, const lm_cache *c, const int *ids, int n,
		mat *dhidden, double *mean_ce);
int	lm_backward(lm *model, const mat *dhidden, const lm_cache *c);
double	lm_nll(const lm *model, const int *ids, int n);
/* Probe loss of B packed windows (one forward, one head GEMM); win_nll[B].
** -1 when not applicable (caller falls back to lm_nll per window). */
int	lm_nll_packed(lm *model, lm_cache *c, const int *ids, int B, int T,
		double *win_nll);
/* Same forward, per token: row_nll[B * (T - 1)], row b * (T - 1) + t being
** the loss of token t + 1 of window b. */
int	lm_nll_rows_packed(lm *model, lm_cache *c, const int *ids, int B, int T,
		float *row_nll);
double	lm_perplexity(const lm *model, const int *ids, int n);
double	lm_train_steps(lm *model, const char *text, int steps, double lr);

lm_cache	*lm_cache_create(int n);
void		lm_cache_free(lm_cache **c);

/*
** Token-parallel packed training (B sequences of T tokens in one step).
** ids is B*T ints, row b*T+t = token t of sequence b. Attention is causal per
** sequence; every other layer sees one (B*T) x D GEMM. The head/CE runs one
** GEMM over the B*(T-1) predicting rows (position t predicts ids[b*T+t+1]).
** Grads are summed over all B*(T-1) rows (scale by 1/B in the optimizer).
** B == 1 matches the classic single-window path.
*/
lm_cache	*lm_cache_create_packed(int B, int T);
int	lm_forward_cache_packed(lm *model, const int *ids, int B, int T,
		lm_cache *c);
/* dhidden is (B*T) x D; the last row of each sequence gets zero gradient.
** lens optional (E8): lens[b] in [2,T] real tokens; pad rows get zero grad.
** mean_ce may be NULL; otherwise mean CE over B*(T-1) predicting rows. */
int	lm_loss_backward_packed(lm *model, const lm_cache *c, const int *ids,
		int B, int T, mat *dhidden, double *mean_ce);
int	lm_loss_backward_packed_lens(lm *model, const lm_cache *c,
		const int *ids, int B, int T, const int *lens, mat *dhidden,
		double *mean_ce);
int	lm_backward_packed(lm *model, const mat *dhidden, const lm_cache *c);
/*
** One packed microbatch (forward, CE, backward) of B sequences of T ids;
** with lm_graph_enable(1) a steady microbatch is a CUDA-graph replay (see
** lm.c). No loss mask, no varlen. lm_graph_replays counts the replays.
*/
int	lm_graph_step(lm *model, lm_cache *c, mat *dh, const int *ids, int B,
	    int T, double *mean_ce);
void	lm_graph_enable(int on);
long	lm_graph_replays(void);
void	lm_graph_invalidate(void);
/*
** Loss mask for the packed loss: mask[b*T+t] = 0 drops the loss of
** predicting token t of sequence b (chat fine-tune: user turns). The
** pointer is kept until the next call; NULL restores loss on every token.
*/
void	lm_loss_set_mask(const unsigned char *mask);

/*
** Estimated working-set bytes of one packed step (activation caches, backward
** temporaries, per-sequence attention scores, logits/delta of the head).
*/
size_t	lm_packed_bytes(int B, int T, int vocab_size);
/*
** Largest B in [1, max_b] with lm_packed_bytes(B, T, vocab) < frac * free_bytes
** (at least 1). free_bytes == 0 (unknown / no GPU) returns fallback.
*/
int	lm_batch_auto(int T, int vocab_size, size_t free_bytes, double frac,
		int max_b, int fallback);

#endif
