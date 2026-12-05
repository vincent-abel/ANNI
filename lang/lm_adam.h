/*
**	Adam optimizer over flat LM param/grad slots
*/
#ifndef LM_ADAM_H__
#define LM_ADAM_H__

#include <stdio.h>
#include "lm.h"

/*
** One contiguous run of the flat param/grad vectors: a weight mat (+ its dW)
** or a bias/LN vec. `off` is the element offset into d_param/d_grad/d_m/d_v
** (byte offset = off * sizeof(ann_real)), so each run can be gathered from /
** scattered to its mat's d_data with device-to-device copies only.
*/
typedef struct	lm_adam_seg {
	mat	*w;
	mat	*dw;
	vec	*wv;
	vec	*dwv;
	int	off;
	int	n;
	/*
	** run1b: element offset of this run in the device flats. Equal to
	** off unless Muon is on, which moves the Muon matrices after every
	** AdamW run so d_v only covers [0, n_adam).
	*/
	int	doff;
	int	rows;	/* matrix shape (vecs: 1 x n) */
	int	cols;
	int	block_mat;	/* wq, wk, wv, wo, w1, w2: Muon candidates */
	int	muon;	/* updated by Muon (block_mat and opt->muon) */
} lm_adam_seg;

typedef struct	lm_adam {
	ann_real	*m;	/* host moments in checkpoint order (NULL while GPU-resident) */
	ann_real	*v;
	lm_adam_seg	*segs;
	int	n_segs;
	int	n;
	int	t;
	double	beta1;
	double	beta2;
	double	eps;
	/* Persistent GPU state (lazy; NULL on CPU builds). */
	ann_real	*d_param;	/* A1: source of truth between steps */
	void		*d_param_bf16;	/* Adam-fused BF16 twins (GEMM path) */
	ann_real	*d_grad;
	ann_real	*d_m;	/* device m/v stay resident across steps */
	void		*d_m_muon;	/* BF16 Muon momentum under --bf16-master */
	ann_real	*d_v;
	int	dev_mv;	/* 1: d_m/d_v newer than slots[].m/v */
	int	params_valid;	/* 1: d_param already mirrors the weights */
	int	offload_mv;	/* S13: keep m/v on host between steps */
	double	weight_decay;	/* E2 AdamW-style; 0 = off */
	double	grad_clip;	/* E2 global L2 clip; 0 = off */
	double	last_grad_norm;	/* device path: L2 norm before clipping */
	/* run1b (R1B5/R1B6), both off by default: legacy steps unchanged. */
	int	bf16_master;	/* weights stochastically rounded to BF16 */
	int	muon;	/* Muon on the block matrices, AdamW elsewhere */
	double	muon_mu;	/* Muon momentum (0.95) */
	unsigned	sr_seed;	/* stochastic rounding hash seed */
	int	n_adam;	/* device flat [0, n_adam) is AdamW (d_v size) */
	void	*d_muon_ws;	/* Newton-Schulz workspace (device) */
	int	muon_max_rc;	/* workspace bounds: largest matrix */
	int	muon_max_s;	/* and its largest smaller side */
	size_t	dev_bytes;	/* device bytes held by the flats + workspace */
} lm_adam;

/*
** run1b optimizer options (worker 07 guards its flags on LM_ADAM_HAS_R1B).
** Set them after lm_adam_create (or lm_load_checkpoint) and before the
** first step; a change after a GPU step syncs m/v to host and rebuilds the
** device flats.
**
** BF16 master: every updated weight is rounded to BF16 with stochastic
** rounding (r1b_bf16_sr, hash of sr_seed, step and flat index). The update
** itself is computed in FP32; gradients stay FP32. The device keeps an FP32
** mirror holding the same BF16 values for FP32 consumers of w->d_data.
**
** Muon: the block matrices (wq, wk, wv, wo, w1, w2) use Muon with an FP32
** momentum M = mu M + g, Nesterov U = g + mu M, O = NewtonSchulz5(U/|U|_F),
** W -= lr (0.2 sqrt(max(rows, cols)) O + wd W). The table, head, biases and
** norm vectors keep AdamW. M lives in the slot's m (v stays 0), so
** checkpoints keep their format.
*/
#define LM_ADAM_HAS_R1B	1
void	lm_adam_set_bf16_master(lm_adam *opt, int on);
void	lm_adam_set_muon(lm_adam *opt, int on);
/* Device bytes of the optimizer flats (0 before the first GPU step). */
size_t	lm_adam_device_bytes(const lm_adam *opt);
/*
** CPU reference of the Muon orthogonalization: out = NewtonSchulz5(x /
** |x|_F) for a rows x cols row-major x, transposed internally when
** rows > cols, with BF16 rounding of every GEMM input as on the GPU.
** -1 on allocation failure.
*/
int	lm_muon_newton_schulz(const ann_real *x, ann_real *out, int rows,
	    int cols);

lm_adam	*lm_adam_create(lm *model);
/* Total learnable scalars (embed + blocks + head), matching Adam slot count. */
int	lm_param_count(const lm *model);
void	lm_adam_free(lm_adam **opt);
void	lm_adam_zero_grad(lm *model);
void	lm_adam_step(lm_adam *opt, double lr);
/*
** Adam with g = grad_scale * grad (e.g. 1/B), folded into the update.
** GPU path: device-authoritative dW is gathered D2D into d_grad, the update
** runs on d_param/d_m/d_v, and d_param is scattered D2D back into each
** weight's d_data (weight left device-authoritative; no D2H). Only host-side
** consumers (embedding table, bias/LN vecs) are copied back per step.
*/
void	lm_adam_step_scaled(lm_adam *opt, double lr, double grad_scale);
/* Force the next step to re-read weights (call after host rewrites them). */
void	lm_adam_invalidate(lm_adam *opt);
/* Allocate and alias the optimizer's device flats before the next step. */
int	lm_adam_to_device(lm_adam *opt);
/*
** Pull device-resident m/v into host opt->m/opt->v and make host weights
** current.
*/
int	lm_adam_sync_host(lm_adam *opt);
/* Stream interleaved (m, v) checkpoint section without full host mirrors. */
int	lm_adam_write_mv(const lm_adam *opt, FILE *fp);
int	lm_adam_read_mv(lm_adam *opt, FILE *fp);
/* S13: when on, pull m/v to host and free device m/v after each step. */
void	lm_adam_set_offload(int on);

#endif
