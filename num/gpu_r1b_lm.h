/*
** run1b seam: final norm and z-loss kernels (worker 06, R1B3/R1B7).
** Included at the end of gpu.h (C linkage). Declarations only.
*/
#ifndef GPU_R1B_LM_H__
#define GPU_R1B_LM_H__

/*
** Final norm: gpu_layernorm_forward_ex with the FP32 output always written
** (never only its BF16 twin), x_hat stored. -1: nothing done.
*/
int	gpu_r1b_ln_forward_fp32(ann_real *y, const ann_real *x,
	    const ann_real *gamma, const ann_real *beta, ann_real *x_hat,
	    ann_real *mean, ann_real *inv_std, int T, int d, double eps);
/* The same for an RMSNorm final norm (layernorm.rms). */
int	gpu_r1b_rms_forward_fp32(ann_real *y, const ann_real *x,
	    const ann_real *gamma, ann_real *x_hat, ann_real *inv_rms, int T,
	    int d, double eps);

/*
** Head loss with z-loss, FP32, in place over the device logits (bias
** already added): per target row, lse = log sum exp, p = softmax, the CE
** of the target, and delta = p - onehot + 2 coef lse p (the gradient of
** CE + coef lse^2); masked rows (tgt -1) become zero. db_host += the
** column sums of delta (on the device in graph mode, like
** gpu_ce_delta_from_softmax). *mean_ce (may be NULL) = plain CE summed over
** target rows / rows; the CE sum also feeds gpu_ce_fetch_mean (graph
** replay). The sum of lse^2 over target rows stays on the device for
** gpu_r1b_z_fetch_sum. -1: nothing was launched (logits intact, use the
** host path); -2: failed after the launch (logits lost).
*/
int	gpu_r1b_ce_zloss(ann_real *logits, const int *tgt, int rows, int V,
	    double coef, ann_real *db_host, double *mean_ce);
/* Fused BF16 batch-mode z-loss head (bias, online softmax, db, in-place BF16 delta). */
int	gpu_r1b_ce_zloss_bf16(ann_real *logits, const int *tgt, int rows,
	    int V, double coef, const ann_real *bias, ann_real *db_host,
	    double *mean_ce);
/* Sum of lse^2 of the last gpu_r1b_ce_zloss (waits for the stream). */
int	gpu_r1b_z_fetch_sum(double *z_sum);

#endif
