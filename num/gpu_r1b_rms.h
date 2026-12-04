/*
** run1b seam: RMSNorm kernels (worker 01, R1B3).
** Included at the end of gpu.h (C linkage). Declarations only.
**
** RMSNorm per row: inv_rms = 1 / sqrt(mean(x^2) + eps), x_hat = x * inv_rms,
** y = gamma * x_hat. No mean, no beta: the layernorm object keeps its beta
** and dbeta (both stay zero) and these entry points never touch them.
** Same pointer rules and return contract as the gpu_layernorm_* calls:
** 0 = done on the device, -1 = the caller takes its CPU path.
*/
#ifndef GPU_R1B_RMS_H__
#define GPU_R1B_RMS_H__

/*
** y = gamma * x * inv_rms per row of T x d. y may alias x; x_hat and
** inv_rms may be NULL. In BF16 training y is written as its BF16 twin only,
** as gpu_layernorm_forward_ex does.
*/
int	gpu_rms_forward(ann_real *y, const ann_real *x, const ann_real *gamma,
		ann_real *x_hat, ann_real *inv_rms, int T, int d, double eps);
/* RMSNorm backward from the stored x_hat; dgamma += (device accumulator). */
int	gpu_rms_backward(mat *dx, const mat *dy, const ann_real *gamma,
		const ann_real *x_hat, const ann_real *inv_rms, int T, int d,
		ann_real *dgamma);
/* dx += the above (dx must be device-resident). */
int	gpu_rms_backward_acc(mat *dx, const mat *dy, const ann_real *gamma,
		const ann_real *x_hat, const ann_real *inv_rms, int T, int d,
		ann_real *dgamma);
/*
** Same with x_hat recomputed from the RMSNorm input x and the stored
** inv_rms (accumulate: dx +=). -1 = materialise x_hat with gpu_rms_xhat
** and use the above.
*/
int	gpu_rms_backward_x(mat *dx, const mat *dy, const ann_real *gamma,
		const ann_real *x, const ann_real *inv_rms, int T, int d,
		ann_real *dgamma, int accumulate);
/* x_hat = x * inv_rms per row, as the forward computes it. */
int	gpu_rms_xhat(ann_real *x_hat, const ann_real *x,
		const ann_real *inv_rms, int T, int d);

#endif
