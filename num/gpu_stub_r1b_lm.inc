/*
** run1b seam: final norm and z-loss kernels (worker 06, R1B3/R1B7), CPU-only build.
** Included at the end of gpu_stub.c: stubs for gpu_r1b_lm.h (report failure).
*/
int gpu_r1b_ln_forward_fp32(ann_real *y, const ann_real *x,
	const ann_real *gamma, const ann_real *beta, ann_real *x_hat,
	ann_real *mean, ann_real *inv_std, int T, int d, double eps)
{
	(void)y;
	(void)x;
	(void)gamma;
	(void)beta;
	(void)x_hat;
	(void)mean;
	(void)inv_std;
	(void)T;
	(void)d;
	(void)eps;
	return -1;
}

int gpu_r1b_rms_forward_fp32(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv_rms, int T, int d,
	double eps)
{
	(void)y;
	(void)x;
	(void)gamma;
	(void)x_hat;
	(void)inv_rms;
	(void)T;
	(void)d;
	(void)eps;
	return -1;
}

int gpu_r1b_ce_zloss(ann_real *logits, const int *tgt, int rows, int V,
	double coef, ann_real *db_host, double *mean_ce)
{
	(void)logits;
	(void)tgt;
	(void)rows;
	(void)V;
	(void)coef;
	(void)db_host;
	(void)mean_ce;
	return -1;
}

int gpu_r1b_ce_zloss_bf16(ann_real *logits, const int *tgt, int rows, int V,
	double coef, const ann_real *bias, ann_real *db_host, double *mean_ce)
{
	(void)logits;
	(void)tgt;
	(void)rows;
	(void)V;
	(void)coef;
	(void)bias;
	(void)db_host;
	(void)mean_ce;
	return -1;
}

int gpu_r1b_z_fetch_sum(double *z_sum)
{
	(void)z_sum;
	return -1;
}
