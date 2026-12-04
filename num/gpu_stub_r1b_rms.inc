/*
** run1b seam: RMSNorm kernels (worker 01, R1B3), CPU-only build.
** Included at the end of gpu_stub.c: stubs for gpu_r1b_rms.h (report failure).
*/
int gpu_rms_forward(ann_real *y, const ann_real *x, const ann_real *gamma,
	ann_real *x_hat, ann_real *inv_rms, int T, int d, double eps)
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

int gpu_rms_backward(mat *dx, const mat *dy, const ann_real *gamma,
	const ann_real *x_hat, const ann_real *inv_rms, int T, int d,
	ann_real *dgamma)
{
	(void)dx;
	(void)dy;
	(void)gamma;
	(void)x_hat;
	(void)inv_rms;
	(void)T;
	(void)d;
	(void)dgamma;
	return -1;
}

int gpu_rms_backward_acc(mat *dx, const mat *dy, const ann_real *gamma,
	const ann_real *x_hat, const ann_real *inv_rms, int T, int d,
	ann_real *dgamma)
{
	(void)dx;
	(void)dy;
	(void)gamma;
	(void)x_hat;
	(void)inv_rms;
	(void)T;
	(void)d;
	(void)dgamma;
	return -1;
}

int gpu_rms_backward_x(mat *dx, const mat *dy, const ann_real *gamma,
	const ann_real *x, const ann_real *inv_rms, int T, int d,
	ann_real *dgamma, int accumulate)
{
	(void)dx;
	(void)dy;
	(void)gamma;
	(void)x;
	(void)inv_rms;
	(void)T;
	(void)d;
	(void)dgamma;
	(void)accumulate;
	return -1;
}

int gpu_rms_xhat(ann_real *x_hat, const ann_real *x,
	const ann_real *inv_rms, int T, int d)
{
	(void)x_hat;
	(void)x;
	(void)inv_rms;
	(void)T;
	(void)d;
	return -1;
}
