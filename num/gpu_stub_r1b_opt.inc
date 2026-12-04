/*
** run1b seam: BF16 master weights and Muon kernels (worker 05, R1B5/R1B6), CPU-only build.
** Included at the end of gpu_stub.c: stubs for gpu_r1b_opt.h (report failure).
*/
int gpu_r1b_adam_step_sr(ann_real *d_p, void *d_p_bf16, ann_real *d_g,
	ann_real *d_m, ann_real *d_v, int n, double lr, double beta1,
	double beta2, double eps, int t, double grad_scale, unsigned seed,
	int base)
{
	(void)d_p;
	(void)d_p_bf16;
	(void)d_g;
	(void)d_m;
	(void)d_v;
	(void)n;
	(void)lr;
	(void)beta1;
	(void)beta2;
	(void)eps;
	(void)t;
	(void)grad_scale;
	(void)seed;
	(void)base;
	return -1;
}

size_t gpu_r1b_muon_ws_bytes(int max_rc, int max_s)
{
	(void)max_rc;
	(void)max_s;
	return 0;
}

int gpu_r1b_muon_step(ann_real *d_w, void *d_w_bf16, ann_real *d_g,
	ann_real *d_m, int rows, int cols, double lr, double mu,
	double grad_scale, int bf16_master, unsigned seed, int t, int base,
	void *ws, int max_rc, int max_s)
{
	(void)d_w;
	(void)d_w_bf16;
	(void)d_g;
	(void)d_m;
	(void)rows;
	(void)cols;
	(void)lr;
	(void)mu;
	(void)grad_scale;
	(void)bf16_master;
	(void)seed;
	(void)t;
	(void)base;
	(void)ws;
	(void)max_rc;
	(void)max_s;
	return -1;
}
