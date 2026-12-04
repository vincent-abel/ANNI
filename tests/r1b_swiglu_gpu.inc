/* run1b seam: GPU tests of worker swiglu (included by test_gpu.c). */

/*
** Host double reference of one SwiGLU FFN step: y = FFN(x) + res and the
** gradients of sum(y * r) (dW1, db1, dW2, dx).
*/
static void r1b_swg_reference(const ffn *f, const mat *x, const mat *res,
	const mat *r, double *y, double *dw1, double *db1, double *dw2,
	double *dx)
{
	const int D = LM_D_MODEL;
	const int F = LM_D_FF;
	const int n = x->rows;
	double *g;
	double *u;
	double *h;
	double *dp;
	int t;
	int i;
	int j;

	g = malloc((size_t)F * sizeof(double));
	u = malloc((size_t)F * sizeof(double));
	h = malloc((size_t)F * sizeof(double));
	dp = malloc((size_t)2 * F * sizeof(double));
	assert(g && u && h && dp);
	memset(dw1, 0, (size_t)D * 2 * F * sizeof(double));
	memset(db1, 0, (size_t)2 * F * sizeof(double));
	memset(dw2, 0, (size_t)F * D * sizeof(double));
	for (t = 0; t < n; t++) {
		const ann_real *xr = x->data + (size_t)t * D;
		const ann_real *rr = r->data + (size_t)t * D;

		for (j = 0; j < F; j++) {
			g[j] = f->b1->data[j];
			u[j] = f->b1->data[F + j];
			for (i = 0; i < D; i++) {
				g[j] += (double)xr[i] * f->w1->data[i * 2 * F + j];
				u[j] += (double)xr[i]
				    * f->w1->data[i * 2 * F + F + j];
			}
			h[j] = g[j] / (1.0 + exp(-g[j])) * u[j];
		}
		for (i = 0; i < D; i++) {
			double s = f->b2->data[i] + res->data[(size_t)t * D + i];

			for (j = 0; j < F; j++)
				s += h[j] * f->w2->data[j * D + i];
			y[(size_t)t * D + i] = s;
		}
		for (j = 0; j < F; j++) {
			double dh = 0.0;
			double sg = 1.0 / (1.0 + exp(-g[j]));

			for (i = 0; i < D; i++) {
				dh += rr[i] * (double)f->w2->data[j * D + i];
				dw2[j * D + i] += h[j] * rr[i];
			}
			dp[j] = dh * u[j] * sg * (1.0 + g[j] * (1.0 - sg));
			dp[F + j] = dh * g[j] * sg;
		}
		for (j = 0; j < 2 * F; j++) {
			db1[j] += dp[j];
			for (i = 0; i < D; i++)
				dw1[i * 2 * F + j] += (double)xr[i] * dp[j];
		}
		for (i = 0; i < D; i++) {
			double s = 0.0;

			for (j = 0; j < 2 * F; j++)
				s += dp[j] * f->w1->data[i * 2 * F + j];
			dx[(size_t)t * D + i] = s;
		}
	}
	free(g);
	free(u);
	free(h);
	free(dp);
}

/* max |a - ref| / max |ref| */
static double r1b_swg_rel(const ann_real *a, const double *ref, size_t n)
{
	double d = 0.0;
	double m = 1e-30;
	size_t i;

	for (i = 0; i < n; i++) {
		if (fabs(a[i] - ref[i]) > d)
			d = fabs(a[i] - ref[i]);
		if (fabs(ref[i]) > m)
			m = fabs(ref[i]);
	}
	return d / m;
}

/*
** Packed-shaped rows (B x T) through ffn_forward_cache_res and
** ffn_backward on the device, against the host double reference, in FP32
** and BF16. The launch counter proves the SwiGLU kernels ran.
*/
static void r1b_swg_module(int prec, double tol)
{
	const int D = LM_D_MODEL;
	const int F = LM_D_FF;
	const int n = B * T;
	ffn *f;
	ffn_cache *c;
	mat *x;
	mat *res;
	mat *r;
	mat *out;
	mat *dx;
	double *y;
	double *dw1;
	double *db1;
	double *dw2;
	double *gx;
	double e[5];
	long l0;
	int i;

	srand(4321);
	f = ffn_create();
	assert(f && f->swiglu && f->w1->cols == 2 * F);
	/* Wider than the init so the gate is not in its linear range. */
	for (i = 0; i < D * 2 * F; i++)
		f->w1->data[i] = (ann_real)(((double)rand() / RAND_MAX - 0.5) * 0.6);
	for (i = 0; i < 2 * F; i++)
		f->b1->data[i] = (ann_real)(((double)rand() / RAND_MAX - 0.5) * 0.5);
	for (i = 0; i < F * D; i++)
		f->w2->data[i] = (ann_real)(((double)rand() / RAND_MAX - 0.5) * 0.2);
	for (i = 0; i < D; i++)
		f->b2->data[i] = (ann_real)(((double)rand() / RAND_MAX - 0.5) * 0.2);
	mat_host_dirty(f->w1);
	mat_host_dirty(f->w2);
	gpu_half_wt_invalidate(NULL);
	c = ffn_cache_create(n);
	x = mat_create(n, D);
	res = mat_create(n, D);
	r = mat_create(n, D);
	out = mat_create(n, D);
	dx = mat_create(n, D);
	y = malloc((size_t)n * D * sizeof(double));
	gx = malloc((size_t)n * D * sizeof(double));
	dw1 = malloc((size_t)D * 2 * F * sizeof(double));
	db1 = malloc((size_t)2 * F * sizeof(double));
	dw2 = malloc((size_t)F * D * sizeof(double));
	assert(c && x && res && r && out && dx && y && gx && dw1 && db1 && dw2);
	for (i = 0; i < n * D; i++) {
		x->data[i] = (ann_real)((double)rand() / RAND_MAX * 2.0 - 1.0);
		res->data[i] = (ann_real)((double)rand() / RAND_MAX * 2.0 - 1.0);
		r->data[i] = (ann_real)((double)rand() / RAND_MAX * 2.0 - 1.0);
	}
	r1b_swg_reference(f, x, res, r, y, dw1, db1, dw2, gx);
	/* Device-resident inputs, as the packed block hands them over. */
	mat_try_pin(x);
	mat_try_pin(res);
	mat_try_pin(r);
	assert(mat_sync_device(x) == 0 && mat_sync_device(res) == 0
	    && mat_sync_device(r) == 0);
	gpu_set_fp8(0);
	gpu_set_compute_prec(prec);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	ffn_zero_grad(f);
	l0 = gpu_swiglu_launches();
	assert(ffn_forward_cache_res(out, x, f, c, res) == 0);
	assert(ffn_backward(dx, r, f, c) == 0);
	gpu_device_sync();
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	assert(gpu_swiglu_launches() - l0 == 2);
	/* Batch BF16 SwiGLU leaves hidden as BF16-only (W2 reads the twin). */
	if (prec == GPU_PREC_BF16)
		assert(gpu_act_bf16_only(c->hidden));
	assert(mat_pull_host(out) == 0 && mat_pull_host(dx) == 0
	    && mat_pull_host(f->dw1) == 0 && mat_pull_host(f->dw2) == 0);
	e[0] = r1b_swg_rel(out->data, y, (size_t)n * D);
	e[1] = r1b_swg_rel(f->dw1->data, dw1, (size_t)D * 2 * F);
	e[2] = r1b_swg_rel(f->db1->data, db1, (size_t)2 * F);
	e[3] = r1b_swg_rel(f->dw2->data, dw2, (size_t)F * D);
	e[4] = r1b_swg_rel(dx->data, gx, (size_t)n * D);
	printf("  swiglu %s, %d rows: rel max diff y %.2e dw1 %.2e db1 %.2e "
	    "dw2 %.2e dx %.2e\n", prec == GPU_PREC_BF16 ? "bf16" : "fp32", n,
	    e[0], e[1], e[2], e[3], e[4]);
	for (i = 0; i < 5; i++)
		assert(e[i] < tol);
	free(y);
	free(gx);
	free(dw1);
	free(db1);
	free(dw2);
	mat_free(&x);
	mat_free(&res);
	mat_free(&r);
	mat_free(&out);
	mat_free(&dx);
	ffn_cache_free(&c);
	gpu_set_compute_prec(GPU_PREC_FP32);
	ffn_free(&f);
}

static void test_r1b_swiglu_gpu(void)
{
	lm_arch legacy = {0, 0, 0, 0, 0, 100000.0f};
	lm_arch sw = {0, 1, 0, 0, 0, 100000.0f};

	printf("swiglu FFN (packed rows) vs host double reference\n");
	lm_arch_force(&sw);
	r1b_swg_module(GPU_PREC_FP32, 1e-3);
	r1b_swg_module(GPU_PREC_BF16, 3e-2);
	/* The whole packed model with SwiGLU blocks: BF16, FP8, CUDA graphs. */
	printf("swiglu LM: bf16 vs fp32\n");
	check_tracks_fp32("swiglu-bf16", GPU_PREC_BF16, 2e-3, 0.2, 0.1);
	printf("swiglu LM: fp8 vs fp32\n");
	check_tracks_fp32("swiglu-fp8", PREC_FP8, 3e-2, 0.6, 0.3);
	printf("swiglu LM: cuda graphs vs plain run\n");
	check_graphs_match("swiglu-bf16", GPU_PREC_BF16, 2e-5, 1e-6);
	lm_arch_force(&legacy);
}
