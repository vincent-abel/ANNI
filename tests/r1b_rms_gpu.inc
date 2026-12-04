/* run1b seam: GPU tests of worker rms (included by test_gpu.c). */

static double rms_g_rand(unsigned *s)
{
	*s = *s * 1103515245u + 12345u;
	return (double)((*s >> 8) & 0xffffu) / 32768.0 - 1.0;
}

static void rms_g_set_arch(int rmsnorm)
{
	lm_arch a = {0, 0, 0, 0, 0, 100000.0f};

	a.rmsnorm = rmsnorm;
	lm_arch_force(&a);
}

/*
** Reference RMSNorm in double on T x d row-major arrays: y, and for the
** upstream gradient w, dx and dgamma (dgamma accumulated).
*/
static void rms_g_ref(const float *x, const float *gamma, const float *w,
	int rows, int d, double *y, double *dx, double *dgamma)
{
	int t;
	int j;

	for (t = 0; t < rows; t++) {
		const float *xr = x + (size_t)t * d;
		double ss = 0.0;
		double inv;
		double s = 0.0;

		for (j = 0; j < d; j++)
			ss += (double)xr[j] * xr[j];
		inv = 1.0 / sqrt(ss / d + 1e-5);
		for (j = 0; j < d; j++) {
			double h = xr[j] * inv;

			y[(size_t)t * d + j] = gamma[j] * h;
			s += (double)w[(size_t)t * d + j] * gamma[j] * h;
			dgamma[j] += (double)w[(size_t)t * d + j] * h;
		}
		s /= d;
		for (j = 0; j < d; j++)
			dx[(size_t)t * d + j] = ((double)w[(size_t)t * d + j]
			    * gamma[j] - xr[j] * inv * s) * inv;
	}
}

static double rms_g_maxdiff(const float *a, const double *b, size_t n)
{
	double m = 0.0;
	size_t i;

	for (i = 0; i < n; i++)
		if (fabs(a[i] - b[i]) > m)
			m = fabs(a[i] - b[i]);
	return m;
}

/*
** The layernorm entry points in RMS mode on the device (FP32, eager) against
** the double formula: forward_into + backward_add / backward recomputing
** x_hat from the input, and forward_cache + backward from the stored x_hat.
*/
static void rms_gpu_entry_points(void)
{
	const int R = B * T;
	const int d = LM_D_MODEL;
	size_t n = (size_t)R * d;
	layernorm *ln;
	ln_cache *c;
	mat *x;
	mat *y;
	mat *w;
	mat *dx;
	mat *acc;
	mat *tmp;
	float *acc0;
	double *ry;
	double *rdx;
	double *rdg;
	unsigned s = 21u;
	double e_y;
	double e_dx;
	double e_acc = 0.0;
	double e_dg = 0.0;
	size_t i;
	int j;

	gpu_set_compute_prec(GPU_PREC_FP32);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	rms_g_set_arch(1);
	ln = layernorm_create();
	assert(ln && ln->rms);
	for (j = 0; j < d; j++)
		ln->gamma->data[j] = (float)(1.0 + 0.5 * rms_g_rand(&s));
	x = mat_create(R, d);
	y = mat_create(R, d);
	w = mat_create(R, d);
	dx = mat_create(R, d);
	acc = mat_create(R, d);
	tmp = mat_create(R, d);
	c = ln_cache_create(R);
	acc0 = malloc(n * sizeof(float));
	ry = malloc(n * sizeof(double));
	rdx = malloc(n * sizeof(double));
	rdg = calloc((size_t)d, sizeof(double));
	assert(x && y && w && dx && acc && tmp && c && acc0 && ry && rdx && rdg);
	for (i = 0; i < n; i++) {
		x->data[i] = (float)(0.4 + 2.0 * rms_g_rand(&s));
		w->data[i] = (float)rms_g_rand(&s);
		acc0[i] = (float)rms_g_rand(&s);
		acc->data[i] = acc0[i];
	}
	rms_g_ref(x->data, ln->gamma->data, w->data, R, d, ry, rdx, rdg);

	/* Path 1: x_hat recomputed from the input (the training path). */
	layernorm_zero_grad(ln);
	assert(layernorm_forward_into(y, x, ln, c) == 0);
	assert(mat_ensure_host(y) == 0);
	e_y = rms_g_maxdiff(y->data, ry, n);
	assert(mat_to_device(acc) == 0);
	assert(layernorm_backward_add(acc, w, ln, c, tmp) == 0);
	assert(mat_ensure_host(acc) == 0);
	for (i = 0; i < n; i++)
		if (fabs(acc->data[i] - acc0[i] - rdx[i]) > e_acc)
			e_acc = fabs(acc->data[i] - acc0[i] - rdx[i]);
	assert(layernorm_backward(dx, w, ln, c) == 0);
	assert(mat_ensure_host(dx) == 0);
	e_dx = rms_g_maxdiff(dx->data, rdx, n);
	for (j = 0; j < d; j++) {
		double e = fabs(ln->dgamma->data[j] - 2.0 * rdg[j]);

		if (e > e_dg)
			e_dg = e;
		assert(ln->dbeta->data[j] == 0.0f);
		assert(ln->beta->data[j] == 0.0f);
	}
	printf("  rms gpu (recompute): y %.2e, dx+= %.2e, dx %.2e, dgamma %.2e\n",
	    e_y, e_acc, e_dx, e_dg);
	assert(e_y < 1e-5 && e_acc < 1e-5 && e_dx < 1e-5);
	assert(e_dg < 1e-3);

	/* Path 2: in place, x_hat stored. */
	layernorm_zero_grad(ln);
	for (i = 0; i < n; i++)
		y->data[i] = x->data[i];
	mat_host_dirty(y);
	assert(layernorm_forward_cache(y, ln, c) == 0);
	assert(mat_ensure_host(y) == 0);
	e_y = rms_g_maxdiff(y->data, ry, n);
	assert(layernorm_backward(dx, w, ln, c) == 0);
	assert(mat_ensure_host(dx) == 0);
	e_dx = rms_g_maxdiff(dx->data, rdx, n);
	e_dg = 0.0;
	for (j = 0; j < d; j++) {
		if (fabs(ln->dgamma->data[j] - rdg[j]) > e_dg)
			e_dg = fabs(ln->dgamma->data[j] - rdg[j]);
		assert(ln->dbeta->data[j] == 0.0f);
	}
	printf("  rms gpu (stored x_hat): y %.2e, dx %.2e, dgamma %.2e\n",
	    e_y, e_dx, e_dg);
	assert(e_y < 1e-5 && e_dx < 1e-5 && e_dg < 1e-3);

	ln_cache_free(&c);
	mat_free(&x);
	mat_free(&y);
	mat_free(&w);
	mat_free(&dx);
	mat_free(&acc);
	mat_free(&tmp);
	free(acc0);
	free(ry);
	free(rdx);
	free(rdg);
	layernorm_free(&ln);
	rms_g_set_arch(0);
}

/*
** The block-per-row kernels (d not a multiple of 4, so not the warp ones)
** and gpu_rms_xhat, called directly.
*/
#define RMS_GD	63
#define RMS_GT	100
static void rms_gpu_generic_kernels(void)
{
	static float gamma[RMS_GD];
	static float dgamma[RMS_GD];
	static float inv[RMS_GT];
	size_t n = (size_t)RMS_GT * RMS_GD;
	float *x;
	float *y;
	float *xh;
	float *xh2;
	mat *dxm;
	mat *dym;
	double *ry;
	double *rdx;
	double rdg[RMS_GD];
	unsigned s = 31u;
	double e_y;
	double e_dx;
	double e_dg = 0.0;
	size_t i;
	int j;

	gpu_set_compute_prec(GPU_PREC_FP32);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	x = malloc(n * sizeof(float));
	y = malloc(n * sizeof(float));
	xh = malloc(n * sizeof(float));
	xh2 = malloc(n * sizeof(float));
	ry = malloc(n * sizeof(double));
	rdx = malloc(n * sizeof(double));
	dxm = mat_create(RMS_GT, RMS_GD);
	dym = mat_create(RMS_GT, RMS_GD);
	assert(x && y && xh && xh2 && ry && rdx && dxm && dym);
	for (j = 0; j < RMS_GD; j++) {
		gamma[j] = (float)(1.0 + 0.5 * rms_g_rand(&s));
		dgamma[j] = 0.0f;
		rdg[j] = 0.0;
	}
	for (i = 0; i < n; i++) {
		x[i] = (float)(-0.3 + 1.5 * rms_g_rand(&s));
		dym->data[i] = (float)rms_g_rand(&s);
	}
	rms_g_ref(x, gamma, dym->data, RMS_GT, RMS_GD, ry, rdx, rdg);
	assert(gpu_rms_forward(y, x, gamma, xh, inv, RMS_GT, RMS_GD, 1e-5) == 0);
	e_y = rms_g_maxdiff(y, ry, n);
	assert(gpu_rms_xhat(xh2, x, inv, RMS_GT, RMS_GD) == 0);
	for (i = 0; i < n; i++)
		assert(xh2[i] == xh[i]);
	assert(gpu_rms_backward(dxm, dym, gamma, xh, inv, RMS_GT, RMS_GD,
	    dgamma) == 0);
	assert(mat_ensure_host(dxm) == 0);
	e_dx = rms_g_maxdiff(dxm->data, rdx, n);
	for (j = 0; j < RMS_GD; j++)
		if (fabs(dgamma[j] - rdg[j]) > e_dg)
			e_dg = fabs(dgamma[j] - rdg[j]);
	printf("  rms gpu (generic, d=%d): y %.2e, dx %.2e, dgamma %.2e\n",
	    RMS_GD, e_y, e_dx, e_dg);
	assert(e_y < 1e-5 && e_dx < 1e-5 && e_dg < 1e-4);
	/* x_in recompute only exists in the warp kernel: d=63 must decline. */
	assert(gpu_rms_backward_x(dxm, dym, gamma, x, inv, RMS_GT, RMS_GD,
	    dgamma, 0) == -1);
	free(x);
	free(y);
	free(xh);
	free(xh2);
	free(ry);
	free(rdx);
	mat_free(&dxm);
	mat_free(&dym);
}

/* After packed training, every beta and dbeta of the RMS model is still 0. */
static void rms_gpu_packed_betas(int prec)
{
	rig r;
	double ce;
	double gsum = 0.0;
	int i;
	int j;

	rig_open(&r, prec);
	lm_adam_zero_grad(r.m);
	vec_zero(r.m->db_head);
	ce = microbatch(&r, 4321u, 1);
	assert(ce > 0.0 && ce < 20.0);
	for (i = 0; i < r.m->tr->n_blocks; i++) {
		tblock *b = &r.m->tr->blocks[i];

		assert(b->ln1->rms && b->ln2->rms);
		for (j = 0; j < LM_D_MODEL; j++) {
			assert(b->ln1->dbeta->data[j] == 0.0f);
			assert(b->ln2->dbeta->data[j] == 0.0f);
			gsum += fabs(b->ln1->dgamma->data[j])
			    + fabs(b->ln2->dgamma->data[j]);
		}
	}
	assert(gsum > 0.0);
	lm_adam_step_scaled(r.opt, 1e-3, 1.0 / (double)(B * (T - 1)));
	lm_weights_ensure_host(r.m);
	for (i = 0; i < r.m->tr->n_blocks; i++)
		for (j = 0; j < LM_D_MODEL; j++) {
			assert(r.m->tr->blocks[i].ln1->beta->data[j] == 0.0f);
			assert(r.m->tr->blocks[i].ln2->beta->data[j] == 0.0f);
		}
	printf("  rms packed %s: ce %.4f, sum |dgamma| %.3e, betas 0\n",
	    prec == GPU_PREC_BF16 ? "bf16" : "fp32", ce, gsum);
	rig_close(&r);
}

static void test_r1b_rms_gpu(void)
{
	printf("r1b rmsnorm\n");
	rms_gpu_entry_points();
	rms_gpu_generic_kernels();
	/*
	** The packed training path with an RMSNorm model: the checks above
	** that compare the packed run with lm_nll, FP32, CUDA-graph replays and
	** a repeated run, then the betas.
	*/
	rms_g_set_arch(1);
	test_probe_packed();
	check_tracks_fp32("rms-bf16", GPU_PREC_BF16, 2e-3, 0.2, 0.1);
	check_tracks_fp32("rms-fp8", PREC_FP8, 3e-2, 0.6, 0.3);
	check_graphs_match("rms-bf16", GPU_PREC_BF16, 2e-5, 1e-6);
	check_graphs_match("rms-fp32", GPU_PREC_FP32, 2e-5, 1e-6);
	rms_gpu_packed_betas(GPU_PREC_FP32);
	rms_gpu_packed_betas(GPU_PREC_BF16);
	rms_g_set_arch(0);
}
