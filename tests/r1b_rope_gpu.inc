/*
** run1b seam: GPU tests of worker rope (included by test_gpu.c).
**
** RoPE + QK-norm on the packed GPU attention against the single-sequence
** path with host RoPE (FP32 GEMMs, host softmax), in FP32 and BF16, with
** and without attn_set_flash (BF16 + flash is the FA2 path on the BF16 qkv
** rows and the merged dQ|dK|dV backward). Then the small LM with the RoPE
** recipe: BF16 tracks FP32, and CUDA-graph replay matches the plain run.
*/
#define R1B_RB	2
#define R1B_RT	64	/* multiple of 64: the FA2 path */

static void r1b_rope_gpu_recipe(int on)
{
	lm_arch a = {0, 0, 0, 0, 0, 100000.0f};

	a.rope = on;
	a.qk_norm = on;
	lm_arch_force(&a);
}

static void r1b_rope_gpu_fill(mat *m, double s)
{
	int i;

	assert(mat_ensure_host(m) == 0);
	for (i = 0; i < m->rows * m->cols; i++)
		m->data[i] = (ann_real)(((double)rand() / RAND_MAX * 2.0 - 1.0) * s);
	mat_host_dirty(m);
}

static double r1b_rope_gpu_rel(const float *ref, mat *m, int n)
{
	double num = 0.0;
	double den = 0.0;
	int i;

	assert(mat_pull_host(m) == 0);
	for (i = 0; i < n; i++) {
		double d = (double)ref[i] - m->data[i];

		num += d * d;
		den += (double)ref[i] * ref[i];
	}
	return sqrt(num / (den + 1e-30));
}

static float *r1b_rope_gpu_snap(mat *m)
{
	size_t n = (size_t)m->rows * m->cols;
	float *s = malloc(n * sizeof(float));

	assert(s && mat_pull_host(m) == 0);
	memcpy(s, m->data, n * sizeof(float));
	return s;
}

static void r1b_rope_gpu_packed(void)
{
	const int n = R1B_RB * R1B_RT;
	const int D = LM_D_MODEL;
	attn *a;
	attn_cache *c;
	mat *x;
	mat *dout;
	mat *xs;
	mat *ds;
	mat *os;
	mat *dxs;
	float *ref_out;
	float *ref_dx;
	float *ref_dw[4];
	mat **dw[4];
	int cfg;
	int b;
	int i;

	r1b_rope_gpu_recipe(1);
	srand(4321);
	a = attn_create();
	assert(a && a->rope && a->qk_norm);
	r1b_rope_gpu_fill(a->wq, 0.3);
	r1b_rope_gpu_fill(a->wk, 0.3);
	r1b_rope_gpu_fill(a->wv, 0.2);
	r1b_rope_gpu_fill(a->wo, 0.2);
	dw[0] = &a->dwq;
	dw[1] = &a->dwk;
	dw[2] = &a->dwv;
	dw[3] = &a->dwo;
	x = mat_create(n, D);
	dout = mat_create(n, D);
	xs = mat_create(R1B_RT, D);
	ds = mat_create(R1B_RT, D);
	os = mat_create(R1B_RT, D);
	dxs = mat_create(R1B_RT, D);
	ref_out = malloc((size_t)n * D * sizeof(float));
	ref_dx = malloc((size_t)n * D * sizeof(float));
	assert(x && dout && xs && ds && os && dxs && ref_out && ref_dx);
	r1b_rope_gpu_fill(x, 1.0);
	r1b_rope_gpu_fill(dout, 1.0);
	/* Reference: one sequence at a time, host RoPE / QK-norm and softmax. */
	gpu_set_fp8(0);
	gpu_set_compute_prec(GPU_PREC_FP32);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	attn_zero_grad(a);
	c = attn_cache_create(R1B_RT, a->n_heads, a->d_head);
	assert(c);
	for (b = 0; b < R1B_RB; b++) {
		memcpy(xs->data, x->data + (size_t)b * R1B_RT * D,
		    (size_t)R1B_RT * D * sizeof(float));
		memcpy(ds->data, dout->data + (size_t)b * R1B_RT * D,
		    (size_t)R1B_RT * D * sizeof(float));
		mat_host_dirty(xs);
		mat_host_dirty(ds);
		assert(attn_mha_forward_cache(os, a, xs, 1, c) == 0);
		assert(attn_mha_backward(dxs, ds, a, c) == 0);
		assert(mat_pull_host(os) == 0 && mat_pull_host(dxs) == 0);
		memcpy(ref_out + (size_t)b * R1B_RT * D, os->data,
		    (size_t)R1B_RT * D * sizeof(float));
		memcpy(ref_dx + (size_t)b * R1B_RT * D, dxs->data,
		    (size_t)R1B_RT * D * sizeof(float));
	}
	attn_cache_free(&c);
	for (i = 0; i < 4; i++)
		ref_dw[i] = r1b_rope_gpu_snap(*dw[i]);
	/* cfg bit 0: BF16 (else FP32), bit 1: attn_set_flash(1). */
	for (cfg = 0; cfg < 4; cfg++) {
		const int bf16 = cfg & 1;
		const int flash = (cfg >> 1) & 1;
		const double tol = bf16 ? 3e-2 : 1e-4;
		attn_pcache *pc;
		mat *out = mat_create(n, D);
		mat *dx = mat_create(n, D);
		double e[6];
		int fused;

		assert(out && dx);
		gpu_set_compute_prec(bf16 ? GPU_PREC_BF16 : GPU_PREC_FP32);
		attn_set_flash(flash);
		gpu_set_sync_mode(GPU_SYNC_BATCH);
		pc = attn_pcache_create(R1B_RB, R1B_RT, a->n_heads, a->d_head);
		assert(pc);
		attn_zero_grad(a);
		assert(attn_mha_forward_packed(out, a, x, pc) == 0);
		assert(attn_mha_backward_packed(dx, dout, a, pc) == 0);
		gpu_device_sync();
		gpu_grad_twins_clear();
		fused = pc->fused;
		e[0] = r1b_rope_gpu_rel(ref_out, out, n * D);
		e[1] = r1b_rope_gpu_rel(ref_dx, dx, n * D);
		for (i = 0; i < 4; i++)
			e[2 + i] = r1b_rope_gpu_rel(ref_dw[i], *dw[i], D * D);
		printf("  %s flash %d (attn path %d): rel err out %.2e dx %.2e "
		    "dWq %.2e dWk %.2e dWv %.2e dWo %.2e\n", bf16 ? "bf16" : "fp32",
		    flash, fused, e[0], e[1], e[2], e[3], e[4], e[5]);
		if (bf16 && flash)
			assert(fused == 5);	/* FA2 on the rotated BF16 rows */
		assert(fused != 0);
		for (i = 0; i < 6; i++)
			assert(e[i] < tol);
		gpu_set_sync_mode(GPU_SYNC_EAGER);
		attn_pcache_free(&pc);
		mat_free(&out);
		mat_free(&dx);
	}
	for (i = 0; i < 4; i++)
		free(ref_dw[i]);
	free(ref_out);
	free(ref_dx);
	mat_free(&x);
	mat_free(&dout);
	mat_free(&xs);
	mat_free(&ds);
	mat_free(&os);
	mat_free(&dxs);
	attn_free(&a);
	gpu_set_compute_prec(GPU_PREC_FP32);
	attn_set_flash(g_flash);
	r1b_rope_gpu_recipe(0);
}

static void test_r1b_rope_gpu(void)
{
	printf("rope + qk-norm: packed GPU attention vs single-sequence host rope\n");
	r1b_rope_gpu_packed();
	/*
	** The LM checks use SwiGLU with rope: without sinusoids, the ReLU FFN
	** of a fresh model flips its mask under BF16 rounding often enough to
	** move the gradients by ~7% (measured), which the run never uses.
	*/
	{
		lm_arch a = { 0, 1, 1, 1, 0, 100000.0f };

		lm_arch_force(&a);
	}
	printf("rope + qk-norm + swiglu LM: bf16 vs fp32\n");
	check_tracks_fp32("bf16-rope", GPU_PREC_BF16, 2e-3, 0.2, 0.1);
	printf("rope + qk-norm + swiglu LM: cuda graphs vs plain run\n");
	check_graphs_match("bf16-rope", GPU_PREC_BF16, 2e-5, 1e-6);
	r1b_rope_gpu_recipe(0);
}
