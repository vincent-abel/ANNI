/* run1b seam: GPU tests of worker lm (included by test_gpu.c). */

#define R1B_ZC		0.02
#define R1B_MB		3	/* microbatches: plain, captured, replayed */
#define R1B_NV		5	/* dw_head, db_head, ln_f dgamma / dbeta, last db2 */

static void r1b_gpu_arch(int final_norm, int rope)
{
	lm_arch a = { 0, 0, 0, 0, 0, 100000.0f };

	a.final_norm = final_norm;
	a.rope = rope;
	lm_arch_force(&a);
}

typedef struct {
	double	ce[R1B_MB];
	double	z[R1B_MB];
	float	*g[R1B_NV];
	int	n[R1B_NV];
} r1b_run;

/*
** R1B_MB packed microbatches (final norm + z-loss) of the same rig without
** an optimizer step, so with graphs on the second is captured and the third
** replayed. Gradients are the sums over the microbatches.
*/
static void r1b_gpu_pass(int prec, int graphs, r1b_run *out)
{
	static int ids[B * T];
	rig r;
	float *src[R1B_NV];
	int a;
	int i;

	rig_open(&r, prec);
	assert(r.m->ln_f);
	lm_set_z_loss(R1B_ZC);
	lm_graph_enable(graphs);
	lm_adam_zero_grad(r.m);
	vec_zero(r.m->db_head);
	for (a = 0; a < R1B_MB; a++) {
		out->ce[a] = -1.0;
		fill_ids(ids, 9100u + 7u * a);
		assert(lm_graph_step(r.m, r.c, r.dh, ids, B, T, &out->ce[a])
		    == 0);
		out->z[a] = lm_z_loss_last();
		/* -1 = no z-loss CE ran: the comparison below would be empty. */
		assert(out->z[a] > 0.0);
	}
	gpu_device_sync();
	assert(mat_pull_host(r.m->dw_head) == 0);
	src[0] = r.m->dw_head->data;
	out->n[0] = r.m->dw_head->rows * r.m->dw_head->cols;
	src[1] = r.m->db_head->data;
	out->n[1] = r.m->db_head->n;
	src[2] = r.m->ln_f->dgamma->data;
	out->n[2] = LM_D_MODEL;
	src[3] = r.m->ln_f->dbeta->data;
	out->n[3] = LM_D_MODEL;
	src[4] = r.m->tr->blocks[r.m->tr->n_blocks - 1].ffn->db2->data;
	out->n[4] = LM_D_MODEL;
	for (i = 0; i < R1B_NV; i++) {
		out->g[i] = malloc((size_t)out->n[i] * sizeof(float));
		assert(out->g[i]);
		memcpy(out->g[i], src[i], (size_t)out->n[i] * sizeof(float));
	}
	if (graphs) {
		printf("  r1b lm: graph replays %ld\n", lm_graph_replays());
		/* A failed capture falls back to plain runs: catch it here. */
		assert(lm_graph_replays() == R1B_MB - 1);
	}
	lm_graph_enable(0);
	lm_set_z_loss(0.0);
	rig_close(&r);
}

/* Worst loss gap and gradient relative error; frees b. */
static void r1b_gpu_diff(const char *tag, const r1b_run *a, r1b_run *b,
	double loss_tol, double grad_tol)
{
	double lw = 0.0;
	double gw = 0.0;
	int i;

	for (i = 0; i < R1B_MB; i++) {
		if (fabs(a->ce[i] - b->ce[i]) > lw)
			lw = fabs(a->ce[i] - b->ce[i]);
		if (fabs(a->z[i] - b->z[i]) > lw)
			lw = fabs(a->z[i] - b->z[i]);
	}
	for (i = 0; i < R1B_NV; i++) {
		double d = max_rel_diff(a->g[i], b->g[i], a->n[i]);

		if (d > gw)
			gw = d;
		free(b->g[i]);
	}
	printf("  r1b lm %s: worst loss gap %.2e, grad rel err %.2e\n", tag, lw,
	    gw);
	assert(lw <= loss_tol);
	assert(gw <= grad_tol);
}

/*
** Device head loss against host math: one FP32 packed microbatch, then the
** post-norm hidden rows (zero mean, unit variance: gamma 1, beta 0 at
** create), the plain CE, the z term and db_head recomputed in double from
** the device's hidden and head weights.
*/
static void r1b_gpu_vs_host(void)
{
	static int ids[B * T];
	static double db_ref[1024];
	static double lg[1024];
	rig r;
	double ce;
	double z;
	double ce_ref;
	double z_ref;
	double norm_err;
	double num;
	double den;
	int V;
	int b;
	int t;
	int j;
	int v;

	rig_open(&r, GPU_PREC_FP32);
	V = r.m->vocab_size;
	assert(V <= 1024);
	lm_set_z_loss(R1B_ZC);
	lm_adam_zero_grad(r.m);
	vec_zero(r.m->db_head);
	fill_ids(ids, 4711u);
	ce = -1.0;
	assert(lm_forward_cache_packed(r.m, ids, B, T, r.c) == 0);
	assert(lm_loss_backward_packed(r.m, r.c, ids, B, T, r.dh, &ce) == 0);
	assert(lm_backward_packed(r.m, r.dh, r.c) == 0);
	z = lm_z_loss_last();
	gpu_device_sync();
	assert(mat_pull_host(r.c->hidden) == 0);
	lm_weights_ensure_host(r.m);
	norm_err = 0.0;
	ce_ref = 0.0;
	z_ref = 0.0;
	for (v = 0; v < V; v++)
		db_ref[v] = 0.0;
	for (b = 0; b < B; b++)
		for (t = 0; t < T; t++) {
			const float *h = &r.c->hidden->data[(size_t)(b * T + t)
			    * LM_D_MODEL];
			double mu = 0.0;
			double var = 0.0;
			double m;
			double s;
			double lse;
			int tg;

			for (j = 0; j < LM_D_MODEL; j++)
				mu += h[j];
			mu /= LM_D_MODEL;
			for (j = 0; j < LM_D_MODEL; j++)
				var += (h[j] - mu) * (h[j] - mu);
			var /= LM_D_MODEL;
			if (fabs(mu) > norm_err)
				norm_err = fabs(mu);
			if (fabs(var - 1.0) > norm_err)
				norm_err = fabs(var - 1.0);
			if (t == T - 1)
				continue;
			tg = ids[b * T + t + 1];
			m = -1e300;
			for (v = 0; v < V; v++) {
				lg[v] = r.m->b_head->data[v];
				for (j = 0; j < LM_D_MODEL; j++)
					lg[v] += (double)h[j]
					    * r.m->w_head->data[j * V + v];
				if (lg[v] > m)
					m = lg[v];
			}
			s = 0.0;
			for (v = 0; v < V; v++)
				s += exp(lg[v] - m);
			lse = m + log(s);
			ce_ref += lse - lg[tg];
			z_ref += R1B_ZC * lse * lse;
			for (v = 0; v < V; v++)
				db_ref[v] += exp(lg[v] - lse)
				    * (1.0 + 2.0 * R1B_ZC * lse)
				    - (v == tg ? 1.0 : 0.0);
		}
	ce_ref /= (double)(B * (T - 1));
	z_ref /= (double)(B * (T - 1));
	num = 0.0;
	den = 0.0;
	for (v = 0; v < V; v++) {
		double d = r.m->db_head->data[v] - db_ref[v];

		num += d * d;
		den += db_ref[v] * db_ref[v];
	}
	printf("  r1b lm gpu vs host: norm err %.2e, CE %.6f / %.6f, z %.6f / "
	    "%.6f, db_head rel err %.2e\n", norm_err, ce, ce_ref, z, z_ref,
	    sqrt(num / (den + 1e-30)));
	assert(norm_err < 1e-3);
	assert(fabs(ce - ce_ref) < 1e-4 * (1.0 + ce_ref));
	assert(z > 0.0 && fabs(z - z_ref) < 1e-4 * (1.0 + z_ref));
	assert(sqrt(num / (den + 1e-30)) < 1e-3);
	lm_set_z_loss(0.0);
	rig_close(&r);
}

/* RoPE on: the packed device path adds no sinusoids (see r1b_lm.inc). */
static double r1b_gpu_row_spread(int rope)
{
	static int ids[B * T];
	rig r;
	double d;
	int i;
	int t;
	int j;

	r1b_gpu_arch(0, rope);
	rig_open(&r, GPU_PREC_FP32);
	lm_weights_ensure_host(r.m);
	for (i = 0; i < r.m->tr->n_blocks; i++) {
		tblock *bl = &r.m->tr->blocks[i];
		mat *w[4];
		int k;

		w[0] = bl->attn->wq;
		w[1] = bl->attn->wk;
		w[2] = bl->attn->wv;
		w[3] = bl->attn->wo;
		for (k = 0; k < 4; k++)
			memset(w[k]->data, 0, (size_t)w[k]->rows
			    * (size_t)w[k]->cols * sizeof(ann_real));
	}
	lm_weights_host_dirty(r.m);
	lm_weights_to_device(r.m);
	for (i = 0; i < B * T; i++)
		ids[i] = 'q';
	assert(lm_forward_cache_packed(r.m, ids, B, T, r.c) == 0);
	gpu_device_sync();
	assert(mat_pull_host(r.c->hidden) == 0);
	d = 0.0;
	for (t = 1; t < B * T; t++)
		for (j = 0; j < LM_D_MODEL; j++)
			d += fabs((double)r.c->hidden->data[(size_t)t * LM_D_MODEL
			    + j] - r.c->hidden->data[j]);
	rig_close(&r);
	r1b_gpu_arch(0, 0);
	return d;
}

static void test_r1b_lm_gpu(void)
{
	r1b_run plain;
	r1b_run other;
	double with_rope;
	double legacy;
	int i;

	printf("run1b final norm + z-loss (worker lm)\n");
	r1b_gpu_arch(1, 0);
	r1b_gpu_vs_host();
	r1b_gpu_pass(GPU_PREC_FP32, 0, &plain);
	r1b_gpu_pass(GPU_PREC_FP32, 1, &other);
	r1b_gpu_diff("fp32 graphs vs plain", &plain, &other, 2e-5, 1e-5);
	r1b_gpu_pass(GPU_PREC_BF16, 1, &other);
	r1b_gpu_diff("bf16 graphs vs fp32", &plain, &other, 2e-3, 0.1);
	for (i = 0; i < R1B_NV; i++) {
		free(plain.g[i]);
	}
	/*
	** RMSNorm final norm (every norm RMS): its FP32 output must be fresh
	** in BF16 batch mode too, so BF16 tracks FP32 as with LayerNorm.
	*/
	{
		lm_arch a = { 1, 0, 0, 0, 1, 100000.0f };

		lm_arch_force(&a);
		r1b_gpu_pass(GPU_PREC_FP32, 0, &plain);
		r1b_gpu_pass(GPU_PREC_BF16, 1, &other);
		r1b_gpu_diff("rms final norm bf16 graphs vs fp32", &plain,
		    &other, 2e-3, 0.1);
		for (i = 0; i < R1B_NV; i++) {
			free(plain.g[i]);
		}
	}
	r1b_gpu_arch(0, 0);
	with_rope = r1b_gpu_row_spread(1);
	legacy = r1b_gpu_row_spread(0);
	printf("  r1b lm gpu: row spread rope %.3e, sinusoids %.3e\n", with_rope,
	    legacy);
	assert(with_rope == 0.0);
	assert(legacy > 1e-3);
}
