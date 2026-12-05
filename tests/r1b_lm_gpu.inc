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

/* Fused BF16 z-loss head at V > 16384 (large vocab, online softmax + in-place BF16 delta). */
static void r1b_gpu_zloss_large_v(void)
{
	const int V = 20000;
	static int ids[B * T];
	lm *m = lm_create_vocab(V);
	lm_cache *c = lm_cache_create_packed(B, T);
	mat *dh = mat_create(B * T, LM_D_MODEL);
	double ce = -1.0;
	double z;

	assert(m && c && dh);
	gpu_set_compute_prec(GPU_PREC_BF16);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	lm_weights_to_device(m);
	lm_set_z_loss(R1B_ZC);
	lm_adam_zero_grad(m);
	vec_zero(m->db_head);
	fill_ids(ids, 5555u);
	assert(lm_forward_cache_packed(m, ids, B, T, c) == 0);
	assert(lm_loss_backward_packed(m, c, ids, B, T, dh, &ce) == 0);
	assert(lm_backward_packed(m, dh, c) == 0);
	z = lm_z_loss_last();
	gpu_device_sync();
	printf("  r1b lm large-V BF16 z-loss (V=%d): CE %.4f z %.4f\n", V, ce, z);
	assert(ce > 0.0 && isfinite(ce) && z > 0.0 && isfinite(z));
	lm_set_z_loss(0.0);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	mat_free(&dh);
	lm_cache_free(&c);
	lm_free(&m);
}

/*
** Modern recipe (--arch modern, z-loss, Muon, BF16 masters) with CUDA graphs
** at head size 128, T = 384 (FA2 path; B*T % 16 == 0 and B*(T-1) % 16 != 0
** so FP8 takes padded targets), and V = 20000 (b_head > 64 KB): capture must
** succeed without fallback and replays must match plain training in BF16 and
** FP8 across optimizer steps.
*/
#define R1B_MG_B	2
#define R1B_MG_T	384
#define R1B_MG_V	20000
#define R1B_MG_STEPS	4
#define R1B_MG_MB	3
#define R1B_MG_NV	5

typedef struct {
	double	ce[R1B_MG_STEPS * R1B_MG_MB];
	double	z[R1B_MG_STEPS * R1B_MG_MB];
	float	*g[R1B_MG_NV];
	int	n[R1B_MG_NV];
} r1b_mg_run;

static void r1b_mg_fill_ids(int *ids, int n, int V, unsigned seed)
{
	unsigned x = seed;
	int i;

	for (i = 0; i < n; i++) {
		x = x * 1664525u + 1013904223u;
		ids[i] = (int)((x >> 8) % (unsigned)V);
	}
}

static void r1b_mg_pass(int prec, int graphs, int act_ckpt, int sample_mid,
	r1b_mg_run *out)
{
	static int ids[R1B_MG_B * R1B_MG_T];
	lm *m;
	lm_adam *opt;
	lm_cache *c;
	mat *dh;
	float *src[R1B_MG_NV];
	int s;
	int a;
	int i;
	int prev_ckpt = block_act_checkpoint_enabled();

	srand(777);
	block_set_act_checkpoint(act_ckpt);
	m = lm_create_vocab(R1B_MG_V);
	assert(m && m->ln_f);
	opt = lm_adam_create(m);
	assert(opt);
	lm_adam_set_muon(opt, 1);
	lm_adam_set_bf16_master(opt, 1);
	c = lm_cache_create_packed(R1B_MG_B, R1B_MG_T);
	dh = mat_create(R1B_MG_B * R1B_MG_T, LM_D_MODEL);
	assert(c && dh);
	gpu_set_compute_prec(prec == PREC_FP8 ? GPU_PREC_BF16 : prec);
	gpu_set_fp8(prec == PREC_FP8 ? 1 : 0);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	lm_weights_to_device(m);
	lm_set_z_loss(1e-4);
	lm_graph_enable(graphs);
	if (act_ckpt) {
		/* Mirror run1b startup: prime flats + eval probe + pool release before step 1. */
		assert(lm_adam_to_device(opt) == 0);
		r1b_mg_fill_ids(ids, R1B_MG_B * R1B_MG_T, R1B_MG_V, 42u);
		assert(lm_forward_cache_packed(m, ids, R1B_MG_B, R1B_MG_T, c) == 0);
		gpu_graph_pool_release();
	}
	for (s = 0; s < R1B_MG_STEPS; s++) {
		lm_adam_zero_grad(m);
		vec_zero(m->db_head);
		for (a = 0; a < R1B_MG_MB; a++) {
			int idx = s * R1B_MG_MB + a;

			out->ce[idx] = -1.0;
			r1b_mg_fill_ids(ids, R1B_MG_B * R1B_MG_T, R1B_MG_V,
			    8100u + 100u * (unsigned)s + 7u * (unsigned)a);
			assert(lm_graph_step(m, c, dh, ids, R1B_MG_B, R1B_MG_T,
			    &out->ce[idx]) == 0);
			out->z[idx] = lm_z_loss_last();
			assert(out->ce[idx] > 0.0 && isfinite(out->ce[idx]));
			assert(out->z[idx] > 0.0 && isfinite(out->z[idx]));
		}
		gpu_device_sync();
		if (s + 1 < R1B_MG_STEPS)
			lm_adam_step_scaled(opt, 1e-3,
			    1.0 / (double)(R1B_MG_MB * R1B_MG_B
			    * (R1B_MG_T - 1)));
		if (sample_mid && s + 1 < R1B_MG_STEPS) {
			int sids[4 * 64];
			int was = gpu_fp8_pause(1);
			lm_cache *sc = lm_cache_create_packed(4, 64);

			assert(sc);
			r1b_mg_fill_ids(sids, 4 * 64, R1B_MG_V, 999u + (unsigned)s);
			assert(lm_forward_cache_packed(m, sids, 4, 64, sc) == 0);
			lm_cache_free(&sc);
			gpu_fp8_pause(was);
			gpu_device_sync();
			lm_graph_invalidate();
		}
	}
	assert(mat_pull_host(m->dw_head) == 0);
	assert(mat_pull_host(m->tr->blocks[0].attn->dwq) == 0);
	src[0] = m->dw_head->data;
	out->n[0] = m->dw_head->rows * m->dw_head->cols;
	src[1] = m->db_head->data;
	out->n[1] = m->db_head->n;
	src[2] = m->ln_f->dgamma->data;
	out->n[2] = LM_D_MODEL;
	src[3] = m->tr->blocks[m->tr->n_blocks - 1].ffn->db2->data;
	out->n[3] = LM_D_MODEL;
	src[4] = m->tr->blocks[0].attn->dwq->data;
	out->n[4] = m->tr->blocks[0].attn->dwq->rows
	    * m->tr->blocks[0].attn->dwq->cols;
	for (i = 0; i < R1B_MG_NV; i++) {
		out->g[i] = malloc((size_t)out->n[i] * sizeof(float));
		assert(out->g[i]);
		memcpy(out->g[i], src[i], (size_t)out->n[i] * sizeof(float));
	}
	if (graphs) {
		long reps = lm_graph_replays();

		printf("  r1b modern graphs (%s%s%s): replays %ld\n",
		    prec == PREC_FP8 ? "fp8" : "bf16",
		    act_ckpt ? "+ckpt" : "",
		    sample_mid ? "+sample" : "", reps);
		/* Fail if capture fell back to uncaptured execution. */
		assert(reps == R1B_MG_STEPS * (R1B_MG_MB - 1));
	}
	lm_graph_enable(0);
	lm_set_z_loss(0.0);
	gpu_set_fp8(0);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	block_set_act_checkpoint(prev_ckpt);
	mat_free(&dh);
	lm_cache_free(&c);
	lm_adam_free(&opt);
	lm_free(&m);
}

static void r1b_mg_check(const char *tag, int prec, int act_ckpt, double loss_tol,
	double grad_tol)
{
	r1b_mg_run plain;
	r1b_mg_run graphed;
	double lw = 0.0;
	double gw = 0.0;
	int i;

	r1b_mg_pass(prec, 0, act_ckpt, 0, &plain);
	r1b_mg_pass(prec, 1, act_ckpt, 0, &graphed);
	for (i = 0; i < R1B_MG_STEPS * R1B_MG_MB; i++) {
		if (fabs(plain.ce[i] - graphed.ce[i]) > lw)
			lw = fabs(plain.ce[i] - graphed.ce[i]);
		if (fabs(plain.z[i] - graphed.z[i]) > lw)
			lw = fabs(plain.z[i] - graphed.z[i]);
	}
	for (i = 0; i < R1B_MG_NV; i++) {
		double d = max_rel_diff(plain.g[i], graphed.g[i], plain.n[i]);

		if (d > gw)
			gw = d;
		free(plain.g[i]);
		free(graphed.g[i]);
	}
	printf("  r1b modern graphs %s: worst loss gap %.2e, grad rel err %.2e\n",
	    tag, lw, gw);
	assert(lw <= loss_tol);
	assert(gw <= grad_tol);
}

static void r1b_mg_check_sample_neutral(const char *tag, int prec,
	double loss_tol, double grad_tol)
{
	r1b_mg_run base;
	r1b_mg_run samp;
	double lw = 0.0;
	double gw = 0.0;
	int i;

	r1b_mg_pass(prec, 1, 1, 0, &base);
	r1b_mg_pass(prec, 1, 1, 1, &samp);
	for (i = 0; i < R1B_MG_STEPS * R1B_MG_MB; i++) {
		if (fabs(base.ce[i] - samp.ce[i]) > lw)
			lw = fabs(base.ce[i] - samp.ce[i]);
	}
	for (i = 0; i < R1B_MG_NV; i++) {
		double d = max_rel_diff(base.g[i], samp.g[i], base.n[i]);

		if (d > gw)
			gw = d;
		free(base.g[i]);
		free(samp.g[i]);
	}
	printf("  r1b sample-neutral %s: loss gap %.2e, grad rel err %.2e\n",
	    tag, lw, gw);
	assert(lw <= loss_tol);
	assert(gw <= grad_tol);
}

/*
** Selective activation checkpointing (--act-checkpoint-blocks N):
** 1. graphed vs eager at N = 2 of 4 blocks (BF16 and FP8),
** 2. partial checkpoint (N = 2) vs uncheckpointed (N = 0) equivalence.
** Also exercises atomic-free BF16 z-loss db_head and FP8 QKV backward.
*/
static void r1b_sel_pass(int prec, int graphs, int ckpt_blocks, r1b_mg_run *out)
{
	static int ids[R1B_MG_B * R1B_MG_T];
	lm *m;
	lm_adam *opt;
	lm_cache *c;
	mat *dh;
	float *src[R1B_MG_NV];
	int s;
	int a;
	int i;
	int prev_cb = block_act_checkpoint_blocks();

	srand(777);
	block_set_act_checkpoint_blocks(ckpt_blocks);
	m = lm_create_vocab(R1B_MG_V);
	assert(m && m->ln_f);
	opt = lm_adam_create(m);
	assert(opt);
	lm_adam_set_muon(opt, 1);
	lm_adam_set_bf16_master(opt, 1);
	c = lm_cache_create_packed(R1B_MG_B, R1B_MG_T);
	dh = mat_create(R1B_MG_B * R1B_MG_T, LM_D_MODEL);
	assert(c && dh);
	gpu_set_compute_prec(prec == PREC_FP8 ? GPU_PREC_BF16 : prec);
	gpu_set_fp8(prec == PREC_FP8 ? 1 : 0);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	lm_weights_to_device(m);
	lm_set_z_loss(1e-4);
	lm_graph_enable(graphs);
	/*
	** As run1b: the optimizer flats exist before step 0, so dWq / dWk /
	** dWv are consecutive from the first backward and the merged QKV wgrad
	** takes its batched GEMM in every pass. Separate allocations would make
	** that choice depend on where the allocator put them (another rounding
	** order, which Muon amplifies), so the passes would not be comparable.
	** Then the rest of the run1b startup, as r1b_mg_pass: the start-NLL
	** probe forward and the graph pool release before step 1.
	*/
	assert(lm_adam_to_device(opt) == 0);
	r1b_mg_fill_ids(ids, R1B_MG_B * R1B_MG_T, R1B_MG_V, 42u);
	assert(lm_forward_cache_packed(m, ids, R1B_MG_B, R1B_MG_T, c) == 0);
	gpu_graph_pool_release();
	for (s = 0; s < R1B_MG_STEPS; s++) {
		lm_adam_zero_grad(m);
		vec_zero(m->db_head);
		for (a = 0; a < R1B_MG_MB; a++) {
			int idx = s * R1B_MG_MB + a;

			out->ce[idx] = -1.0;
			r1b_mg_fill_ids(ids, R1B_MG_B * R1B_MG_T, R1B_MG_V,
			    8100u + 100u * (unsigned)s + 7u * (unsigned)a);
			assert(lm_graph_step(m, c, dh, ids, R1B_MG_B, R1B_MG_T,
			    &out->ce[idx]) == 0);
			out->z[idx] = lm_z_loss_last();
			assert(out->ce[idx] > 0.0 && isfinite(out->ce[idx]));
			assert(out->z[idx] > 0.0 && isfinite(out->z[idx]));
		}
		gpu_device_sync();
		if (s + 1 < R1B_MG_STEPS)
			lm_adam_step_scaled(opt, 1e-3,
			    1.0 / (double)(R1B_MG_MB * R1B_MG_B
			    * (R1B_MG_T - 1)));
	}
	assert(mat_pull_host(m->dw_head) == 0);
	assert(mat_pull_host(m->tr->blocks[0].attn->dwq) == 0);
	src[0] = m->dw_head->data;
	out->n[0] = m->dw_head->rows * m->dw_head->cols;
	src[1] = m->db_head->data;
	out->n[1] = m->db_head->n;
	src[2] = m->ln_f->dgamma->data;
	out->n[2] = LM_D_MODEL;
	src[3] = m->tr->blocks[m->tr->n_blocks - 1].ffn->db2->data;
	out->n[3] = LM_D_MODEL;
	src[4] = m->tr->blocks[0].attn->dwq->data;
	out->n[4] = m->tr->blocks[0].attn->dwq->rows
	    * m->tr->blocks[0].attn->dwq->cols;
	for (i = 0; i < R1B_MG_NV; i++) {
		out->g[i] = malloc((size_t)out->n[i] * sizeof(float));
		assert(out->g[i]);
		memcpy(out->g[i], src[i], (size_t)out->n[i] * sizeof(float));
	}
	if (graphs) {
		long reps = lm_graph_replays();

		printf("  r1b selective ckpt (%s, ckpt %d): graph replays %ld\n",
		    prec == PREC_FP8 ? "fp8" : "bf16", ckpt_blocks, reps);
		assert(reps == R1B_MG_STEPS * (R1B_MG_MB - 1));
	}
	lm_graph_enable(0);
	lm_set_z_loss(0.0);
	gpu_set_fp8(0);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	block_set_act_checkpoint_blocks(prev_cb);
	mat_free(&dh);
	lm_cache_free(&c);
	lm_adam_free(&opt);
	lm_free(&m);
}

static void r1b_sel_compare(const char *tag, const r1b_mg_run *a, r1b_mg_run *b,
	double loss_tol, double grad_tol)
{
	double lw = 0.0;
	double gw = 0.0;
	int i;

	for (i = 0; i < R1B_MG_STEPS * R1B_MG_MB; i++) {
		if (fabs(a->ce[i] - b->ce[i]) > lw)
			lw = fabs(a->ce[i] - b->ce[i]);
		if (fabs(a->z[i] - b->z[i]) > lw)
			lw = fabs(a->z[i] - b->z[i]);
	}
	for (i = 0; i < R1B_MG_NV; i++) {
		double d = max_rel_diff(a->g[i], b->g[i], a->n[i]);

		if (d > gw)
			gw = d;
		free(b->g[i]);
	}
	printf("  r1b selective ckpt %s: worst loss gap %.2e, grad rel err %.2e\n",
	    tag, lw, gw);
	assert(lw <= loss_tol);
	assert(gw <= grad_tol);
}

static void r1b_gpu_selective_ckpt(void)
{
	r1b_mg_run ref;
	r1b_mg_run cand;
	int i;

	/* BF16: partial ckpt (2/4) vs no ckpt, and graphed vs eager. */
	r1b_sel_pass(GPU_PREC_BF16, 0, 0, &ref);
	r1b_sel_pass(GPU_PREC_BF16, 0, -1, &cand);
	r1b_sel_compare("bf16 ckpt all vs nocpkt", &ref, &cand, 2e-5, 1e-5);
	r1b_sel_pass(GPU_PREC_BF16, 0, 2, &cand);
	r1b_sel_compare("bf16 ckpt2 vs nocpkt", &ref, &cand, 2e-5, 1e-5);
	r1b_sel_pass(GPU_PREC_BF16, 1, 2, &cand);
	r1b_sel_compare("bf16 ckpt2 graphs vs nocpkt", &ref, &cand, 2e-5, 1e-5);
	for (i = 0; i < R1B_MG_NV; i++)
		free(ref.g[i]);
	/* FP8: partial ckpt (2/4) vs no ckpt, and graphed vs eager. */
	r1b_sel_pass(PREC_FP8, 0, 0, &ref);
	/* The recompute reuses its forward's FP8 scales (gpu_fp8_set_recompute). */
	r1b_sel_pass(PREC_FP8, 0, -1, &cand);
	r1b_sel_compare("fp8 ckpt all vs nocpkt", &ref, &cand, 2e-4, 1e-4);
	r1b_sel_pass(PREC_FP8, 0, 2, &cand);
	r1b_sel_compare("fp8 ckpt2 vs nocpkt", &ref, &cand, 2e-4, 1e-4);
	r1b_sel_pass(PREC_FP8, 1, 2, &cand);
	r1b_sel_compare("fp8 ckpt2 graphs vs nocpkt", &ref, &cand, 2e-4, 1e-4);
	for (i = 0; i < R1B_MG_NV; i++)
		free(ref.g[i]);
}

/*
** Checkpoint save/resume with the full run1b flag set: modern arch, tied BPE
** vocab, bf16-master, fp8, act-checkpoint, muon, z-loss, flash-attn.
** Compares uninterrupted training for N+M steps against save after N steps
** (with host weight copies released via mat_release_host), full tear-down,
** reload into a fresh model/optimizer, and M more steps. Also asserts the
** saved checkpoint carries the current device weights (not initial/stale
** bytes) and leaves host weight copies released after streaming save.
*/
static bpe *r1b_ckpt_make_bpe(void)
{
	int left[12];
	int right[12];
	int i;

	/* 12 merges on top of BPE_BASE (260) -> vocab 272 (multiple of 16 for FP8). */
	for (i = 0; i < 12; i++) {
		left[i] = VOCAB_SPECIALS + i;
		right[i] = VOCAB_SPECIALS + i + 1;
	}
	return bpe_create(left, right, 12);
}

static void r1b_ckpt_run(int prec, int split_step, const char *ckpt_path,
	r1b_mg_run *out)
{
	static int ids[R1B_MG_B * R1B_MG_T];
	lm *m;
	lm_adam *opt;
	lm_cache *c;
	mat *dh;
	bpe *tok;
	float *src[R1B_MG_NV];
	ann_real *init_head = NULL;
	size_t head_bytes;
	int s;
	int a;
	int i;
	int V;
	int prev_ckpt = block_act_checkpoint_enabled();

	srand(777);
	block_set_act_checkpoint(1);
	tok = r1b_ckpt_make_bpe();
	assert(tok);
	m = lm_create_bpe_tied(tok);
	assert(m && m->ln_f && m->embed->tied);
	V = m->vocab_size;
	head_bytes = (size_t)m->w_head->rows * (size_t)m->w_head->cols
	    * sizeof(ann_real);
	init_head = malloc(head_bytes);
	assert(init_head && m->w_head->data);
	memcpy(init_head, m->w_head->data, head_bytes);
	opt = lm_adam_create(m);
	assert(opt);
	opt->beta2 = 0.95;
	opt->weight_decay = 0.1;
	opt->grad_clip = 1.0;
	lm_adam_set_muon(opt, 1);
	lm_adam_set_bf16_master(opt, 1);
	c = lm_cache_create_packed(R1B_MG_B, R1B_MG_T);
	dh = mat_create(R1B_MG_B * R1B_MG_T, LM_D_MODEL);
	assert(c && dh);
	gpu_set_compute_prec(prec == PREC_FP8 ? GPU_PREC_BF16 : prec);
	gpu_set_fp8(prec == PREC_FP8 ? 1 : 0);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	assert(lm_adam_to_device(opt) == 0);
	lm_set_z_loss(1e-4);
	lm_graph_enable(0);
	for (s = 0; s < R1B_MG_STEPS; s++) {
		if (split_step > 0 && s == split_step) {
			int ep = -1;
			int st = -1;
			mat *wq0 = m->tr->blocks[0].attn->wq;
			size_t wq_bytes = (size_t)wq0->rows * (size_t)wq0->cols
			    * sizeof(ann_real);
			ann_real *snap_head = malloc(head_bytes);
			ann_real *snap_wq = malloc(wq_bytes);

			assert(snap_head && snap_wq);
			/* Ensure host copies are released before saving. */
			mat_release_host(m->w_head);
			mat_release_host(wq0);
			assert(m->w_head->data == NULL
			    && m->w_head->on_device == MAT_DEV_ALIASED);
			assert(wq0->data == NULL
			    && wq0->on_device == MAT_DEV_ALIASED);
			assert(lm_save_checkpoint(m, opt, 0, s, ckpt_path) == 0);
			/* Streaming save must leave host copies released. */
			assert(m->w_head->data == NULL && wq0->data == NULL);
			/* Snapshot current device weights to verify the file. */
			assert(mat_pull_host(m->w_head) == 0 && m->w_head->data);
			assert(mat_pull_host(wq0) == 0 && wq0->data);
			memcpy(snap_head, m->w_head->data, head_bytes);
			memcpy(snap_wq, wq0->data, wq_bytes);
			lm_adam_free(&opt);
			lm_free(&m);
			gpu_graph_pool_release();
			m = lm_load_checkpoint(ckpt_path, &opt, &ep, &st);
			assert(m && opt && ep == 0 && st == s && opt->t == s);
			assert(m->embed->tied && m->w_head->data);
			assert(memcmp(m->w_head->data, snap_head, head_bytes)
			    == 0);
			assert(memcmp(m->w_head->data, init_head, head_bytes)
			    != 0);
			assert(memcmp(m->tr->blocks[0].attn->wq->data, snap_wq,
			    wq_bytes) == 0);
			free(snap_head);
			free(snap_wq);
			opt->beta2 = 0.95;
			opt->weight_decay = 0.1;
			opt->grad_clip = 1.0;
			lm_adam_set_muon(opt, 1);
			lm_adam_set_bf16_master(opt, 1);
			assert(lm_adam_to_device(opt) == 0);
		} else if (split_step == 0 && prec == PREC_FP8
		    && s == R1B_MG_STEPS / 2) {
			/*
			** FP8 delayed scales are transient per-process state
			** (1-microbatch lag, not serialized): reset at the
			** split step so the reference matches cold resume.
			*/
			gpu_set_fp8(0);
			gpu_set_fp8(1);
		}
		lm_adam_zero_grad(m);
		vec_zero(m->db_head);
		for (a = 0; a < R1B_MG_MB; a++) {
			int idx = s * R1B_MG_MB + a;

			out->ce[idx] = -1.0;
			r1b_mg_fill_ids(ids, R1B_MG_B * R1B_MG_T, V,
			    8100u + 100u * (unsigned)s + 7u * (unsigned)a);
			assert(lm_graph_step(m, c, dh, ids, R1B_MG_B, R1B_MG_T,
			    &out->ce[idx]) == 0);
			out->z[idx] = lm_z_loss_last();
			assert(out->ce[idx] > 0.0 && isfinite(out->ce[idx]));
			assert(out->z[idx] > 0.0 && isfinite(out->z[idx]));
		}
		gpu_device_sync();
		if (s + 1 < R1B_MG_STEPS)
			lm_adam_step_scaled(opt, 1e-3,
			    1.0 / (double)(R1B_MG_MB * R1B_MG_B
			    * (R1B_MG_T - 1)));
	}
	assert(mat_pull_host(m->dw_head) == 0);
	assert(mat_pull_host(m->tr->blocks[0].attn->dwq) == 0);
	src[0] = m->dw_head->data;
	out->n[0] = m->dw_head->rows * m->dw_head->cols;
	src[1] = m->db_head->data;
	out->n[1] = m->db_head->n;
	src[2] = m->ln_f->dgamma->data;
	out->n[2] = LM_D_MODEL;
	src[3] = m->tr->blocks[m->tr->n_blocks - 1].ffn->db2->data;
	out->n[3] = LM_D_MODEL;
	src[4] = m->tr->blocks[0].attn->dwq->data;
	out->n[4] = m->tr->blocks[0].attn->dwq->rows
	    * m->tr->blocks[0].attn->dwq->cols;
	for (i = 0; i < R1B_MG_NV; i++) {
		out->g[i] = malloc((size_t)out->n[i] * sizeof(float));
		assert(out->g[i]);
		memcpy(out->g[i], src[i], (size_t)out->n[i] * sizeof(float));
	}
	free(init_head);
	lm_set_z_loss(0.0);
	gpu_set_fp8(0);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	block_set_act_checkpoint(prev_ckpt);
	lm_cache_free(&c);
	mat_free(&dh);
	lm_adam_free(&opt);
	lm_free(&m);
	gpu_graph_pool_release();
}

static void r1b_ckpt_resume_check(const char *tag, int prec, double loss_tol,
	double grad_tol)
{
	const char *path = "/tmp/ann_r1b_ckpt_resume_test.bin";
	r1b_mg_run full;
	r1b_mg_run resumed;
	double lw = 0.0;
	double gw = 0.0;
	int i;

	r1b_ckpt_run(prec, 0, path, &full);
	r1b_ckpt_run(prec, R1B_MG_STEPS / 2, path, &resumed);
	unlink(path);
	for (i = 0; i < R1B_MG_STEPS * R1B_MG_MB; i++) {
		double d = fabs(full.ce[i] - resumed.ce[i]);
		double dz = fabs(full.z[i] - resumed.z[i]);

		if (d > lw)
			lw = d;
		if (dz > lw)
			lw = dz;
	}
	for (i = 0; i < R1B_MG_NV; i++) {
		double r = max_rel_diff(full.g[i], resumed.g[i], full.n[i]);

		if (r > gw)
			gw = r;
		free(full.g[i]);
		free(resumed.g[i]);
	}
	printf("  r1b ckpt-resume %s: worst loss gap %.2e, grad rel err %.2e\n",
	    tag, lw, gw);
	assert(lw <= loss_tol);
	assert(gw <= grad_tol);
}

static void r1b_gpu_modern_graphs(void)
{
	lm_shape prev_shape = lm_shape_cur;
	int prev_flash = g_flash;
	lm_arch a;

	lm_shape_cur.d_model = 256;
	lm_shape_cur.n_heads = 2;	/* d_head = 128 */
	lm_shape_cur.d_ff = 512;
	lm_shape_cur.n_blocks = 2;
	lm_arch_modern(&a);
	lm_arch_force(&a);
	attn_set_flash(1);
	r1b_mg_check("bf16", GPU_PREC_BF16, 0, 2e-5, 1e-5);
	r1b_mg_check("fp8", PREC_FP8, 0, 2e-4, 1e-4);
	r1b_mg_check("fp8+ckpt", PREC_FP8, 1, 2e-4, 1e-4);
	r1b_mg_check_sample_neutral("bf16+ckpt", GPU_PREC_BF16, 2e-5, 1e-5);
	r1b_mg_check_sample_neutral("fp8+ckpt", PREC_FP8, 2e-4, 1e-4);
	r1b_ckpt_resume_check("bf16+ckpt+tied", GPU_PREC_BF16, 2e-5, 1e-5);
	r1b_ckpt_resume_check("fp8+ckpt+tied", PREC_FP8, 2e-4, 1e-4);
	/* 1B-like d_ff / d_model > 2 ratio with --act-checkpoint + --fp8. */
	lm_shape_cur.d_ff = 768;
	lm_shape_cur.n_blocks = 4;
	r1b_mg_check("fp8+ckpt+wide", PREC_FP8, 1, 2e-4, 1e-4);
	r1b_gpu_selective_ckpt();
	r1b_gpu_arch(0, 0);
	lm_shape_cur = prev_shape;
	attn_set_flash(prev_flash);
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
	r1b_gpu_pass(GPU_PREC_BF16, 0, &other);
	r1b_gpu_diff("bf16 plain vs fp32", &plain, &other, 2e-3, 0.1);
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
		r1b_gpu_pass(PREC_FP8, 0, &other);
		r1b_gpu_diff("rms final norm fp8 z-loss vs fp32", &plain,
		    &other, 3e-2, 0.6);
		r1b_gpu_pass(PREC_FP8, 1, &other);
		r1b_gpu_diff("rms final norm fp8 graphs vs fp32", &plain,
		    &other, 3e-2, 0.6);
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
	r1b_gpu_zloss_large_v();
	r1b_gpu_modern_graphs();
}

