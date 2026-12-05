/* run1b seam: GPU tests of worker opt (included by test_gpu.c). */

/*
** One Muon step on one matrix, GPU kernel vs the CPU reference
** (lm_muon_newton_schulz + the host update): both orientations (the
** transpose branch), FP32 and BF16 masters. The momentum must match to
** float rounding; the weight change to within the BF16 GEMMs' rounding.
*/
static void r1b_opt_gpu_one(int rows, int cols, int bf16_master)
{
	int n = rows * cols;
	int s = rows < cols ? rows : cols;
	int l = rows < cols ? cols : rows;
	float *w = malloc((size_t)n * sizeof(float));
	float *g = malloc((size_t)n * sizeof(float));
	float *m = malloc((size_t)n * sizeof(float));
	float *u = malloc((size_t)n * sizeof(float));
	float *o = malloc((size_t)n * sizeof(float));
	float *wc = malloc((size_t)n * sizeof(float));
	float *wg = malloc((size_t)n * sizeof(float));
	float *mg = malloc((size_t)n * sizeof(float));
	float *gz = malloc((size_t)n * sizeof(float));
	unsigned short *wb = malloc((size_t)n * sizeof(unsigned short));
	unsigned short *mb = malloc((size_t)n * sizeof(unsigned short));
	float *d_w;
	float *d_g;
	void *d_m;
	void *d_wb;
	void *ws;
	size_t wsb = gpu_r1b_muon_ws_bytes(n, s);
	const double lr = 2e-2;
	const double wd = 0.1;
	const double mu = 0.95;
	const double gs = 0.5;
	float lrs;
	float lrwd;
	double dmax = 0.0;
	double umax = 0.0;
	double mmax = 0.0;
	int k;

	assert(w && g && m && u && o && wc && wg && mg && gz && wb && mb && wsb > 0);
	srand(77 + rows);
	for (k = 0; k < n; k++) {
		w[k] = (float)(0.05 * ((double)rand() / RAND_MAX - 0.5));
		g[k] = (float)((double)rand() / RAND_MAX - 0.5);
		m[k] = (float)(0.3 * ((double)rand() / RAND_MAX - 0.5));
		if (bf16_master) {
			union { float f; unsigned u; } b;

			b.f = r1b_bf16_rne(m[k]);
			m[k] = b.f;
			mb[k] = (unsigned short)(b.u >> 16);
		}
	}
	d_w = (float *)gpu_malloc((size_t)n * 4);
	d_g = (float *)gpu_malloc((size_t)n * 4);
	d_m = gpu_malloc((size_t)n * (bf16_master ? 2u : 4u));
	d_wb = gpu_malloc((size_t)n * 2);
	ws = gpu_malloc(wsb);
	assert(d_w && d_g && d_m && d_wb && ws);
	assert(gpu_memcpy_h2d(d_w, w, (size_t)n * 4) == 0);
	assert(gpu_memcpy_h2d(d_g, g, (size_t)n * 4) == 0);
	assert(gpu_memcpy_h2d(d_m, bf16_master ? (void *)mb : (void *)m,
	    (size_t)n * (bf16_master ? 2u : 4u)) == 0);
	gpu_adam_set_weight_decay(wd);
	assert(gpu_r1b_muon_step(d_w, d_wb, d_g, d_m, rows, cols, lr, mu, gs,
	    bf16_master, 11u, 3, 0, ws, n, s) == 0);
	assert(gpu_stream_sync() == 0);
	assert(gpu_memcpy_d2h(wg, d_w, (size_t)n * 4) == 0);
	if (bf16_master) {
		assert(gpu_memcpy_d2h(mb, d_m, (size_t)n * 2) == 0);
		for (k = 0; k < n; k++) {
			union { float f; unsigned u; } b;

			b.u = ((unsigned)mb[k]) << 16;
			mg[k] = b.f;
		}
	} else {
		assert(gpu_memcpy_d2h(mg, d_m, (size_t)n * 4) == 0);
	}
	assert(gpu_memcpy_d2h(gz, d_g, (size_t)n * 4) == 0);
	assert(gpu_memcpy_d2h(wb, d_wb, (size_t)n * 2) == 0);
	/* CPU reference, the host step's expressions. */
	for (k = 0; k < n; k++) {
		float gg = g[k] * (float)gs;
		float mm = (float)mu * m[k] + gg;

		m[k] = bf16_master ? r1b_bf16_rne(mm) : mm;
		u[k] = gg + (float)mu * mm;
	}
	assert(lm_muon_newton_schulz(u, o, rows, cols) == 0);
	lrs = (float)(lr * 0.2 * sqrt((double)l));
	lrwd = (float)lr * (float)wd;
	for (k = 0; k < n; k++) {
		float p = w[k] - lrs * o[k] - lrwd * w[k];

		if (bf16_master)
			p = r1b_bf16_sr(p, r1b_sr_hash(11u, 3u, (unsigned)k));
		wc[k] = p;
	}
	for (k = 0; k < n; k++) {
		double d = fabs((double)wg[k] - wc[k]);
		double up = fabs((double)wc[k] - w[k]);
		float wf = r1b_bf16_rne(wg[k]);
		unsigned int wu;

		if (d > dmax)
			dmax = d;
		if (up > umax)
			umax = up;
		if (fabs((double)mg[k] - m[k]) > mmax)
			mmax = fabs((double)mg[k] - m[k]);
		assert(gz[k] == 0.0f);
		if (bf16_master)
			assert(r1b_bf16_rne(wg[k]) == wg[k]);
		memcpy(&wu, &wf, sizeof(wu));
		assert(wb[k] == (unsigned short)(wu >> 16));
	}
	printf("  r1b_opt: Muon %dx%d%s GPU vs CPU: max |dW| diff %.3g (max update %.3g), M diff %.3g\n",
	    rows, cols, bf16_master ? " BF16 master" : "", dmax, umax, mmax);
	assert(mmax <= 1e-6);
	/* FP32: the GEMM rounding; BF16 master: also one SR ulp of the weight. */
	assert(dmax < (bf16_master ? 0.1 * umax + ldexp(0.05, -7) : 0.05 * umax));
	gpu_free(d_w);
	gpu_free(d_g);
	gpu_free(d_m);
	gpu_free(d_wb);
	gpu_free(ws);
	free(w);
	free(g);
	free(m);
	free(u);
	free(o);
	free(wc);
	free(wg);
	free(mg);
	free(gz);
	free(wb);
	free(mb);
}

/* Direct unit check of gpu_r1b_adam_step_sr vs CPU reference. */
static void r1b_opt_gpu_adam_sr(void)
{
	const int n = 1024;
	const int base = 17;
	const int t = 5;
	const unsigned seed = 42u;
	const double lr = 1e-3;
	const double b1 = 0.9;
	const double b2 = 0.95;
	const double eps = 1e-8;
	const double wd = 0.1;
	const double gs = 0.5;
	float *p = malloc((size_t)n * sizeof(float));
	float *g = malloc((size_t)n * sizeof(float));
	float *m = malloc((size_t)n * sizeof(float));
	float *v = malloc((size_t)n * sizeof(float));
	float *pg = malloc((size_t)n * sizeof(float));
	float *mg = malloc((size_t)n * sizeof(float));
	float *vg = malloc((size_t)n * sizeof(float));
	float *gz = malloc((size_t)n * sizeof(float));
	unsigned short *pb = malloc((size_t)n * sizeof(unsigned short));
	float *d_p, *d_g, *d_m, *d_v;
	void *d_pb;
	double bc1 = 1.0 - pow(b1, (double)t);
	double bc2 = 1.0 - pow(b2, (double)t);
	int diffs = 0;
	int k;

	assert(p && g && m && v && pg && mg && vg && gz && pb);
	srand(314);
	for (k = 0; k < n; k++) {
		p[k] = r1b_bf16_rne((float)(0.2 * ((double)rand() / RAND_MAX - 0.5)));
		g[k] = (float)((double)rand() / RAND_MAX - 0.5);
		m[k] = (float)(0.1 * ((double)rand() / RAND_MAX - 0.5));
		v[k] = (float)(0.05 * ((double)rand() / RAND_MAX));
	}
	d_p = (float *)gpu_malloc((size_t)n * 4);
	d_g = (float *)gpu_malloc((size_t)n * 4);
	d_m = (float *)gpu_malloc((size_t)n * 4);
	d_v = (float *)gpu_malloc((size_t)n * 4);
	d_pb = gpu_malloc((size_t)n * 2);
	assert(d_p && d_g && d_m && d_v && d_pb);
	assert(gpu_memcpy_h2d(d_p, p, (size_t)n * 4) == 0);
	assert(gpu_memcpy_h2d(d_g, g, (size_t)n * 4) == 0);
	assert(gpu_memcpy_h2d(d_m, m, (size_t)n * 4) == 0);
	assert(gpu_memcpy_h2d(d_v, v, (size_t)n * 4) == 0);
	gpu_adam_set_weight_decay(wd);
	assert(gpu_r1b_adam_step_sr(d_p, d_pb, d_g, d_m, d_v, n, lr, b1, b2,
	    eps, t, gs, seed, base) == 0);
	assert(gpu_stream_sync() == 0);
	assert(gpu_memcpy_d2h(pg, d_p, (size_t)n * 4) == 0);
	assert(gpu_memcpy_d2h(pb, d_pb, (size_t)n * 2) == 0);
	assert(gpu_memcpy_d2h(mg, d_m, (size_t)n * 4) == 0);
	assert(gpu_memcpy_d2h(vg, d_v, (size_t)n * 4) == 0);
	assert(gpu_memcpy_d2h(gz, d_g, (size_t)n * 4) == 0);
	for (k = 0; k < n; k++) {
		double gg = (double)g[k] * gs;
		double mm = b1 * (double)m[k] + (1.0 - b1) * gg;
		double vv = b2 * (double)v[k] + (1.0 - b2) * gg * gg;
		double pp = (double)p[k] - lr * (mm / bc1) / (sqrt(vv / bc2) + eps);
		float pc;
		unsigned int pu;

		pp -= lr * wd * pp;
		pc = r1b_bf16_sr((float)pp, r1b_sr_hash(seed, (unsigned)t,
		    (unsigned)(base + k)));
		assert(gz[k] == 0.0f);
		assert(fabs((double)mg[k] - mm) <= 1e-6);
		assert(fabs((double)vg[k] - vv) <= 1e-6);
		assert(r1b_bf16_rne(pg[k]) == pg[k]);
		memcpy(&pu, &pg[k], sizeof(pu));
		assert(pb[k] == (unsigned short)(pu >> 16));
		if (pg[k] != pc) {
			double a = fabs((double)pc) > 1.0 / 64.0
			    ? fabs((double)pc) : 1.0 / 64.0;

			assert(fabs((double)pg[k] - (double)pc)
			    <= ldexp(1.0, ilogb(a) - 7));
			diffs++;
		}
	}
	assert(diffs <= 8);
	printf("  r1b_opt: Adam SR GPU vs CPU (%d elements, %d boundary ulp flips)\n",
	    n, diffs);
	gpu_free(d_p);
	gpu_free(d_g);
	gpu_free(d_m);
	gpu_free(d_v);
	gpu_free(d_pb);
	free(p);
	free(g);
	free(m);
	free(v);
	free(pg);
	free(mg);
	free(vg);
	free(gz);
	free(pb);
}

/* Host copy of every weight the optimizer owns, in slot order. */
static float *r1b_opt_snapshot(rig *r)
{
	float *p = malloc((size_t)r->opt->n * sizeof(float));
	int i;

	assert(p);
	lm_weights_ensure_host(r->m);
	lm_adam_sync_host(r->opt);
	for (i = 0; i < r->opt->n_segs; i++) {
		const lm_adam_seg *s = &r->opt->segs[i];
		const ann_real *pw = s->w ? s->w->data : s->wv->data;

		memcpy(p + s->off, pw, (size_t)s->n * sizeof(float));
	}
	return p;
}

static int g_r1b_opt_on = 1;	/* the options r1b_opt_rig_flags sets */

static void r1b_opt_rig_flags(rig *r)
{
	r->opt->beta2 = 0.95;
	r->opt->grad_clip = 1.0;
	r->opt->weight_decay = 0.1;
	lm_adam_set_muon(r->opt, g_r1b_opt_on);
	lm_adam_set_bf16_master(r->opt, g_r1b_opt_on);
}

static void r1b_opt_gpu_steps(rig *r, int from, int to, double lr)
{
	int s;

	for (s = from; s < to; s++) {
		lm_adam_zero_grad(r->m);
		vec_zero(r->m->db_head);
		microbatch(r, 4242u + 97u * (unsigned)s, 1);
		lm_adam_step_scaled(r->opt, lr, 1.0 / (double)(B * (T - 1)));
	}
}

/* Muon + BF16 masters train on the packed GPU path; memory of the flats. */
static void r1b_opt_gpu_trains(void)
{
	rig r;
	double first = 0.0;
	double last = 0.0;
	size_t legacy;
	size_t muon;
	int s;

	/* Legacy flats, for the memory comparison. */
	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_gpu_steps(&r, 0, 1, 1e-3);
	legacy = lm_adam_device_bytes(r.opt);
	rig_close(&r);
	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_rig_flags(&r);
	for (s = 0; s < 50; s++) {
		double ce;

		lm_adam_zero_grad(r.m);
		vec_zero(r.m->db_head);
		/* Four fixed batches: the loss must fall on what it sees. */
		ce = microbatch(&r, 4242u + 97u * (unsigned)(s % 4), 1);
		lm_adam_step_scaled(r.opt, 3e-3, 1.0 / (double)(B * (T - 1)));
		if (s < 4)
			first += ce / 4.0;
		if (s >= 46)
			last += ce / 4.0;
	}
	muon = lm_adam_device_bytes(r.opt);
	printf("  r1b_opt: Muon + BF16 master, GPU, loss %.4f -> %.4f over 50 steps\n",
	    first, last);
	printf("  r1b_opt: optimizer device bytes %zu legacy, %zu Muon (%zu saved, n %d, Muon %d)\n",
	    legacy, muon, legacy - muon, r.opt->n, r.opt->n - r.opt->n_adam);
	assert(last < first - 0.5);
	assert(muon < legacy);
	rig_close(&r);
}

static int r1b_count_diff(const float *a, const float *b, int n)
{
	int i;
	int c = 0;

	for (i = 0; i < n; i++)
		c += a[i] != b[i];
	return c;
}

/*
** Two steps, checkpoint, load, two more steps equals four steps on the
** device path (m holds the Muon momentum, v stays 0).
*/
static void r1b_opt_gpu_resume(void)
{
	rig r;
	float *ref;
	float *got;
	char path[64];
	double dmax = 0.0;
	int imax = 0;
	int ep = 0;
	int st = 0;
	int i;

	snprintf(path, sizeof(path), "/tmp/test_gpu_r1b_opt_%ld.bin",
	    (long)getpid());
	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_rig_flags(&r);
	r1b_opt_gpu_steps(&r, 0, 4, 2e-3);
	ref = r1b_opt_snapshot(&r);
	rig_close(&r);
	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_rig_flags(&r);
	r1b_opt_gpu_steps(&r, 0, 2, 2e-3);
	lm_weights_ensure_host(r.m);
	assert(lm_save_checkpoint(r.m, r.opt, 0, 2, path) == 0);
	rig_close(&r);
	/* rig_open's setup around the loaded model and optimizer. */
	r.m = lm_load_checkpoint(path, &r.opt, &ep, &st);
	remove(path);
	assert(r.m && r.opt && r.opt->t == 2);
	r1b_opt_rig_flags(&r);
	lm_weights_to_device(r.m);
	assert(lm_adam_to_device(r.opt) == 0);
	r.c = lm_cache_create_packed(B, T);
	r.dh = mat_create(B * T, LM_D_MODEL);
	assert(r.c && r.dh);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	r1b_opt_gpu_steps(&r, 2, 4, 2e-3);
	got = r1b_opt_snapshot(&r);
	for (i = 0; i < r.opt->n; i++)
		if (fabs((double)got[i] - ref[i]) > dmax) {
			dmax = fabs((double)got[i] - ref[i]);
			imax = i;
		}
	for (i = 0; i < r.opt->n_segs; i++)
		if (imax >= r.opt->segs[i].off
		    && imax < r.opt->segs[i].off + r.opt->segs[i].n)
			break;
	printf("  r1b_opt: GPU resume, options %s (2 + 2 steps vs 4): max weight diff %.3g (seg %d, %dx%d, %d diffs)\n",
	    g_r1b_opt_on ? "on" : "off", dmax, i, i < r.opt->n_segs ? r.opt->segs[i].rows : 0,
	    i < r.opt->n_segs ? r.opt->segs[i].cols : 0, r1b_count_diff(got, ref, r.opt->n));
	/*
	** Not bit for bit on the device: with both options off the legacy
	** Adam resume already differs by FP32 rounding (about 1e-7, from the
	** checkpoint upload path, not the optimizer), and with BF16 masters
	** such a difference can flip a stochastic rounding. So: options off
	** within FP32 noise, on within one BF16 ulp per step after the
	** resume (two). A weight near zero may have flipped while larger, so
	** the ulp is taken at |w| >= 1/64 (the init scale). The CPU test
	** (r1b_opt.inc) checks the resume bit for bit.
	*/
	{
		int floored = 0;

		for (i = 0; i < r.opt->n; i++) {
			double d = fabs((double)got[i] - ref[i]);
			double a = fabs((double)got[i]) > fabs((double)ref[i])
			    ? fabs((double)got[i]) : fabs((double)ref[i]);

			if (!g_r1b_opt_on) {
				assert(d < 1e-6);
				continue;
			}
			if (d > 2.0 * ldexp(1.0, ilogb(a + 1e-30) - 7))
				floored++;
			if (a < 1.0 / 64.0)
				a = 1.0 / 64.0;
			assert(d <= 2.0 * ldexp(1.0, ilogb(a) - 7));
		}
		if (g_r1b_opt_on)
			printf("  r1b_opt: %d weights past 2 ulps of their own size (near zero)\n",
			    floored);
	}
	rig_close(&r);
	free(ref);
	free(got);
}

/* Muon switched on then off leaves the legacy device step bit for bit. */
static void r1b_opt_gpu_legacy(void)
{
	rig r;
	float *ref;
	float *got;
	int i;

	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_gpu_steps(&r, 0, 2, 1e-3);
	ref = r1b_opt_snapshot(&r);
	rig_close(&r);
	rig_open(&r, GPU_PREC_BF16);
	lm_adam_set_muon(r.opt, 1);
	lm_adam_set_muon(r.opt, 0);
	lm_adam_set_bf16_master(r.opt, 1);
	lm_adam_set_bf16_master(r.opt, 0);
	r1b_opt_gpu_steps(&r, 0, 2, 1e-3);
	got = r1b_opt_snapshot(&r);
	for (i = 0; i < r.opt->n; i++)
		assert(got[i] == ref[i]);
	printf("  r1b_opt: options off: legacy device Adam bit-identical\n");
	rig_close(&r);
	free(ref);
	free(got);
}

/* BF16 master drops the FP32 d_param flat (4 B/param saved) and still pulls to host. */
static void r1b_opt_gpu_no_fp32_master(void)
{
	rig r;
	size_t fp32_bytes;
	size_t bf16_bytes;
	int i;
	int nonzero = 0;

	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_gpu_steps(&r, 0, 1, 1e-3);
	assert(r.opt->d_param != NULL);
	fp32_bytes = lm_adam_device_bytes(r.opt);
	rig_close(&r);

	rig_open(&r, GPU_PREC_BF16);
	lm_adam_set_bf16_master(r.opt, 1);
	r1b_opt_gpu_steps(&r, 0, 2, 2e-3);
	assert(r.opt->d_param == NULL);
	assert(r.opt->d_param_bf16 != NULL);
	bf16_bytes = lm_adam_device_bytes(r.opt);
	assert(fp32_bytes - bf16_bytes == (size_t)r.opt->n * 4u);
	lm_weights_ensure_host(r.m);
	for (i = 0; i < r.opt->n_segs; i++) {
		const lm_adam_seg *s = &r.opt->segs[i];
		const ann_real *pw = s->w ? s->w->data : s->wv->data;
		int k;

		for (k = 0; k < s->n; k++) {
			float w = pw[k];

			assert(isfinite(w));
			assert(r1b_bf16_rne(w) == w);
			if (w != 0.0f)
				nonzero++;
		}
	}
	assert(nonzero > 0);
	printf("  r1b_opt: BF16-only master: d_param NULL, saved %zu bytes (4 B x %d params)\n",
	    fp32_bytes - bf16_bytes, r.opt->n);
	rig_close(&r);
}

/* Pre-step lm_adam_to_device aliases weights/grads and stores Muon m in BF16. */
static void r1b_opt_gpu_bf16_muon_budget(void)
{
	rig r;
	size_t expected;
	int i;

	rig_open(&r, GPU_PREC_BF16);
	r1b_opt_rig_flags(&r);
	assert(lm_adam_to_device(r.opt) == 0);
	assert(r.opt->d_param == NULL);
	assert(r.opt->d_param_bf16 != NULL);
	assert(r.opt->d_m_muon != NULL);
	/* Resident on GPU: host m/v and mat weight/grad mirrors are freed. */
	assert(r.opt->m == NULL && r.opt->v == NULL);
	for (i = 0; i < r.opt->n_segs; i++) {
		const lm_adam_seg *s = &r.opt->segs[i];

		if (!s->w || !s->dw)
			continue;
		assert(s->w->on_device == MAT_DEV_ALIASED);
		assert(s->dw->on_device == MAT_DEV_ALIASED);
		assert(s->w->data == NULL && s->dw->data == NULL);
		assert((char *)s->w->d_data
		    == (char *)r.opt->d_param_bf16 + (size_t)s->doff * 2u);
		assert(s->dw->d_data == r.opt->d_grad + s->doff);
	}
	expected = (size_t)r.opt->n_adam * 14u
	    + (size_t)(r.opt->n - r.opt->n_adam) * 8u
	    + gpu_r1b_muon_ws_bytes(r.opt->muon_max_rc, r.opt->muon_max_s);
	assert(lm_adam_device_bytes(r.opt) == expected);
	block_set_act_checkpoint(1);
	r1b_opt_gpu_steps(&r, 0, 3, 2e-3);
	block_set_act_checkpoint(0);
	/* Streaming checkpoint save leaves host mirrors released. */
	{
		char path[64];

		snprintf(path, sizeof(path), "/tmp/test_r1b_hostram_%ld.bin",
		    (long)time(NULL) ^ (long)clock());
		assert(lm_save_checkpoint(r.m, r.opt, 0, 3, path) == 0);
		remove(path);
		assert(r.opt->m == NULL && r.opt->v == NULL);
		assert(r.m->w_head->data == NULL && r.m->dw_head->data == NULL);
	}
	printf("  r1b_opt: pre-step alias + BF16 Muon m: %zu bytes (exact 14B AdamW / 8B Muon)\n",
	    expected);
	rig_close(&r);
}

static void test_r1b_opt_gpu(void)
{
	if (!gpu_available())
		return;
	r1b_opt_gpu_adam_sr();
	r1b_opt_gpu_one(64, 256, 0);
	r1b_opt_gpu_one(256, 64, 0);
	r1b_opt_gpu_one(64, 256, 1);
	r1b_opt_gpu_one(256, 64, 1);
	r1b_opt_gpu_legacy();
	r1b_opt_gpu_no_fp32_master();
	r1b_opt_gpu_bf16_muon_budget();
	r1b_opt_gpu_trains();
	g_r1b_opt_on = 0;
	r1b_opt_gpu_resume();
	g_r1b_opt_on = 1;
	r1b_opt_gpu_resume();
}
