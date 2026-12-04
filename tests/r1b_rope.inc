/*
** run1b seam: CPU tests of worker rope (included by test_ann.c).
**
** RoPE and QK-norm of the attention (R1B3): rotation keeps each pair's
** norm, scores depend only on the position difference, QK-norm leaves unit
** RMS heads, finite-difference gradients of x and the four weights with
** both on, the packed path equal to the single-sequence one (pos = row % T),
** and the 1/sqrt(2 L) start of Wo outside the legacy recipe.
*/
static double r1b_rope_rand(void)
{
	return (double)rand() / (double)RAND_MAX * 2.0 - 1.0;
}

static void r1b_rope_fill(mat *m, double s)
{
	int i;

	for (i = 0; i < m->rows * m->cols; i++)
		m->data[i] = (ann_real)(r1b_rope_rand() * s);
	mat_host_dirty(m);
}

static void r1b_rope_recipe(int rope, int qk_norm)
{
	lm_arch a = {0, 0, 0, 0, 0, 100000.0f};

	a.rope = rope;
	a.qk_norm = qk_norm;
	lm_arch_force(&a);
}

/* Pair norms, relative positions and unit-RMS heads on raw rows. */
static void r1b_rope_props(void)
{
	enum { RT = 40, RH = 2, RDH = 16 };
	static ann_real x[RT * RH * RDH];
	static ann_real y[RT * RH * RDH];
	static ann_real qr[RT * RDH];
	static ann_real kr[RT * RDH];
	ann_real r[RT * RH];
	ann_real q0[RDH];
	ann_real k0[RDH];
	double worst = 0.0;
	double wrel = 0.0;
	double wrms = 0.0;
	int t;
	int h;
	int i;
	int m;
	int n;

	srand(31);
	for (i = 0; i < RT * RH * RDH; i++)
		x[i] = y[i] = (ann_real)r1b_rope_rand();
	assert(attn_qk_forward(y, RH * RDH, RT, RT, RH, RDH, 0, 1, 10000.0f,
	    NULL) == 0);
	for (t = 0; t < RT; t++)
		for (h = 0; h < RH; h++)
			for (i = 0; i < RDH / 2; i++) {
				const ann_real *a = &x[(t * RH + h) * RDH];
				const ann_real *b = &y[(t * RH + h) * RDH];
				double n0 = a[i] * a[i] + a[i + RDH / 2] * a[i + RDH / 2];
				double n1 = b[i] * b[i] + b[i + RDH / 2] * b[i + RDH / 2];

				if (fabs(n1 - n0) / (n0 + 1e-12) > worst)
					worst = fabs(n1 - n0) / (n0 + 1e-12);
			}
	/* Position 0 is the identity. */
	for (i = 0; i < RH * RDH; i++)
		assert(x[i] == y[i]);
	/* The same q (k) at every position, then score(m, n) vs score(m+s, n+s). */
	for (i = 0; i < RDH; i++) {
		q0[i] = (ann_real)r1b_rope_rand();
		k0[i] = (ann_real)r1b_rope_rand();
	}
	for (t = 0; t < RT; t++)
		for (i = 0; i < RDH; i++) {
			qr[t * RDH + i] = q0[i];
			kr[t * RDH + i] = k0[i];
		}
	assert(attn_qk_forward(qr, RDH, RT, RT, 1, RDH, 0, 1, 10000.0f, NULL) == 0);
	assert(attn_qk_forward(kr, RDH, RT, RT, 1, RDH, 0, 1, 10000.0f, NULL) == 0);
	for (m = 0; m < 8; m++)
		for (n = 0; n <= m; n++) {
			double s0 = 0.0;
			int sh;

			for (i = 0; i < RDH; i++)
				s0 += (double)qr[m * RDH + i] * kr[n * RDH + i];
			for (sh = 1; m + sh < RT; sh += 7) {
				double s1 = 0.0;

				for (i = 0; i < RDH; i++)
					s1 += (double)qr[(m + sh) * RDH + i]
					    * kr[(n + sh) * RDH + i];
				if (fabs(s1 - s0) > wrel)
					wrel = fabs(s1 - s0);
			}
		}
	/* QK-norm alone: every head at RMS 1, r its old RMS. */
	for (i = 0; i < RT * RH * RDH; i++)
		y[i] = x[i];
	assert(attn_qk_forward(y, RH * RDH, RT, RT, RH, RDH, 1, 0, 10000.0f, r) == 0);
	for (t = 0; t < RT * RH; t++) {
		double ss = 0.0;
		double s0 = 0.0;

		for (i = 0; i < RDH; i++) {
			ss += (double)y[t * RDH + i] * y[t * RDH + i];
			s0 += (double)x[t * RDH + i] * x[t * RDH + i];
		}
		if (fabs(sqrt(ss / RDH) - 1.0) > wrms)
			wrms = fabs(sqrt(ss / RDH) - 1.0);
		assert(fabs(r[t] - sqrt(s0 / RDH)) < 1e-4);
	}
	printf("  rope: pair norm rel err %.2e, |score(m,n)-score(m+s,n+s)| %.2e, "
	    "qk-norm |rms-1| %.2e\n", worst, wrel, wrms);
	assert(worst < 1e-5);
	assert(wrel < 1e-4);
	assert(wrms < 1e-5);
}

static double r1b_rope_loss(attn *a, const mat *x, const mat *w, mat *out,
	attn_cache *c)
{
	double s = 0.0;
	int i;

	assert(attn_mha_forward_cache(out, a, x, 1, c) == 0);
	assert(mat_ensure_host(out) == 0);
	for (i = 0; i < out->rows * out->cols; i++)
		s += (double)out->data[i] * w->data[i];
	return s;
}

/* Central differences on a few entries of p against the analytic g. */
static double r1b_rope_fd(attn *a, mat *p, const mat *g, const mat *x,
	const mat *w, mat *out, attn_cache *c)
{
	const double eps = 1e-2;
	double worst = 0.0;
	int k;

	for (k = 0; k < 12; k++) {
		int i = (k * 977 + 13) % (p->rows * p->cols);
		ann_real keep = p->data[i];
		double lp;
		double lm;
		double num;
		double err;

		p->data[i] = (ann_real)(keep + eps);
		mat_host_dirty(p);
		lp = r1b_rope_loss(a, x, w, out, c);
		p->data[i] = (ann_real)(keep - eps);
		mat_host_dirty(p);
		lm = r1b_rope_loss(a, x, w, out, c);
		p->data[i] = keep;
		mat_host_dirty(p);
		num = (lp - lm) / (2.0 * eps);
		err = fabs(num - g->data[i]) / (fabs(num) + fabs(g->data[i]) + 1e-2);
		if (err > worst)
			worst = err;
	}
	return worst;
}

static void r1b_rope_gradcheck(void)
{
	enum { GT = 7 };
	attn *a;
	attn_cache *c;
	mat *x;
	mat *w;
	mat *out;
	mat *dx;
	double e[5];
	int i;

	r1b_rope_recipe(1, 1);
	srand(77);
	a = attn_create();
	assert(a && a->rope && a->qk_norm && a->rope_theta == 100000.0f);
	/* Larger weights than the init: O(1) scores give the softmax a real slope. */
	r1b_rope_fill(a->wq, 0.4);
	r1b_rope_fill(a->wk, 0.4);
	r1b_rope_fill(a->wv, 0.3);
	r1b_rope_fill(a->wo, 0.3);
	x = mat_create(GT, LM_D_MODEL);
	w = mat_create(GT, LM_D_MODEL);
	out = mat_create(GT, LM_D_MODEL);
	dx = mat_create(GT, LM_D_MODEL);
	c = attn_cache_create(GT, a->n_heads, a->d_head);
	assert(x && w && out && dx && c);
	r1b_rope_fill(x, 1.0);
	r1b_rope_fill(w, 1.0);
	attn_zero_grad(a);
	(void)r1b_rope_loss(a, x, w, out, c);
	assert(attn_mha_backward(dx, w, a, c) == 0);
	assert(mat_ensure_host(dx) == 0 && mat_ensure_host(a->dwq) == 0
	    && mat_ensure_host(a->dwk) == 0 && mat_ensure_host(a->dwv) == 0
	    && mat_ensure_host(a->dwo) == 0);
	e[0] = r1b_rope_fd(a, x, dx, x, w, out, c);
	e[1] = r1b_rope_fd(a, a->wq, a->dwq, x, w, out, c);
	e[2] = r1b_rope_fd(a, a->wk, a->dwk, x, w, out, c);
	e[3] = r1b_rope_fd(a, a->wv, a->dwv, x, w, out, c);
	e[4] = r1b_rope_fd(a, a->wo, a->dwo, x, w, out, c);
	printf("  rope+qk-norm gradcheck rel err: x %.2e wq %.2e wk %.2e "
	    "wv %.2e wo %.2e\n", e[0], e[1], e[2], e[3], e[4]);
	for (i = 0; i < 5; i++)
		assert(e[i] < 2e-2);
	attn_cache_free(&c);
	mat_free(&x);
	mat_free(&w);
	mat_free(&out);
	mat_free(&dx);
	attn_free(&a);
	r1b_rope_recipe(0, 0);
}

/* Packed B x T rows == B single sequences (pos = row % T), forward and backward. */
static void r1b_rope_packed(void)
{
	enum { PB = 3, PT = 5 };
	attn *a;
	attn *a1;
	attn_pcache *pc;
	attn_cache *c;
	mat *x;
	mat *dout;
	mat *out;
	mat *dx;
	mat *xs;
	mat *ds;
	mat *os;
	mat *dxs;
	double wf = 0.0;
	double wb = 0.0;
	double ww = 0.0;
	int b;
	int i;
	int D;

	r1b_rope_recipe(1, 1);
	srand(78);
	a = attn_create();
	a1 = attn_create();
	assert(a && a1);
	D = LM_D_MODEL;
	r1b_rope_fill(a->wq, 0.4);
	r1b_rope_fill(a->wk, 0.4);
	memcpy(a1->wq->data, a->wq->data, (size_t)D * D * sizeof(ann_real));
	memcpy(a1->wk->data, a->wk->data, (size_t)D * D * sizeof(ann_real));
	memcpy(a1->wv->data, a->wv->data, (size_t)D * D * sizeof(ann_real));
	memcpy(a1->wo->data, a->wo->data, (size_t)D * D * sizeof(ann_real));
	x = mat_create(PB * PT, D);
	dout = mat_create(PB * PT, D);
	out = mat_create(PB * PT, D);
	dx = mat_create(PB * PT, D);
	xs = mat_create(PT, D);
	ds = mat_create(PT, D);
	os = mat_create(PT, D);
	dxs = mat_create(PT, D);
	pc = attn_pcache_create(PB, PT, a->n_heads, a->d_head);
	c = attn_cache_create(PT, a->n_heads, a->d_head);
	assert(x && dout && out && dx && xs && ds && os && dxs && pc && c);
	r1b_rope_fill(x, 1.0);
	r1b_rope_fill(dout, 1.0);
	attn_zero_grad(a);
	attn_zero_grad(a1);
	assert(attn_mha_forward_packed(out, a, x, pc) == 0);
	assert(attn_mha_backward_packed(dx, dout, a, pc) == 0);
	assert(mat_ensure_host(out) == 0 && mat_ensure_host(dx) == 0);
	for (b = 0; b < PB; b++) {
		memcpy(xs->data, x->data + (size_t)b * PT * D,
		    (size_t)PT * D * sizeof(ann_real));
		memcpy(ds->data, dout->data + (size_t)b * PT * D,
		    (size_t)PT * D * sizeof(ann_real));
		mat_host_dirty(xs);
		mat_host_dirty(ds);
		assert(attn_mha_forward_cache(os, a1, xs, 1, c) == 0);
		assert(attn_mha_backward(dxs, ds, a1, c) == 0);
		assert(mat_ensure_host(os) == 0 && mat_ensure_host(dxs) == 0);
		for (i = 0; i < PT * D; i++) {
			double d0 = fabs(os->data[i] - out->data[b * PT * D + i]);
			double d1 = fabs(dxs->data[i] - dx->data[b * PT * D + i]);

			if (d0 > wf)
				wf = d0;
			if (d1 > wb)
				wb = d1;
		}
	}
	assert(mat_ensure_host(a->dwq) == 0 && mat_ensure_host(a1->dwq) == 0
	    && mat_ensure_host(a->dwk) == 0 && mat_ensure_host(a1->dwk) == 0);
	for (i = 0; i < D * D; i++) {
		double d0 = fabs(a->dwq->data[i] - a1->dwq->data[i]);
		double d1 = fabs(a->dwk->data[i] - a1->dwk->data[i]);

		if (d0 > ww)
			ww = d0;
		if (d1 > ww)
			ww = d1;
	}
	printf("  rope+qk-norm packed vs single: out %.2e dx %.2e dWq/dWk %.2e\n",
	    wf, wb, ww);
	assert(wf < 1e-5 && wb < 1e-5 && ww < 1e-4);
	attn_pcache_free(&pc);
	attn_cache_free(&c);
	mat_free(&x);
	mat_free(&dout);
	mat_free(&out);
	mat_free(&dx);
	mat_free(&xs);
	mat_free(&ds);
	mat_free(&os);
	mat_free(&dxs);
	attn_free(&a);
	attn_free(&a1);
	r1b_rope_recipe(0, 0);
}

/* Same seed: the run1b Wo is the legacy one over sqrt(2 L); Wq is untouched. */
static void r1b_rope_wo_init(void)
{
	attn *a0;
	attn *a1;
	double s = 1.0 / sqrt(2.0 * LM_N_BLOCKS);
	int i;

	srand(5);
	a0 = attn_create();
	r1b_rope_recipe(1, 1);
	srand(5);
	a1 = attn_create();
	r1b_rope_recipe(0, 0);
	assert(a0 && a1 && !a0->rope && !a0->qk_norm);
	for (i = 0; i < LM_D_MODEL * LM_D_MODEL; i++) {
		assert(a1->wq->data[i] == a0->wq->data[i]);
		assert(fabs(a1->wo->data[i] - a0->wo->data[i] * s)
		    <= 1e-7 * fabs(a0->wo->data[i]) + 1e-12);
	}
	attn_free(&a0);
	attn_free(&a1);
}

static void test_r1b_rope(void)
{
	r1b_rope_props();
	r1b_rope_gradcheck();
	r1b_rope_packed();
	r1b_rope_wo_init();
}
