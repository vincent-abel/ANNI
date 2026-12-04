/* run1b seam: CPU tests of worker swiglu (included by test_ann.c). */

#define R1B_SW_T	5

static double r1b_sw_rand(void)
{
	return (double)rand() / (double)RAND_MAX * 2.0 - 1.0;
}

static void r1b_sw_fill(ann_real *p, int n, double scale)
{
	int i;

	for (i = 0; i < n; i++)
		p[i] = (ann_real)(r1b_sw_rand() * scale);
}

/* y = (SiLU(x Wg + bg) * (x Wu + bu)) W2 + b2, in double, from the formula. */
static void r1b_sw_reference(double *y, const mat *x, const ffn *f)
{
	const int D = LM_D_MODEL;
	const int F = LM_D_FF;
	double *h;
	int t;
	int i;
	int j;

	h = malloc((size_t)F * sizeof(double));
	assert(h);
	for (t = 0; t < x->rows; t++) {
		for (j = 0; j < F; j++) {
			double g = f->b1->data[j];
			double u = f->b1->data[F + j];

			for (i = 0; i < D; i++) {
				g += (double)x->data[t * D + i]
				    * f->w1->data[i * 2 * F + j];
				u += (double)x->data[t * D + i]
				    * f->w1->data[i * 2 * F + F + j];
			}
			h[j] = g / (1.0 + exp(-g)) * u;
		}
		for (i = 0; i < D; i++) {
			double s = f->b2->data[i];

			for (j = 0; j < F; j++)
				s += h[j] * f->w2->data[j * D + i];
			y[t * D + i] = s;
		}
	}
	free(h);
}

/* sum(FFN(x) * R): its gradient w.r.t. FFN(x) is R. */
static double r1b_sw_loss(ffn *f, const mat *x, const mat *r, ffn_cache *c,
	mat *out)
{
	double s = 0.0;
	int i;

	assert(ffn_forward_cache(out, x, f, c) == 0);
	assert(mat_ensure_host(out) == 0);
	for (i = 0; i < out->rows * out->cols; i++)
		s += (double)out->data[i] * r->data[i];
	return s;
}

/*
** Central difference at p[k] against the analytic gradient g; returns the
** error relative to max(|g|, 1e-2) (float32 forward, eps 1e-2).
*/
static double r1b_sw_fd(ffn *f, const mat *x, const mat *r, ffn_cache *c,
	mat *out, ann_real *p, int k, double g)
{
	const double eps = 1e-2;
	ann_real old = p[k];
	double lp;
	double lm;
	double num;
	double den;

	p[k] = (ann_real)(old + eps);
	lp = r1b_sw_loss(f, x, r, c, out);
	p[k] = (ann_real)(old - eps);
	lm = r1b_sw_loss(f, x, r, c, out);
	p[k] = old;
	num = (lp - lm) / (2.0 * eps);
	den = fabs(g) > 1e-2 ? fabs(g) : 1e-2;
	return fabs(num - g) / den;
}

/* Forward against the formula, every cached path, then a gradient check. */
static void test_r1b_swiglu_module(void)
{
	const int D = LM_D_MODEL;
	const int F = LM_D_FF;
	const int T = R1B_SW_T;
	ffn *f;
	ffn_cache *c;
	mat *x;
	mat *r;
	mat *out;
	mat *res;
	mat *dx;
	double *ref;
	double err;
	double worst[4];
	int i;
	int k;

	f = ffn_create();
	assert(f && f->swiglu);
	assert(f->w1->rows == D && f->w1->cols == 2 * F);
	assert(f->b1->n == 2 * F && f->db1->n == 2 * F);
	assert(f->dw1->rows == D && f->dw1->cols == 2 * F);
	assert(f->w2->rows == F && f->w2->cols == D);
	/* Larger weights than the init so the gate's nonlinearity matters. */
	r1b_sw_fill(f->w1->data, D * 2 * F, 0.3);
	r1b_sw_fill(f->b1->data, 2 * F, 0.5);
	r1b_sw_fill(f->w2->data, F * D, 0.1);
	r1b_sw_fill(f->b2->data, D, 0.1);
	c = ffn_cache_create(T);
	x = mat_create(T, D);
	r = mat_create(T, D);
	out = mat_create(T, D);
	res = mat_create(T, D);
	dx = mat_create(T, D);
	ref = malloc((size_t)T * D * sizeof(double));
	assert(c && x && r && out && res && dx && ref);
	r1b_sw_fill(x->data, T * D, 1.0);
	r1b_sw_fill(r->data, T * D, 1.0);
	r1b_sw_fill(res->data, T * D, 1.0);

	/* Cached forward against the formula. */
	r1b_sw_reference(ref, x, f);
	assert(ffn_forward_cache(out, x, f, c) == 0);
	err = 0.0;
	for (i = 0; i < T * D; i++)
		if (fabs(out->data[i] - ref[i]) > err)
			err = fabs(out->data[i] - ref[i]);
	printf("  swiglu: forward max |ffn - formula| = %.2e\n", err);
	assert(err < 1e-4);
	/* The residual-fused entry point adds res. */
	assert(ffn_forward_cache_res(out, x, f, c, res) == 0);
	for (i = 0; i < T * D; i++)
		assert(fabs(out->data[i] - (ref[i] + res->data[i])) < 1e-4);
	/* The single-sequence entry point rewrites x in place. */
	{
		mat *y = mat_create(T, D);

		assert(y);
		memcpy(y->data, x->data, (size_t)T * D * sizeof(ann_real));
		assert(ffn_forward(y, f) == 0);
		for (i = 0; i < T * D; i++)
			assert(fabs(y->data[i] - ref[i]) < 1e-4);
		mat_free(&y);
	}

	/* Analytic gradients of sum(FFN(x) * R). */
	ffn_zero_grad(f);
	(void)r1b_sw_loss(f, x, r, c, out);
	assert(ffn_backward(dx, r, f, c) == 0);
	assert(mat_ensure_host(dx) == 0);
	for (i = 0; i < 4; i++)
		worst[i] = 0.0;
	srand(7);
	for (k = 0; k < 24; k++) {
		int row = rand() % D;
		/* Alternate the gate and up halves of W1 and b1. */
		int col = rand() % F + (k & 1) * F;
		int j2 = rand() % (F * D);
		int jx = rand() % (T * D);

		err = r1b_sw_fd(f, x, r, c, out, f->w1->data, row * 2 * F + col,
		    f->dw1->data[row * 2 * F + col]);
		if (err > worst[0])
			worst[0] = err;
		err = r1b_sw_fd(f, x, r, c, out, f->b1->data, col,
		    f->db1->data[col]);
		if (err > worst[1])
			worst[1] = err;
		err = r1b_sw_fd(f, x, r, c, out, f->w2->data, j2,
		    f->dw2->data[j2]);
		if (err > worst[2])
			worst[2] = err;
		err = r1b_sw_fd(f, x, r, c, out, x->data, jx, dx->data[jx]);
		if (err > worst[3])
			worst[3] = err;
	}
	printf("  swiglu: grad check rel err w1 %.2e b1 %.2e w2 %.2e x %.2e\n",
	    worst[0], worst[1], worst[2], worst[3]);
	for (i = 0; i < 4; i++)
		assert(worst[i] < 2e-2);
	free(ref);
	mat_free(&x);
	mat_free(&r);
	mat_free(&out);
	mat_free(&res);
	mat_free(&dx);
	ffn_cache_free(&c);
	ffn_free(&f);
}

static double r1b_sw_rms(const mat *m)
{
	double s = 0.0;
	int i;

	for (i = 0; i < m->rows * m->cols; i++)
		s += (double)m->data[i] * m->data[i];
	return sqrt(s / (double)(m->rows * m->cols));
}

/*
** Init: W1 keeps its fan-in scale; any non-legacy recipe divides W2 by
** sqrt(2 L). From the same seed, the RMSNorm-only recipe (ReLU FFN) draws
** the same numbers as the legacy one, so W2 is exactly the scaled copy.
*/
static void test_r1b_swiglu_init(void)
{
	lm_arch legacy = {0, 0, 0, 0, 0, 100000.0f};
	lm_arch rms = {1, 0, 0, 0, 0, 100000.0f};
	lm_arch sw = {0, 1, 0, 0, 0, 100000.0f};
	double s = 1.0 / sqrt(2.0 * (double)LM_N_BLOCKS);
	ffn *a;
	ffn *b;
	int i;

	lm_arch_force(&legacy);
	srand(99);
	a = ffn_create();
	lm_arch_force(&rms);
	srand(99);
	b = ffn_create();
	assert(a && b && !a->swiglu && !b->swiglu);
	assert(b->w1->cols == LM_D_FF && b->b1->n == LM_D_FF);
	for (i = 0; i < a->w1->rows * a->w1->cols; i++)
		assert(a->w1->data[i] == b->w1->data[i]);
	for (i = 0; i < a->w2->rows * a->w2->cols; i++)
		assert(fabs(b->w2->data[i] - a->w2->data[i] * s) < 1e-7);
	ffn_free(&b);
	lm_arch_force(&sw);
	b = ffn_create();
	assert(b && b->swiglu);
	printf("  swiglu: init rms w1 %.4f (legacy %.4f), w2 %.4f (legacy %.4f)\n",
	    r1b_sw_rms(b->w1), r1b_sw_rms(a->w1), r1b_sw_rms(b->w2),
	    r1b_sw_rms(a->w2));
	assert(fabs(r1b_sw_rms(b->w1) / r1b_sw_rms(a->w1) - 1.0) < 0.05);
	assert(fabs(r1b_sw_rms(b->w2) / r1b_sw_rms(a->w2) - s) < 0.05 * s);
	ffn_free(&a);
	ffn_free(&b);
	lm_arch_force(&legacy);
}

/* A SwiGLU model saves and loads with its D x 2 D_FF w1: same logits. */
static void test_r1b_swiglu_checkpoint(void)
{
	const char *path = "objects/test_lm_swiglu.bin";
	lm_arch legacy = {0, 0, 0, 0, 0, 100000.0f};
	lm_arch sw = {0, 1, 0, 0, 0, 100000.0f};
	lm *a;
	lm *b;
	mat *ha;
	mat *hb;
	vec *la;
	vec *lb;
	int ids[12];
	int n = 12;
	int i;

	lm_arch_force(&sw);
	srand(31);
	a = lm_create();
	assert(a);
	assert(a->tr->blocks[0].ffn->swiglu);
	assert(a->tr->blocks[0].ffn->w1->cols == 2 * LM_D_FF);
	for (i = 0; i < n; i++)
		ids[i] = (i * 37 + 5) % LM_BYTE_VOCAB;
	assert(lm_save(a, path) == 0);
	b = lm_load(path);
	assert(b);
	assert(b->tr->blocks[0].ffn->swiglu);
	assert(b->tr->blocks[0].ffn->w1->cols == 2 * LM_D_FF);
	ha = mat_create(n, LM_D_MODEL);
	hb = mat_create(n, LM_D_MODEL);
	la = vec_create(a->vocab_size);
	lb = vec_create(b->vocab_size);
	assert(ha && hb && la && lb && a->vocab_size == b->vocab_size);
	assert(lm_forward(ha, a, ids, n) == 0);
	assert(lm_forward(hb, b, ids, n) == 0);
	assert(lm_logits_at(la, a, ha, n - 1) == 0);
	assert(lm_logits_at(lb, b, hb, n - 1) == 0);
	for (i = 0; i < la->n; i++)
		assert(la->data[i] == lb->data[i]);
	printf("  swiglu: checkpoint round trip, %d logits identical\n", la->n);
	mat_free(&ha);
	mat_free(&hb);
	vec_free(&la);
	vec_free(&lb);
	lm_free(&a);
	lm_free(&b);
	remove(path);
	lm_arch_force(&legacy);
}

static void test_r1b_swiglu(void)
{
	lm_arch legacy = {0, 0, 0, 0, 0, 100000.0f};
	lm_arch sw = {0, 1, 0, 0, 0, 100000.0f};

	lm_arch_force(&sw);
	test_r1b_swiglu_module();
	lm_arch_force(&legacy);
	test_r1b_swiglu_init();
	test_r1b_swiglu_checkpoint();
}
