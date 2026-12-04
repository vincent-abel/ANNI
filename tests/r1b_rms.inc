/* run1b seam: CPU tests of worker rms (included by test_ann.c). */

/* Deterministic values in [-1, 1) without touching rand()'s sequence. */
static double rms_t_rand(unsigned *s)
{
	*s = *s * 1103515245u + 12345u;
	return (double)((*s >> 8) & 0xffffu) / 32768.0 - 1.0;
}

static void rms_t_fill(mat *m, unsigned seed, double scale, double shift)
{
	int t;
	int j;

	for (t = 0; t < m->rows; t++)
		for (j = 0; j < m->cols; j++)
			mat_set(m, t, j, shift + scale * rms_t_rand(&seed));
}

static void rms_t_set_arch(int rmsnorm)
{
	lm_arch a = {0, 0, 0, 0, 0, 100000.0f};

	a.rmsnorm = rmsnorm;
	lm_arch_force(&a);
}

/* L = sum w * RMSNorm(x), in double from the stored outputs. */
static double rms_t_loss(const mat *x, layernorm *ln, const mat *w)
{
	mat *y;
	double l = 0.0;
	int t;
	int j;

	y = mat_create(x->rows, x->cols);
	assert(y);
	for (t = 0; t < x->rows; t++)
		for (j = 0; j < x->cols; j++)
			mat_set(y, t, j, mat_get(x, t, j));
	assert(layernorm_forward(y, ln) == 0);
	for (t = 0; t < x->rows; t++)
		for (j = 0; j < x->cols; j++)
			l += (double)mat_get(w, t, j) * (double)mat_get(y, t, j);
	mat_free(&y);
	return l;
}

/* Forward against y = gamma * x / sqrt(mean(x^2) + eps); beta is ignored. */
static void test_rms_forward_formula(void)
{
	const int T = 5;
	const int d = LM_D_MODEL;
	layernorm *ln;
	ln_cache *c;
	mat *x;
	mat *y;
	mat *y2;
	unsigned s = 99u;
	double worst = 0.0;
	int t;
	int j;

	rms_t_set_arch(1);
	ln = layernorm_create();
	assert(ln && ln->rms == 1);
	for (j = 0; j < d; j++)
		ln->gamma->data[j] = 1.0 + 0.5 * rms_t_rand(&s);
	x = mat_create(T, d);
	y = mat_create(T, d);
	y2 = mat_create(T, d);
	c = ln_cache_create(T);
	assert(x && y && y2 && c);
	/* A non-zero mean: LayerNorm would remove it, RMSNorm must not. */
	rms_t_fill(x, 7u, 2.0, 0.75);
	assert(layernorm_forward_into(y, x, ln, c) == 0);
	for (t = 0; t < T; t++)
		for (j = 0; j < d; j++)
			mat_set(y2, t, j, mat_get(x, t, j));
	/* beta is not part of RMSNorm: a non-zero one must change nothing. */
	vec_fill(ln->beta, 0.7);
	assert(layernorm_forward(y2, ln) == 0);
	vec_fill(ln->beta, 0.0);
	for (t = 0; t < T; t++) {
		double ss = 0.0;
		double inv;

		for (j = 0; j < d; j++)
			ss += (double)mat_get(x, t, j) * (double)mat_get(x, t, j);
		inv = 1.0 / sqrt(ss / (double)d + 1e-5);
		assert(fabs(c->inv_std->data[t] - inv) <= 1e-6 * inv);
		for (j = 0; j < d; j++) {
			double ref = ln->gamma->data[j] * mat_get(x, t, j) * inv;
			double e = fabs(mat_get(y, t, j) - ref);

			if (e > worst)
				worst = e;
			assert(mat_get(y2, t, j) == mat_get(y, t, j));
		}
	}
	printf("  rms forward: max |y - formula| = %.2e\n", worst);
	assert(worst < 1e-5);
	ln_cache_free(&c);
	mat_free(&x);
	mat_free(&y);
	mat_free(&y2);
	layernorm_free(&ln);
	rms_t_set_arch(0);
}

/*
** Finite-difference check of dx and dgamma for L = sum w * RMSNorm(x);
** beta and dbeta stay exactly zero, and backward_add adds the same dx.
*/
static void test_rms_gradcheck(void)
{
	const int T = 3;
	const int d = LM_D_MODEL;
	const double h = 1e-2;
	layernorm *ln;
	ln_cache *c;
	mat *x;
	mat *y;
	mat *w;
	mat *dx;
	mat *acc;
	mat *tmp;
	vec *dg;
	unsigned s = 5u;
	double ex = 0.0;
	double eg = 0.0;
	int t;
	int j;

	rms_t_set_arch(1);
	ln = layernorm_create();
	assert(ln && ln->rms);
	for (j = 0; j < d; j++)
		ln->gamma->data[j] = 1.0 + 0.5 * rms_t_rand(&s);
	x = mat_create(T, d);
	y = mat_create(T, d);
	w = mat_create(T, d);
	dx = mat_create(T, d);
	acc = mat_create(T, d);
	tmp = mat_create(T, d);
	dg = vec_create(d);
	c = ln_cache_create(T);
	assert(x && y && w && dx && acc && tmp && dg && c);
	rms_t_fill(x, 11u, 1.5, 0.3);
	rms_t_fill(w, 13u, 1.0, 0.0);
	layernorm_zero_grad(ln);
	assert(layernorm_forward_into(y, x, ln, c) == 0);
	assert(layernorm_backward(dx, w, ln, c) == 0);
	for (j = 0; j < d; j++)
		dg->data[j] = ln->dgamma->data[j];
	for (j = 0; j < d; j++) {
		assert(ln->beta->data[j] == 0.0f);
		assert(ln->dbeta->data[j] == 0.0f);
	}
	for (t = 0; t < T; t++) {
		for (j = 0; j < d; j++) {
			ann_real saved = mat_get(x, t, j);
			double lp;
			double lm;
			double num;
			double e;

			mat_set(x, t, j, saved + h);
			lp = rms_t_loss(x, ln, w);
			mat_set(x, t, j, saved - h);
			lm = rms_t_loss(x, ln, w);
			mat_set(x, t, j, saved);
			num = (lp - lm) / (2.0 * h);
			e = fabs(num - mat_get(dx, t, j));
			if (e > ex)
				ex = e;
			assert(e < 2e-3 + 1e-2 * fabs(num));
		}
	}
	for (j = 0; j < d; j++) {
		ann_real saved = ln->gamma->data[j];
		double lp;
		double lm;
		double num;
		double e;

		ln->gamma->data[j] = saved + h;
		lp = rms_t_loss(x, ln, w);
		ln->gamma->data[j] = saved - h;
		lm = rms_t_loss(x, ln, w);
		ln->gamma->data[j] = saved;
		num = (lp - lm) / (2.0 * h);
		e = fabs(num - dg->data[j]);
		if (e > eg)
			eg = e;
		assert(e < 2e-3 + 1e-2 * fabs(num));
	}
	printf("  rms gradcheck: max |dx - fd| = %.2e, max |dgamma - fd| = %.2e\n",
	    ex, eg);
	/* backward_add: acc + dx, and dgamma accumulates a second time. */
	rms_t_fill(acc, 17u, 1.0, 0.0);
	for (t = 0; t < T; t++)
		for (j = 0; j < d; j++)
			mat_set(tmp, t, j, mat_get(acc, t, j));
	assert(layernorm_backward_add(acc, w, ln, c, y) == 0);
	for (t = 0; t < T; t++)
		for (j = 0; j < d; j++)
			assert(fabs(mat_get(acc, t, j) - mat_get(tmp, t, j)
			    - mat_get(dx, t, j)) < 1e-5);
	for (j = 0; j < d; j++) {
		assert(fabs(ln->dgamma->data[j] - 2.0 * dg->data[j])
		    < 1e-5 + 1e-5 * fabs(dg->data[j]));
		assert(ln->dbeta->data[j] == 0.0f);
	}
	ln_cache_free(&c);
	mat_free(&x);
	mat_free(&y);
	mat_free(&w);
	mat_free(&dx);
	mat_free(&acc);
	mat_free(&tmp);
	vec_free(&dg);
	layernorm_free(&ln);
	rms_t_set_arch(0);
}

/*
** Whole model: every norm of an RMSNorm LM is in RMS mode, training lowers
** the loss, and every beta stays exactly zero (no gradient reaches it).
*/
static void test_rms_lm(void)
{
	lm *model;
	layernorm *ln;
	int ids[LM_MAX_CTX];
	int n;
	int i;
	int j;
	double before;
	double after;

	rms_t_set_arch(1);
	srand(3);
	model = lm_create();
	assert(model);
	for (i = 0; i < model->tr->n_blocks; i++)
		assert(model->tr->blocks[i].ln1->rms
		    && model->tr->blocks[i].ln2->rms);
	if (model->ln_f)
		assert(model->ln_f->rms);
	n = tokenize_encode("hello", ids, LM_MAX_CTX);
	assert(n >= 2);
	before = lm_nll(model, ids, n);
	after = lm_train_steps(model, "hello", 15, 0.001);
	printf("  rms lm: nll %.4f -> %.4f\n", before, after);
	assert(after < before);
	for (i = 0; i < model->tr->n_blocks; i++) {
		for (j = 0; j < LM_D_MODEL; j++) {
			ln = model->tr->blocks[i].ln1;
			assert(ln->beta->data[j] == 0.0f);
			assert(ln->dbeta->data[j] == 0.0f);
			ln = model->tr->blocks[i].ln2;
			assert(ln->beta->data[j] == 0.0f);
			assert(ln->dbeta->data[j] == 0.0f);
		}
	}
	lm_free(&model);
	rms_t_set_arch(0);
	/* The legacy recipe is back: a new norm is a LayerNorm again. */
	ln = layernorm_create();
	assert(ln && ln->rms == 0);
	layernorm_free(&ln);
}

static void test_r1b_rms(void)
{
	test_rms_forward_formula();
	test_rms_gradcheck();
	test_rms_lm();
}
