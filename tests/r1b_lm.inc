/* run1b seam: CPU tests of worker lm (included by test_ann.c). */

static double r1b_vec_abs_sum(const vec *v)
{
	double s = 0.0;
	int i;

	for (i = 0; i < v->n; i++)
		s += fabs((double)v->data[i]);
	return s;
}

static void r1b_lm_arch(int final_norm, int rope)
{
	lm_arch a = { 0, 0, 0, 0, 0, 100000.0f };

	a.final_norm = final_norm;
	a.rope = rope;
	lm_arch_force(&a);
}

/* Sum over the n - 1 predicting rows of CE + coef lse^2, from the host logits. */
static double r1b_lm_loss(const lm *model, const int *ids, int n, double coef)
{
	mat *hidden;
	vec *logits;
	double loss;
	double m;
	double s;
	double lse;
	int t;
	int v;

	hidden = mat_create(n, LM_D_MODEL);
	logits = vec_create(model->vocab_size);
	assert(hidden && logits);
	assert(lm_forward(hidden, model, ids, n) == 0);
	loss = 0.0;
	for (t = 0; t < n - 1; t++) {
		assert(lm_logits_at(logits, model, hidden, t) == 0);
		m = logits->data[0];
		for (v = 1; v < logits->n; v++)
			if (logits->data[v] > m)
				m = logits->data[v];
		s = 0.0;
		for (v = 0; v < logits->n; v++)
			s += exp((double)logits->data[v] - m);
		lse = m + log(s);
		loss += lse - (double)logits->data[ids[t + 1]] + coef * lse * lse;
	}
	mat_free(&hidden);
	vec_free(&logits);
	return loss;
}

/* Analytic gradients of r1b_lm_loss into the model's grad buffers. */
static double r1b_lm_grads(lm *model, const int *ids, int n)
{
	lm_cache *c;
	mat *dh;
	double ce;

	c = lm_cache_create(n);
	dh = mat_create(n, LM_D_MODEL);
	assert(c && dh);
	lm_zero_grad(model);
	ce = -1.0;
	assert(lm_forward_cache(model, ids, n, c) == 0);
	assert(lm_loss_backward(model, c, ids, n, dh, &ce) == 0);
	assert(lm_backward(model, dh, c) == 0);
	lm_cache_free(&c);
	mat_free(&dh);
	return ce;
}

/* Central difference of r1b_lm_loss in *w against the analytic g. */
static double r1b_lm_fd(lm *model, const int *ids, int n, double coef,
	ann_real *w, double g)
{
	const double eps = 1e-2;
	double saved;
	double lp;
	double lm_;
	double num;

	saved = *w;
	*w = (ann_real)(saved + eps);
	lp = r1b_lm_loss(model, ids, n, coef);
	*w = (ann_real)(saved - eps);
	lm_ = r1b_lm_loss(model, ids, n, coef);
	*w = (ann_real)saved;
	num = (lp - lm_) / (2.0 * eps);
	return fabs(num - g) / (fabs(num) + fabs(g) + 1e-2);
}

/*
** Final norm (legacy LayerNorm): ln_f gamma / beta and its input (the last
** block's b2 adds the same value to every row of that input, so its
** gradient is the column sum of d(ln_f input)) against central differences.
*/
static void test_r1b_lm_final_norm_grad(void)
{
	lm *model;
	tblock *last;
	int ids[6];
	int n;
	int j;
	double worst;
	double e;

	r1b_lm_arch(1, 0);
	srand(61);
	model = lm_create();
	assert(model && model->ln_f);
	n = tokenize_encode("norm!", ids, 6);
	assert(n >= 4);
	/* gamma != 1 and beta != 0, so the backward through both is exercised. */
	for (j = 0; j < LM_D_MODEL; j++) {
		model->ln_f->gamma->data[j] = (ann_real)(1.0 + 0.5
		    * ((double)rand() / RAND_MAX - 0.5));
		model->ln_f->beta->data[j] = (ann_real)(0.2
		    * ((double)rand() / RAND_MAX - 0.5));
	}
	/* Larger head weights: the norm output is O(1), CE gradients get visible. */
	for (j = 0; j < model->w_head->rows * model->w_head->cols; j++)
		model->w_head->data[j] *= 20.0f;
	(void)r1b_lm_grads(model, ids, n);
	last = &model->tr->blocks[model->tr->n_blocks - 1];
	worst = 0.0;
	for (j = 0; j < 8; j++) {
		int k = (j * 13 + 3) % LM_D_MODEL;

		e = r1b_lm_fd(model, ids, n, 0.0, &model->ln_f->gamma->data[k],
		    model->ln_f->dgamma->data[k]);
		worst = e > worst ? e : worst;
		e = r1b_lm_fd(model, ids, n, 0.0, &model->ln_f->beta->data[k],
		    model->ln_f->dbeta->data[k]);
		worst = e > worst ? e : worst;
		e = r1b_lm_fd(model, ids, n, 0.0, &last->ffn->b2->data[k],
		    last->ffn->db2->data[k]);
		worst = e > worst ? e : worst;
	}
	printf("  r1b lm: final norm grad check worst rel err %.2e\n", worst);
	assert(worst < 5e-2);
	lm_free(&model);
	r1b_lm_arch(0, 0);
}

/*
** z-loss: the head bias / weight gradients of CE + coef lse^2 against
** central differences; mean_ce stays the plain CE (lm_nll) and
** lm_z_loss_last the mean z term.
*/
static void test_r1b_lm_zloss_grad(void)
{
	const double coef = 0.05;
	lm *model;
	int ids[6];
	int n;
	int j;
	double worst;
	double e;
	double ce;
	double z;
	double full;
	double plain;

	r1b_lm_arch(1, 0);
	srand(62);
	model = lm_create();
	assert(model);
	n = tokenize_encode("zloss", ids, 6);
	assert(n >= 4);
	/* Logits away from 0: lse^2 and its gradient are not negligible. */
	for (j = 0; j < model->vocab_size; j++)
		model->b_head->data[j] = (ann_real)(2.0 + 3.0
		    * ((double)rand() / RAND_MAX));
	for (j = 0; j < model->w_head->rows * model->w_head->cols; j++)
		model->w_head->data[j] *= 20.0f;
	lm_set_z_loss(coef);
	ce = r1b_lm_grads(model, ids, n);
	worst = 0.0;
	for (j = 0; j < 6; j++) {
		int v = j < n - 1 ? ids[j + 1] : (j * 41 + 7) % model->vocab_size;

		e = r1b_lm_fd(model, ids, n, coef, &model->b_head->data[v],
		    model->db_head->data[v]);
		worst = e > worst ? e : worst;
		e = r1b_lm_fd(model, ids, n, coef,
		    &model->w_head->data[(j * 7) % LM_D_MODEL
		    * model->vocab_size + v],
		    model->dw_head->data[(j * 7) % LM_D_MODEL
		    * model->vocab_size + v]);
		worst = e > worst ? e : worst;
	}
	plain = lm_nll(model, ids, n);
	full = r1b_lm_loss(model, ids, n, coef) / (double)(n - 1);
	z = lm_z_loss_last();
	printf("  r1b lm: z-loss grad check worst rel err %.2e, CE %.5f "
	    "(lm_nll %.5f), z %.5f (expected %.5f)\n", worst, ce, plain, z,
	    full - plain);
	assert(worst < 5e-2);
	assert(fabs(ce - plain) < 1e-4 * (1.0 + plain));
	assert(z > 0.0 && fabs(z - (full - plain)) < 1e-3 * (1.0 + z));
	lm_set_z_loss(0.0);
	lm_free(&model);
	r1b_lm_arch(0, 0);
}

/* z-loss 0 after a z-loss run: every gradient bit-identical to before it. */
static void test_r1b_lm_zloss_off_identical(void)
{
	lm *model;
	float *a;
	float *b;
	int ids[8];
	int n;
	int i;
	int sz;
	double ce0;
	double ce1;

	srand(63);
	model = lm_create();
	assert(model && !model->ln_f);
	n = tokenize_encode("legacy!", ids, 8);
	sz = model->dw_head->rows * model->dw_head->cols;
	a = malloc((size_t)sz * sizeof(float));
	b = malloc((size_t)sz * sizeof(float));
	assert(a && b);
	ce0 = r1b_lm_grads(model, ids, n);
	memcpy(a, model->dw_head->data, (size_t)sz * sizeof(float));
	lm_set_z_loss(0.1);
	(void)r1b_lm_grads(model, ids, n);
	lm_set_z_loss(0.0);
	ce1 = r1b_lm_grads(model, ids, n);
	memcpy(b, model->dw_head->data, (size_t)sz * sizeof(float));
	assert(ce0 == ce1);
	for (i = 0; i < sz; i++)
		assert(a[i] == b[i]);
	free(a);
	free(b);
	lm_free(&model);
}

/* Packed (B > 1) and sequential agree with the final norm and z-loss on. */
static void test_r1b_lm_packed_final_norm(void)
{
	enum { NB = 3, TT = 8 };
	lm *model;
	lm_cache *c1;
	lm_cache *cp;
	mat *dh1;
	mat *dhp;
	int ids[NB * TT];
	int b;
	double seq;
	double pack;
	double seq_g;
	double pack_g;
	double ce_s;
	double ce_p;
	double ce;

	r1b_lm_arch(1, 0);
	srand(64);
	model = lm_create();
	assert(model);
	for (b = 0; b < NB * TT; b++)
		ids[b] = 'a' + rand() % 20;
	lm_set_z_loss(0.02);
	c1 = lm_cache_create(TT);
	cp = lm_cache_create_packed(NB, TT);
	dh1 = mat_create(TT, LM_D_MODEL);
	dhp = mat_create(NB * TT, LM_D_MODEL);
	assert(c1 && cp && dh1 && dhp);
	lm_zero_grad(model);
	ce_s = 0.0;
	for (b = 0; b < NB; b++) {
		assert(lm_forward_cache(model, &ids[b * TT], TT, c1) == 0);
		assert(lm_loss_backward(model, c1, &ids[b * TT], TT, dh1,
		    &ce) == 0);
		ce_s += ce / NB;
		assert(lm_backward(model, dh1, c1) == 0);
	}
	seq = lm_grad_abs_sum(model);
	seq_g = r1b_vec_abs_sum(model->ln_f->dgamma);
	lm_zero_grad(model);
	assert(lm_forward_cache_packed(model, ids, NB, TT, cp) == 0);
	assert(lm_loss_backward_packed(model, cp, ids, NB, TT, dhp, &ce_p)
	    == 0);
	assert(lm_backward_packed(model, dhp, cp) == 0);
	pack = lm_grad_abs_sum(model);
	pack_g = r1b_vec_abs_sum(model->ln_f->dgamma);
	assert(seq > 0.0 && seq_g > 0.0);
	assert(fabs(pack - seq) <= 1e-3 * seq);
	assert(fabs(pack_g - seq_g) <= 1e-3 * seq_g);
	assert(fabs(ce_p - ce_s) <= 1e-4 * ce_s);
	lm_set_z_loss(0.0);
	lm_cache_free(&c1);
	lm_cache_free(&cp);
	mat_free(&dh1);
	mat_free(&dhp);
	lm_free(&model);
	r1b_lm_arch(0, 0);
}

/*
** RoPE on: no sinusoids. With every attention weight zero the blocks are
** position-wise, so one token repeated gives identical output rows; with
** sinusoids (legacy) the rows differ.
*/
static double r1b_lm_row_spread(int rope)
{
	lm *model;
	mat *h;
	int ids[6];
	int i;
	int t;
	int j;
	double d;

	r1b_lm_arch(0, rope);
	srand(65);
	model = lm_create();
	assert(model);
	for (i = 0; i < model->tr->n_blocks; i++) {
		tblock *bl = &model->tr->blocks[i];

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
	for (t = 0; t < 6; t++)
		ids[t] = 'q';
	h = mat_create(6, LM_D_MODEL);
	assert(h);
	assert(lm_forward(h, model, ids, 6) == 0);
	assert(mat_ensure_host(h) == 0);
	d = 0.0;
	for (t = 1; t < 6; t++)
		for (j = 0; j < LM_D_MODEL; j++)
			d += fabs((double)mat_get(h, t, j) - mat_get(h, 0, j));
	mat_free(&h);
	lm_free(&model);
	r1b_lm_arch(0, 0);
	return d;
}

static void test_r1b_lm_rope_no_posenc(void)
{
	double with_rope = r1b_lm_row_spread(1);
	double legacy = r1b_lm_row_spread(0);

	printf("  r1b lm: row spread rope %.3e, sinusoids %.3e\n", with_rope,
	    legacy);
	assert(with_rope == 0.0);
	assert(legacy > 1e-3);
}

static void test_r1b_lm(void)
{
	test_r1b_lm_final_norm_grad();
	test_r1b_lm_zloss_grad();
	test_r1b_lm_zloss_off_identical();
	test_r1b_lm_packed_final_norm();
	test_r1b_lm_rope_no_posenc();
}
