/* run1b seam: CPU tests of worker opt (included by test_ann.c). */
#include "lm_serialize.h"

#define R1B_OPT_N	32	/* tokens per training window */

/* Eigenvalues of the symmetric n x n a (destroyed) into ev, by Jacobi. */
static void r1b_opt_jacobi(double *a, int n, double *ev)
{
	int sweep;
	int p;
	int q;
	int k;

	for (sweep = 0; sweep < 60; sweep++) {
		double off = 0.0;

		for (p = 0; p < n; p++)
			for (q = p + 1; q < n; q++)
				off += a[p * n + q] * a[p * n + q];
		if (off < 1e-22)
			break;
		for (p = 0; p < n; p++)
			for (q = p + 1; q < n; q++) {
				double apq = a[p * n + q];
				double th;
				double t;
				double c;
				double s;

				if (fabs(apq) < 1e-300)
					continue;
				th = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
				t = (th >= 0.0 ? 1.0 : -1.0)
				    / (fabs(th) + sqrt(th * th + 1.0));
				c = 1.0 / sqrt(t * t + 1.0);
				s = t * c;
				for (k = 0; k < n; k++) {
					double akp = a[k * n + p];
					double akq = a[k * n + q];

					a[k * n + p] = c * akp - s * akq;
					a[k * n + q] = s * akp + c * akq;
				}
				for (k = 0; k < n; k++) {
					double apk = a[p * n + k];
					double aqk = a[q * n + k];

					a[p * n + k] = c * apk - s * aqk;
					a[q * n + k] = s * apk + c * aqk;
				}
			}
	}
	for (p = 0; p < n; p++)
		ev[p] = a[p * n + p];
}

/*
** The quintic Newton-Schulz output has every singular value in its known
** band. f(x) = a x + b x^3 + c x^5 does not converge to 1, it cycles in
** about [0.68, 1.20] (f(1.05) = 0.682, f(0.58) = 1.199), the "0.7 to 1.2"
** band; BF16 GEMM inputs add about 1%, so the check is [0.65, 1.25] on
** the singular values (eigenvalues of O O^T on the smaller side). The
** normalized input sits far below it (sigma_max <= 0.4, sigma_min ~0.1),
** so passing means the iteration did orthogonalize. Both orientations, so
** the transpose branch is covered.
*/
static void test_r1b_opt_newton_schulz(void)
{
	int shapes[2][2] = { { 16, 48 }, { 48, 16 } };
	int sh;

	srand(41);
	for (sh = 0; sh < 2; sh++) {
		int r = shapes[sh][0];
		int c = shapes[sh][1];
		int s = r < c ? r : c;
		int l = r < c ? c : r;
		ann_real *x = malloc((size_t)r * c * sizeof(ann_real));
		ann_real *o = malloc((size_t)r * c * sizeof(ann_real));
		double *g = malloc((size_t)s * s * sizeof(double));
		double ev[64];
		double lo = 1e9;
		double hi = -1e9;
		int i;
		int j;
		int k;

		assert(x && o && g);
		for (k = 0; k < r * c; k++)
			x[k] = (ann_real)((double)rand() / RAND_MAX - 0.5);
		assert(lm_muon_newton_schulz(x, o, r, c) == 0);
		/* G = O O^T when r <= c, else O^T O: s x s either way. */
		for (i = 0; i < s; i++)
			for (j = 0; j < s; j++) {
				double acc = 0.0;

				for (k = 0; k < l; k++)
					acc += r <= c
					    ? (double)o[i * c + k] * o[j * c + k]
					    : (double)o[k * c + i] * o[k * c + j];
				g[i * s + j] = acc;
			}
		r1b_opt_jacobi(g, s, ev);
		for (i = 0; i < s; i++) {
			if (ev[i] < lo)
				lo = ev[i];
			if (ev[i] > hi)
				hi = ev[i];
		}
		printf("  r1b_opt: Newton-Schulz %dx%d singular values %.3f..%.3f\n",
		    r, c, sqrt(lo > 0.0 ? lo : 0.0), sqrt(hi));
		fflush(stdout);
		assert(lo >= 0.65 * 0.65 && hi <= 1.25 * 1.25);
		free(x);
		free(o);
		free(g);
	}
}

/*
** Stochastic rounding is unbiased: the mean of many roundings of one value
** is that value (RNE would be off by up to half an ulp), and an update far
** below the BF16 ulp still moves the weight by its expected amount.
*/
static void test_r1b_opt_sr_unbiased(void)
{
	const float xs[3] = { 1.00123f, -3.3333f, 0.0007771f };
	int t;
	int i;

	for (t = 0; t < 3; t++) {
		double sum = 0.0;
		double ulp;
		float x = xs[t];

		ulp = ldexp(1.0, ilogb(x) - 7);
		for (i = 0; i < 200000; i++) {
			float r = r1b_bf16_sr(x, r1b_sr_hash(7u, (unsigned)t,
			    (unsigned)i));

			/* Each result is one of the two neighbouring BF16s. */
			assert(fabs((double)r - x) < ulp);
			assert(r1b_bf16_rne(r) == r);
			sum += r;
		}
		assert(fabs(sum / 200000.0 - x) < 0.01 * ulp);
	}
	/* 1000 updates of -1e-5 on 1.0 (ulp 2^-7): RNE never moves it. */
	{
		double mean = 0.0;
		int k;

		for (k = 0; k < 64; k++) {
			float w = 1.0f;

			for (i = 0; i < 1000; i++)
				w = r1b_bf16_sr(w - 1e-5f, r1b_sr_hash(3u,
				    (unsigned)i, (unsigned)k));
			mean += w;
		}
		mean /= 64.0;
		printf("  r1b_opt: SR mean after 1000 x -1e-5 from 1.0: %.5f (expect 0.99)\n",
		    mean);
		fflush(stdout);
		assert(fabs(mean - 0.99) < 2e-3);
		assert(r1b_bf16_rne(1.0f - 1e-5f) == 1.0f);
	}
}

static void r1b_opt_ids(int *ids, int shift)
{
	int j;

	for (j = 0; j < R1B_OPT_N; j++)
		ids[j] = 'a' + (j * 5 + shift) % 13;
}

/* One step on window `shift`: forward, loss, backward, optimizer. */
static double r1b_opt_step(lm *m, lm_adam *opt, lm_cache *c, mat *dh,
	int shift, double lr)
{
	int ids[R1B_OPT_N];
	double ce = 0.0;

	r1b_opt_ids(ids, shift);
	lm_adam_zero_grad(m);
	assert(lm_forward_cache(m, ids, R1B_OPT_N, c) == 0);
	assert(lm_loss_backward(m, c, ids, R1B_OPT_N, dh, &ce) == 0);
	assert(lm_backward(m, dh, c) == 0);
	lm_adam_step_scaled(opt, lr, 1.0 / (R1B_OPT_N - 1));
	return ce;
}

/* Muon (with BF16 masters) trains the small model: the loss falls. */
static void test_r1b_opt_muon_trains(void)
{
	lm *m;
	lm_adam *opt;
	lm_cache *c;
	mat *dh;
	double first = 0.0;
	double last = 0.0;
	int s;
	int i;
	int n_muon = 0;

	srand(5);
	m = lm_create();
	opt = lm_adam_create(m);
	c = lm_cache_create(R1B_OPT_N);
	dh = mat_create(R1B_OPT_N, LM_D_MODEL);
	assert(m && opt && c && dh);
	opt->weight_decay = 0.01;
	opt->grad_clip = 1.0;
	lm_adam_set_muon(opt, 1);
	lm_adam_set_bf16_master(opt, 1);
	for (i = 0; i < opt->n_segs; i++)
		n_muon += opt->segs[i].muon;
	assert(n_muon == 6 * m->tr->n_blocks);
	for (s = 0; s < 50; s++) {
		double ce = r1b_opt_step(m, opt, c, dh, s % 4, 3e-3);

		if (s < 5)
			first += ce / 5.0;
		if (s >= 45)
			last += ce / 5.0;
	}
	printf("  r1b_opt: Muon + BF16 master, CPU, loss %.4f -> %.4f over 50 steps\n",
	    first, last);
	fflush(stdout);
	assert(last < first - 0.5);
	/* Every weight holds a BF16 value; Muon slots keep v at 0. */
	for (i = 0; i < opt->n_segs; i++) {
		const lm_adam_seg *s = &opt->segs[i];
		const ann_real *pw = s->w ? s->w->data : s->wv->data;
		int k;

		for (k = 0; k < s->n; k++)
			assert(r1b_bf16_rne(pw[k]) == pw[k]);
		if (opt->segs[i].muon)
			assert(opt->v[opt->segs[i].off] == 0.0f);
	}
	lm_cache_free(&c);
	mat_free(&dh);
	lm_adam_free(&opt);
	lm_free(&m);
}

/*
** Two steps, checkpoint, load, two more steps equals four steps: weights
** and the m / v slots (Muon momentum in m) bit for bit.
*/
static void test_r1b_opt_resume(void)
{
	char path[64];
	lm *a;
	lm *b;
	lm_adam *oa;
	lm_adam *ob = NULL;
	lm_cache *c;
	mat *dh;
	int ep = 0;
	int st = 0;
	int s;
	int i;

	snprintf(path, sizeof(path), "/tmp/test_r1b_opt_%ld.bin",
	    (long)time(NULL) ^ (long)clock());
	srand(9);
	a = lm_create();
	oa = lm_adam_create(a);
	c = lm_cache_create(R1B_OPT_N);
	dh = mat_create(R1B_OPT_N, LM_D_MODEL);
	assert(a && oa && c && dh);
	oa->weight_decay = 0.1;
	lm_adam_set_muon(oa, 1);
	lm_adam_set_bf16_master(oa, 1);
	for (s = 0; s < 2; s++)
		r1b_opt_step(a, oa, c, dh, s, 2e-3);
	assert(lm_save_checkpoint(a, oa, 0, 2, path) == 0);
	b = lm_load_checkpoint(path, &ob, &ep, &st);
	remove(path);
	assert(b && ob && ob->t == 2);
	ob->weight_decay = 0.1;
	lm_adam_set_muon(ob, 1);
	lm_adam_set_bf16_master(ob, 1);
	for (s = 2; s < 4; s++) {
		r1b_opt_step(a, oa, c, dh, s, 2e-3);
		r1b_opt_step(b, ob, c, dh, s, 2e-3);
	}
	assert(oa->n == ob->n);
	for (i = 0; i < oa->n_segs; i++) {
		const lm_adam_seg *sa = &oa->segs[i];
		const lm_adam_seg *sb = &ob->segs[i];
		const ann_real *pa = sa->w ? sa->w->data : sa->wv->data;
		const ann_real *pb = sb->w ? sb->w->data : sb->wv->data;
		int k;

		for (k = 0; k < sa->n; k++)
			assert(pa[k] == pb[k]);
	}
	for (i = 0; i < oa->n; i++) {
		assert(oa->m[i] == ob->m[i]);
		assert(oa->v[i] == ob->v[i]);
	}
	printf("  r1b_opt: Muon checkpoint resume (2 + 2 steps == 4) bit-identical\n");
	lm_cache_free(&c);
	mat_free(&dh);
	lm_adam_free(&oa);
	lm_adam_free(&ob);
	lm_free(&a);
	lm_free(&b);
}

/*
** Both options off (and Muon switched on then off again) leave AdamW as it
** was: same weights as a hand-written AdamW over the slots.
*/
static void test_r1b_opt_legacy(void)
{
	lm *m;
	lm_adam *opt;
	lm_cache *c;
	mat *dh;
	float *w0;
	float *gsave;
	int ids[R1B_OPT_N];
	int i;

	srand(13);
	m = lm_create();
	opt = lm_adam_create(m);
	c = lm_cache_create(R1B_OPT_N);
	dh = mat_create(R1B_OPT_N, LM_D_MODEL);
	assert(m && opt && c && dh);
	lm_adam_set_muon(opt, 1);
	lm_adam_set_muon(opt, 0);
	opt->weight_decay = 0.05;
	assert(opt->n_adam == opt->n);
	for (i = 0; i < opt->n_segs; i++)
		assert(opt->segs[i].doff == opt->segs[i].off);
	w0 = malloc((size_t)opt->n * sizeof(float));
	gsave = malloc((size_t)opt->n * sizeof(float));
	assert(w0 && gsave);
	r1b_opt_ids(ids, 1);
	lm_adam_zero_grad(m);
	assert(lm_forward_cache(m, ids, R1B_OPT_N, c) == 0);
	assert(lm_loss_backward(m, c, ids, R1B_OPT_N, dh, NULL) == 0);
	assert(lm_backward(m, dh, c) == 0);
	for (i = 0; i < opt->n_segs; i++) {
		const lm_adam_seg *s = &opt->segs[i];
		const ann_real *pw = s->w ? s->w->data : s->wv->data;
		const ann_real *pg = s->dw ? s->dw->data : s->dwv->data;
		int k;

		for (k = 0; k < s->n; k++) {
			w0[s->off + k] = pw[k];
			gsave[s->off + k] = pg[k];
		}
	}
	lm_adam_step_scaled(opt, 1e-3, 0.5);
	/* The host loop's own expressions and float stores, step t = 1. */
	for (i = 0; i < opt->n_segs; i++) {
		const lm_adam_seg *s = &opt->segs[i];
		const ann_real *pw = s->w ? s->w->data : s->wv->data;
		int k;

		for (k = 0; k < s->n; k++) {
			int idx = s->off + k;
			double g = gsave[idx] * 0.5;
			double bc1 = 1.0 - pow(0.9, 1.0);
			double bc2 = 1.0 - pow(0.999, 1.0);
			ann_real mm = (ann_real)(0.9 * 0.0 + (1.0 - 0.9) * g);
			ann_real vv = (ann_real)(0.999 * 0.0 + (1.0 - 0.999) * g * g);
			ann_real p = w0[idx];

			p -= 1e-3 * (mm / bc1) / (sqrt(vv / bc2) + 1e-8);
			p -= 1e-3 * 0.05 * p;
			assert(p == pw[k]);
			assert(mm == opt->m[idx] && vv == opt->v[idx]);
		}
	}
	free(w0);
	free(gsave);
	lm_cache_free(&c);
	mat_free(&dh);
	lm_adam_free(&opt);
	lm_free(&m);
}

static void test_r1b_opt(void)
{
	test_r1b_opt_newton_schulz();
	test_r1b_opt_sr_unbiased();
	test_r1b_opt_muon_trains();
	test_r1b_opt_resume();
	test_r1b_opt_legacy();
}
