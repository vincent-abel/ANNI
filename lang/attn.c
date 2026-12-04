/*
**	Attention (QKV + scaled dot-product + multi-head + causal + backward)
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "attn.h"
#include "gpu.h"
#include "gradutil.h"
#include "ops.h"
#include "resid.h"
#include "vec.h"

static double rand_w(void)
{
	/* Scale noise with width (0.02 at D=512); D=1024 needs smaller init. */
	double s = 0.02 * sqrt(512.0 / (double)LM_D_MODEL);

	return ((double)rand() / (double)RAND_MAX * 2.0 - 1.0) * s;
}

static void fill_rand(mat *m)
{
	int i;
	int n;

	if (!m || !m->data)
		return;
	n = m->rows * m->cols;
	for (i = 0; i < n; i++)
		m->data[i] = rand_w();
}

static void copy_mat(mat *dst, const mat *src)
{
	if (resid_copy(dst, src) == 0)
		return;
	if (mat_ensure_host((mat *)src) != 0 || mat_ensure_host(dst) != 0)
		return;
	memcpy(dst->data, src->data,
	    (size_t)dst->rows * (size_t)dst->cols * sizeof(ann_real));
	mat_host_dirty(dst);
}

/*
** ---- RoPE and QK-norm (host reference) --------------------------------
** Tables are read-only once built, so the OpenMP loops share them; they are
** built before any parallel region.
*/
#define ROPE_TABS	4

typedef struct	rope_tab {
	int	dh;
	float	theta;
	int	T;
	float	*cs;
	float	*sn;
} rope_tab;

static rope_tab	g_rope_tab[ROPE_TABS];
static int	g_rope_tab_rr;

const float *attn_rope_table(int T, int dh, float theta, const float **sn)
{
	rope_tab *e;
	float *cs;
	float *s;
	int half;
	int i;
	int p;

	if (T <= 0 || dh < 2 || dh % 2 || !(theta > 0.0f) || !sn)
		return NULL;
	e = NULL;
	for (i = 0; i < ROPE_TABS && !e; i++)
		if (g_rope_tab[i].cs && g_rope_tab[i].dh == dh
		    && g_rope_tab[i].theta == theta)
			e = &g_rope_tab[i];
	if (e && e->T >= T) {
		*sn = e->sn;
		return e->cs;
	}
	if (!e) {
		for (i = 0; i < ROPE_TABS && !e; i++)
			if (!g_rope_tab[i].cs)
				e = &g_rope_tab[i];
		if (!e)
			e = &g_rope_tab[(g_rope_tab_rr++) % ROPE_TABS];
	}
	half = dh / 2;
	cs = malloc((size_t)T * (size_t)half * sizeof(float));
	s = malloc((size_t)T * (size_t)half * sizeof(float));
	if (!cs || !s) {
		free(cs);
		free(s);
		return NULL;
	}
	/* Angles in double: pos * theta^(-2i/dh) reaches thousands of radians. */
	for (p = 0; p < T; p++)
		for (i = 0; i < half; i++) {
			double ang = (double)p
			    * pow((double)theta, -2.0 * (double)i / (double)dh);

			cs[p * half + i] = (float)cos(ang);
			s[p * half + i] = (float)sin(ang);
		}
	free(e->cs);
	free(e->sn);
	e->cs = cs;
	e->sn = s;
	e->dh = dh;
	e->theta = theta;
	e->T = T;
	*sn = s;
	return cs;
}

int attn_qk_forward(ann_real *x, int ld, int rows, int T, int H, int dh,
	int qk_norm, int rope, float theta, ann_real *r)
{
	const float *cs = NULL;
	const float *sn = NULL;
	int row;

	if (!x || rows <= 0 || T <= 0 || H <= 0 || dh <= 0 || ld < H * dh
	    || (qk_norm && !r))
		return -1;
	if (rope) {
		cs = attn_rope_table(T < rows ? T : rows, dh, theta, &sn);
		if (!cs)
			return -1;
	}
#ifdef _OPENMP
#pragma omp parallel for
#endif
	for (row = 0; row < rows; row++) {
		int h;
		int i;
		int half = dh / 2;
		int pos = row % T;

		for (h = 0; h < H; h++) {
			ann_real *p = x + (size_t)row * ld + h * dh;

			if (qk_norm) {
				double ss = 0.0;
				float rr;

				for (i = 0; i < dh; i++)
					ss += (double)p[i] * p[i];
				rr = (float)sqrt(ss / dh + ATTN_QK_EPS);
				r[(size_t)row * H + h] = rr;
				for (i = 0; i < dh; i++)
					p[i] = p[i] / rr;
			}
			if (rope) {
				const float *c = cs + (size_t)pos * half;
				const float *s = sn + (size_t)pos * half;

				for (i = 0; i < half; i++) {
					float x0 = p[i];
					float x1 = p[i + half];

					p[i] = x0 * c[i] - x1 * s[i];
					p[i + half] = x0 * s[i] + x1 * c[i];
				}
			}
		}
	}
	return 0;
}

int attn_qk_backward(ann_real *g, const ann_real *z, int ld, int rows,
	int T, int H, int dh, int qk_norm, int rope, float theta,
	const ann_real *r)
{
	const float *cs = NULL;
	const float *sn = NULL;
	int row;

	if (!g || rows <= 0 || T <= 0 || H <= 0 || dh <= 0 || ld < H * dh
	    || (qk_norm && (!r || !z)))
		return -1;
	if (rope) {
		cs = attn_rope_table(T < rows ? T : rows, dh, theta, &sn);
		if (!cs)
			return -1;
	}
#ifdef _OPENMP
#pragma omp parallel for
#endif
	for (row = 0; row < rows; row++) {
		int h;
		int i;
		int half = dh / 2;
		int pos = row % T;

		for (h = 0; h < H; h++) {
			ann_real *p = g + (size_t)row * ld + h * dh;

			/*
			** R is orthogonal, so mean(dy.y) of the norm's output y
			** equals mean(dz.z) of the rotated one: the norm's
			** backward runs before the inverse rotation.
			*/
			if (qk_norm) {
				const ann_real *zp = z + (size_t)row * ld + h * dh;
				double sd = 0.0;
				float m;

				for (i = 0; i < dh; i++)
					sd += (double)p[i] * zp[i];
				m = (float)(sd / dh);
				for (i = 0; i < dh; i++)
					p[i] -= zp[i] * m;
			}
			if (rope) {
				const float *c = cs + (size_t)pos * half;
				const float *s = sn + (size_t)pos * half;

				for (i = 0; i < half; i++) {
					float g0 = p[i];
					float g1 = p[i + half];

					p[i] = g0 * c[i] + g1 * s[i];
					p[i + half] = g1 * c[i] - g0 * s[i];
				}
			}
			if (qk_norm) {
				float rr = r[(size_t)row * H + h];

				for (i = 0; i < dh; i++)
					p[i] = p[i] / rr;
			}
		}
	}
	return 0;
}

/* Host QK-norm / RoPE of the q and k rows; r holds 2 x rows x H. */
static int qk_host_fwd(const attn *a, mat *q, mat *k, int T, ann_real *r)
{
	int n = q->rows;

	if (attn_qk_forward(q->data, q->cols, n, T, a->n_heads, a->d_head,
	    a->qk_norm, a->rope, a->rope_theta, r) != 0
	    || attn_qk_forward(k->data, k->cols, n, T, a->n_heads, a->d_head,
	    a->qk_norm, a->rope, a->rope_theta,
	    r ? r + (size_t)n * a->n_heads : NULL) != 0)
		return -1;
	mat_host_dirty(q);
	mat_host_dirty(k);
	return 0;
}

static int qk_host_bwd(const attn *a, mat *dq, mat *dk, const mat *q,
	const mat *k, int T, const ann_real *r)
{
	int n = dq->rows;

	if (mat_ensure_host(dq) != 0 || mat_ensure_host(dk) != 0)
		return -1;
	if (attn_qk_backward(dq->data, q->data, dq->cols, n, T, a->n_heads,
	    a->d_head, a->qk_norm, a->rope, a->rope_theta, r) != 0
	    || attn_qk_backward(dk->data, k->data, dk->cols, n, T, a->n_heads,
	    a->d_head, a->qk_norm, a->rope, a->rope_theta,
	    r ? r + (size_t)n * a->n_heads : NULL) != 0)
		return -1;
	mat_host_dirty(dq);
	mat_host_dirty(dk);
	return 0;
}

attn *attn_create(void)
{
	attn *a;

	if (LM_D_MODEL % LM_N_HEADS != 0)
		return NULL;
	if (lm_arch_cur.rope && (LM_D_HEAD % 2 != 0
	    || !(lm_arch_cur.rope_theta > 0.0f)))
		return NULL;
	a = malloc(sizeof(attn));
	if (!a)
		return NULL;
	a->n_heads = LM_N_HEADS;
	a->d_head = LM_D_HEAD;
	a->rope = lm_arch_cur.rope ? 1 : 0;
	a->qk_norm = lm_arch_cur.qk_norm ? 1 : 0;
	a->rope_theta = lm_arch_cur.rope_theta;
	a->wq = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->wk = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->wv = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->wo = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->dwq = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->dwk = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->dwv = mat_create(LM_D_MODEL, LM_D_MODEL);
	a->dwo = mat_create(LM_D_MODEL, LM_D_MODEL);
	if (!a->wq || !a->wk || !a->wv || !a->wo
	    || !a->dwq || !a->dwk || !a->dwv || !a->dwo) {
		attn_free(&a);
		return NULL;
	}
	fill_rand(a->wq);
	fill_rand(a->wk);
	fill_rand(a->wv);
	fill_rand(a->wo);
	/*
	** Every block adds its attention output to the residual stream: the
	** 1/sqrt(2 L) start keeps the stream's variance from growing with depth
	** in the run1b recipes. The legacy block keeps its init bit for bit.
	*/
	if (!lm_arch_is_legacy()) {
		double s = 1.0 / sqrt(2.0 * (double)LM_N_BLOCKS);
		int i;
		int n = a->wo->rows * a->wo->cols;

		for (i = 0; i < n; i++)
			a->wo->data[i] = (ann_real)(a->wo->data[i] * s);
	}
	attn_zero_grad(a);
	/* G1: persistent device twins for weights and grads (no-op on CPU). */
	mat_try_pin(a->wq);
	mat_try_pin(a->wk);
	mat_try_pin(a->wv);
	mat_try_pin(a->wo);
	mat_try_pin(a->dwq);
	mat_try_pin(a->dwk);
	mat_try_pin(a->dwv);
	mat_try_pin(a->dwo);
	return a;
}

void attn_free(attn **a)
{
	if (!a || !*a)
		return;
	mat_free(&(*a)->wq);
	mat_free(&(*a)->wk);
	mat_free(&(*a)->wv);
	mat_free(&(*a)->wo);
	mat_free(&(*a)->dwq);
	mat_free(&(*a)->dwk);
	mat_free(&(*a)->dwv);
	mat_free(&(*a)->dwo);
	free(*a);
	*a = NULL;
}

void attn_zero_grad(attn *a)
{
	if (!a)
		return;
	mat_zero(a->dwq);
	mat_zero(a->dwk);
	mat_zero(a->dwv);
	mat_zero(a->dwo);
}

/* lean != 0: score/head scratch only (packed per-sequence caches). */
static attn_cache *attn_cache_alloc(int T, int n_heads, int d_head, int lean)
{
	attn_cache *c;
	int h;

	if (T <= 0 || n_heads <= 0 || d_head <= 0)
		return NULL;
	c = malloc(sizeof(attn_cache));
	if (!c)
		return NULL;
	memset(c, 0, sizeof(*c));
	c->T = T;
	c->n_heads = n_heads;
	c->d_head = d_head;
	if (!lean) {
		c->x_in = mat_create(T, LM_D_MODEL);
		c->q = mat_create(T, LM_D_MODEL);
		c->k = mat_create(T, LM_D_MODEL);
		c->v = mat_create(T, LM_D_MODEL);
		c->concat = mat_create(T, LM_D_MODEL);
	}
	c->q_h = calloc((size_t)n_heads, sizeof(mat *));
	c->k_h = calloc((size_t)n_heads, sizeof(mat *));
	c->o_h = calloc((size_t)n_heads, sizeof(mat *));
	c->softmax_tmp = calloc((size_t)n_heads * (size_t)T, sizeof(ann_real));
	c->attn_w = calloc((size_t)n_heads, sizeof(mat *));
	c->v_h = calloc((size_t)n_heads, sizeof(mat *));
	if ((!lean && (!c->x_in || !c->q || !c->k || !c->v || !c->concat))
	    || !c->q_h || !c->k_h || !c->o_h || !c->softmax_tmp
	    || !c->attn_w || !c->v_h) {
		attn_cache_free(&c);
		return NULL;
	}
	/* Pin activation mats on GPU when available (no-op on CPU stub). */
	if (!lean) {
		mat_try_pin(c->x_in);
		mat_try_pin(c->q);
		mat_try_pin(c->k);
		mat_try_pin(c->v);
		mat_try_pin(c->concat);
	}
	for (h = 0; h < n_heads; h++) {
		c->attn_w[h] = mat_create(T, T);
		c->v_h[h] = mat_create(T, d_head);
		c->q_h[h] = mat_create(T, d_head);
		c->k_h[h] = mat_create(T, d_head);
		c->o_h[h] = mat_create(T, d_head);
		if (!c->attn_w[h] || !c->v_h[h]
		    || !c->q_h[h] || !c->k_h[h] || !c->o_h[h]) {
			attn_cache_free(&c);
			return NULL;
		}
	}
	return c;
}

attn_cache *attn_cache_create(int T, int n_heads, int d_head)
{
	return attn_cache_alloc(T, n_heads, d_head, 0);
}

void attn_cache_free(attn_cache **c)
{
	int h;

	if (!c || !*c)
		return;
	mat_free(&(*c)->x_in);
	mat_free(&(*c)->q);
	mat_free(&(*c)->k);
	mat_free(&(*c)->v);
	mat_free(&(*c)->concat);
	free((*c)->softmax_tmp);
	free((*c)->qk_r);
	if ((*c)->attn_w) {
		for (h = 0; h < (*c)->n_heads; h++)
			mat_free(&(*c)->attn_w[h]);
		free((*c)->attn_w);
	}
	if ((*c)->v_h) {
		for (h = 0; h < (*c)->n_heads; h++)
			mat_free(&(*c)->v_h[h]);
		free((*c)->v_h);
	}
	if ((*c)->q_h) {
		for (h = 0; h < (*c)->n_heads; h++)
			mat_free(&(*c)->q_h[h]);
		free((*c)->q_h);
	}
	if ((*c)->k_h) {
		for (h = 0; h < (*c)->n_heads; h++)
			mat_free(&(*c)->k_h[h]);
		free((*c)->k_h);
	}
	if ((*c)->o_h) {
		for (h = 0; h < (*c)->n_heads; h++)
			mat_free(&(*c)->o_h[h]);
		free((*c)->o_h);
	}
	free(*c);
	*c = NULL;
}

int attn_qkv_project(mat *q, mat *k, mat *v, const attn *a, const mat *x)
{
	if (!q || !k || !v || !a || !x)
		return -1;
	/*
	** Fused X@[Wq|Wk|Wv] when CUDA (one GemmEx). Falls back to three
	** mat_muls if pack/GEMM/split fails.
	*/
	if (gpu_available()
	    && gpu_attn_qkv_fused(q, k, v, x, a->wq, a->wk, a->wv) == 0)
		return 0;
	if (mat_mul(q, x, a->wq) != 0)
		return -1;
	if (mat_mul(k, x, a->wk) != 0)
		return -1;
	if (mat_mul(v, x, a->wv) != 0)
		return -1;
	return 0;
}

static int softmax_row(ann_real *row, int n, ann_real *tmp)
{
	vec in;
	vec out;
	int i;
	int rc;

	if (!row || !tmp || n <= 0)
		return -1;
	in.data = row;
	in.n = n;
	out.data = tmp;
	out.n = n;
	rc = vec_softmax(&out, &in);
	if (rc == 0) {
		for (i = 0; i < n; i++)
			row[i] = tmp[i];
	}
	return rc;
}

/* Softmax over every row of a T x T score block: GPU first, CPU fallback. */
static int softmax_rows_inplace(ann_real *rows, int T, ann_real *tmp)
{
	int i;

	if (gpu_softmax_rows(rows, T, T) == 0)
		return 0;
	for (i = 0; i < T; i++) {
		if (softmax_row(&rows[i * T], T, tmp) != 0)
			return -1;
	}
	return 0;
}

int attn_self(mat *out, const mat *q, const mat *k, const mat *v, int causal)
{
	int T;
	int i;
	int j;
	double scale;
	mat *scores;
	ann_real *tmp;

	if (!out || !q || !k || !v || !out->data || !q->data || !k->data || !v->data)
		return -1;
	if (q->rows != k->rows || q->rows != v->rows || q->cols != k->cols || q->cols != v->cols)
		return -1;
	if (out->rows != q->rows || out->cols != v->cols)
		return -1;
	mat_ensure_host((mat *)q);
	mat_ensure_host((mat *)k);
	mat_ensure_host((mat *)v);
	T = q->rows;
	scale = 1.0 / sqrt((double)q->cols);
	scores = mat_create(T, T);
	tmp = calloc((size_t)T, sizeof(ann_real));
	if (!scores || !tmp) {
		mat_free(&scores);
		free(tmp);
		return -1;
	}
	if (mat_mul_bt(scores, q, k) != 0) {
		mat_free(&scores);
		free(tmp);
		return -1;
	}
	(void)mat_ensure_host(scores);
	for (i = 0; i < T; i++) {
		for (j = 0; j < T; j++) {
			scores->data[i * T + j] *= scale;
			if (causal && j > i)
				scores->data[i * T + j] = -1e9;
		}
	}
	if (softmax_rows_inplace(scores->data, T, tmp) != 0) {
		mat_free(&scores);
		free(tmp);
		return -1;
	}
	if (mat_mul(out, scores, v) != 0) {
		mat_free(&scores);
		free(tmp);
		return -1;
	}
	mat_free(&scores);
	free(tmp);
	return 0;
}

static void copy_head(mat *dst, const mat *src, int head, int d_head)
{
	int t;
	int off;

	off = head * d_head;
	for (t = 0; t < src->rows; t++)
		memcpy(&dst->data[t * dst->cols],
		    &src->data[t * src->cols + off],
		    (size_t)d_head * sizeof(ann_real));
	dst->on_device = MAT_DEV_HOST;	/* host write (src already host-valid) */
}

static void write_head(mat *dst, const mat *src, int head, int d_head)
{
	int t;
	int off;

	off = head * d_head;
	for (t = 0; t < src->rows; t++)
		memcpy(&dst->data[t * dst->cols + off],
		    &src->data[t * src->cols],
		    (size_t)d_head * sizeof(ann_real));
	dst->on_device = MAT_DEV_HOST;	/* host write: twin is stale */
}

static int self_forward_cache(mat *out, const mat *q, const mat *k, const mat *v,
	int causal, mat *attn_w, ann_real *softmax_tmp)
{
	int T;
	int d;
	int i;
	int j;
	double scale;
	ann_real *row;

	if (!softmax_tmp || !out || !q || !k || !v || !attn_w)
		return -1;
	T = q->rows;
	d = q->cols;
	scale = 1.0 / sqrt((double)d);
	if (mat_mul_bt(attn_w, q, k) != 0)
		return -1;
	(void)mat_ensure_host(attn_w);
	for (i = 0; i < T; i++) {
		row = &attn_w->data[i * T];
		for (j = 0; j < T; j++) {
			row[j] *= scale;
			if (causal && j > i)
				row[j] = -1e9;
		}
	}
	if (softmax_rows_inplace(attn_w->data, T, softmax_tmp) != 0)
		return -1;
	if (mat_mul(out, attn_w, v) != 0)
		return -1;
	return 0;
}

int attn_mha(mat *out, const attn *a, const mat *x, int causal)
{
	attn_cache *c;
	int rc;

	if (!out || !a || !x)
		return -1;
	c = attn_cache_create(x->rows, a->n_heads, a->d_head);
	if (!c)
		return -1;
	rc = attn_mha_forward_cache(out, (attn *)a, x, causal, c);
	attn_cache_free(&c);
	return rc;
}

int attn_mha_forward_cache(mat *out, attn *a, const mat *x, int causal,
	attn_cache *c)
{
	int h;
	int fail;

	if (!out || !a || !x || !c)
		return -1;
	if (c->T != x->rows || !c->q_h || !c->k_h || !c->o_h || !c->softmax_tmp)
		return -1;
	c->causal = causal;
	copy_mat(c->x_in, x);
	if (attn_qkv_project(c->q, c->k, c->v, a, x) != 0)
		return -1;
	/*
	** BATCH mode leaves q/k/v device-authoritative; the per-head softmax
	** path below is host code, so pull them down once (before the OpenMP
	** region so threads never race on a D2H).
	*/
	if (mat_ensure_host(c->q) != 0 || mat_ensure_host(c->k) != 0
	    || mat_ensure_host(c->v) != 0)
		return -1;
	/* One sequence: the position of a row is its index. */
	if (a->rope || a->qk_norm) {
		if (!c->qk_r)
			c->qk_r = malloc((size_t)2 * c->T * a->n_heads
			    * sizeof(ann_real));
		if (!c->qk_r || qk_host_fwd(a, c->q, c->k, c->T, c->qk_r) != 0)
			return -1;
	}
	mat_fill(c->concat, 0.0);
	fail = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(|:fail)
#endif
	for (h = 0; h < a->n_heads; h++) {
		copy_head(c->q_h[h], c->q, h, a->d_head);
		copy_head(c->k_h[h], c->k, h, a->d_head);
		copy_head(c->v_h[h], c->v, h, a->d_head);
		if (self_forward_cache(c->o_h[h], c->q_h[h], c->k_h[h],
			c->v_h[h], causal, c->attn_w[h],
			&c->softmax_tmp[h * c->T]) != 0)
			fail = 1;
	}
	if (fail)
		return -1;
	/* BATCH leaves o_h on the device; D2H outside the OpenMP region. */
	for (h = 0; h < a->n_heads; h++) {
		if (mat_ensure_host(c->o_h[h]) != 0)
			return -1;
		write_head(c->concat, c->o_h[h], h, a->d_head);
	}
	/* Host wrote concat (mat_fill may have marked its twin current). */
	mat_host_dirty(c->concat);
	if (mat_mul(out, c->concat, a->wo) != 0)
		return -1;
	return 0;
}

static void softmax_bwd_row(const ann_real *y, const ann_real *dy, ann_real *dx, int n)
{
	int i;
	double sum;

	sum = 0.0;
	for (i = 0; i < n; i++)
		sum += y[i] * dy[i];
	for (i = 0; i < n; i++)
		dx[i] = y[i] * (dy[i] - sum);
}

int attn_mha_backward(mat *dx, const mat *dout, attn *a, const attn_cache *c)
{
	mat *dconcat;
	mat *dq;
	mat *dk;
	mat *dv;
	mat *dq_h;
	mat *dk_h;
	mat *dv_h;
	mat *do_h;
	mat *dscores;
	mat *tmp;
	mat *k_h;
	mat *q_h;
	ann_real *drow;
	int h;
	int T;
	int i;
	int j;
	double scale;

	if (!dx || !dout || !a || !c)
		return -1;
	T = c->T;
	scale = 1.0 / sqrt((double)a->d_head);
	dconcat = mat_create(T, LM_D_MODEL);
	dq = mat_create(T, LM_D_MODEL);
	dk = mat_create(T, LM_D_MODEL);
	dv = mat_create(T, LM_D_MODEL);
	dq_h = mat_create(T, a->d_head);
	dk_h = mat_create(T, a->d_head);
	dv_h = mat_create(T, a->d_head);
	do_h = mat_create(T, a->d_head);
	dscores = mat_create(T, T);
	tmp = mat_create(T, LM_D_MODEL);
	k_h = mat_create(T, a->d_head);
	q_h = mat_create(T, a->d_head);
	drow = malloc((size_t)T * sizeof(ann_real));
	if (!dconcat || !dq || !dk || !dv || !dq_h || !dk_h || !dv_h || !do_h
	    || !dscores || !tmp || !k_h || !q_h || !drow)
		goto fail;

	/* Weight grads via outer_add (GPU when available). */
	if (mat_outer_add(a->dwo, c->concat, dout) != 0)
		goto fail;
	/* dconcat = dout * Wo^T  (GEMM / GPU). */
	if (mat_mul_wt(dconcat, dout, a->wo) != 0)
		goto fail;

	mat_zero(dq);
	mat_zero(dk);
	mat_zero(dv);
	/* Host copy_head reads below need host-valid q/k. */
	if (mat_ensure_host(c->k) != 0 || mat_ensure_host(c->q) != 0)
		goto fail;
	for (h = 0; h < a->n_heads; h++) {
		copy_head(do_h, dconcat, h, a->d_head);
		copy_head(k_h, c->k, h, a->d_head);
		copy_head(q_h, c->q, h, a->d_head);
		/* dV = A^T do ; dA_scores = do V^T  (GEMM). */
		if (mat_mul_at(dv_h, c->attn_w[h], do_h) != 0)
			goto fail;
		if (mat_mul_bt(dscores, do_h, c->v_h[h]) != 0)
			goto fail;
		(void)mat_ensure_host(dscores);
		if (gpu_softmax_bwd_rows(dscores->data, c->attn_w[h]->data,
			dscores->data, T, T) == 0) {
			/* In place on device: only causal mask + scale left. */
			for (i = 0; i < T; i++) {
				for (j = 0; j < T; j++) {
					if (c->causal && j > i)
						dscores->data[i * T + j] = 0.0;
					else
						dscores->data[i * T + j] *= scale;
				}
			}
		} else {
			for (i = 0; i < T; i++) {
				softmax_bwd_row(&c->attn_w[h]->data[i * T],
				    &dscores->data[i * T], drow, T);
				for (j = 0; j < T; j++) {
					if (c->causal && j > i)
						drow[j] = 0.0;
					dscores->data[i * T + j] = drow[j] * scale;
				}
			}
		}
		/* dQ = dS K ; dK = dS^T Q */
		if (mat_mul(dq_h, dscores, k_h) != 0)
			goto fail;
		if (mat_mul_at(dk_h, dscores, q_h) != 0)
			goto fail;
		write_head(dq, dq_h, h, a->d_head);
		write_head(dk, dk_h, h, a->d_head);
		write_head(dv, dv_h, h, a->d_head);
	}
	if ((a->rope || a->qk_norm)
	    && qk_host_bwd(a, dq, dk, c->q, c->k, T, c->qk_r) != 0)
		goto fail;

	if (mat_outer_add(a->dwq, c->x_in, dq) != 0)
		goto fail;
	if (mat_outer_add(a->dwk, c->x_in, dk) != 0)
		goto fail;
	if (mat_outer_add(a->dwv, c->x_in, dv) != 0)
		goto fail;

	/* dx = dq Wq^T + dk Wk^T + dv Wv^T */
	if (mat_mul_wt(dx, dq, a->wq) != 0)
		goto fail;
	if (mat_mul_wt_add(dx, dk, a->wk, tmp) != 0)
		goto fail;
	if (mat_mul_wt_add(dx, dv, a->wv, tmp) != 0)
		goto fail;

	mat_free(&dconcat);
	mat_free(&dq);
	mat_free(&dk);
	mat_free(&dv);
	mat_free(&dq_h);
	mat_free(&dk_h);
	mat_free(&dv_h);
	mat_free(&do_h);
	mat_free(&dscores);
	mat_free(&tmp);
	mat_free(&k_h);
	mat_free(&q_h);
	free(drow);
	return 0;
fail:
	mat_free(&dconcat);
	mat_free(&dq);
	mat_free(&dk);
	mat_free(&dv);
	mat_free(&dq_h);
	mat_free(&dk_h);
	mat_free(&dv_h);
	mat_free(&do_h);
	mat_free(&dscores);
	mat_free(&tmp);
	mat_free(&k_h);
	mat_free(&q_h);
	free(drow);
	return -1;
}

/*
** ---- Token-parallel packed attention ---------------------------------
** Rows [b*T, (b+1)*T) of every (B*T) x D matrix belong to sequence b.
*/

static int g_flash_attn;

void attn_set_flash(int on)
{
	g_flash_attn = on ? 1 : 0;
}

int attn_flash_enabled(void)
{
	return g_flash_attn;
}

int attn_vram_lazy(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ANN_VRAM_LAZY");

		on = !(e && e[0] == '0');
	}
	return on;
}

/*
** K and V of the packed cache: with the fused FA2 QKV GEMM they only ever
** live in the BF16 qkv slot, so the FP32 mats are headers without storage;
** gpu_attn_qkv_fused allocates them on demand on any other path.
*/
static mat *pcache_kv_create(int n)
{
	mat *m = mat_create_dev(n, LM_D_MODEL);

	if (m && attn_vram_lazy())
		mat_device_free(m);
	return m;
}

attn_pcache *attn_pcache_create(int B, int T, int n_heads, int d_head)
{
	attn_pcache *c;
	int b;
	int n;

	if (B <= 0 || T <= 0 || n_heads <= 0 || d_head <= 0)
		return NULL;
	c = malloc(sizeof(attn_pcache));
	if (!c)
		return NULL;
	memset(c, 0, sizeof(*c));
	n = B * T;
	c->B = B;
	c->T = T;
	c->n = n;
	c->n_heads = n_heads;
	c->d_head = d_head;
	c->x_in = mat_create_dev(n, LM_D_MODEL);
	c->q = mat_create_dev(n, LM_D_MODEL);
	c->k = pcache_kv_create(n);
	c->v = pcache_kv_create(n);
	c->concat = mat_create_dev(n, LM_D_MODEL);
	c->seq = calloc((size_t)B, sizeof(attn_cache *));
	if (!c->x_in || !c->q || !c->k || !c->v || !c->concat || !c->seq) {
		attn_pcache_free(&c);
		return NULL;
	}
	mat_try_pin(c->x_in);
	mat_try_pin(c->q);
	if (!attn_vram_lazy()) {
		mat_try_pin(c->k);
		mat_try_pin(c->v);
	}
	mat_try_pin(c->concat);
	/*
	** Per-layer causal logsumexp (B·H·T), not a shared global. The tiled
	** backward of this block must use the softmax this forward wrote.
	*/
	c->lse = mat_create(B * n_heads * T, 1);
	if (c->lse) {
		mat_try_pin(c->lse);
		if (gpu_available() && !c->lse->d_data)
			mat_free(&c->lse);
	}
	/*
	** Score buffer (B·H·T)×T for TC GemmEx when it fits (≤256 MiB).
	** Prefer TC even under --flash-attn at moderate T (e.g. 64): tiled FA
	** saves VRAM for huge T but is slower than strided GemmEx here.
	** When scores do not fit, leave w_all NULL and use tiled FA.
	*/
	/* The fused FA2 path needs no score buffer: 67 MB per layer saved. */
	if (gpu_available() && T <= 256
	    && !(g_flash_attn && gpu_attn_fa_usable(T, d_head))) {
		size_t sb = (size_t)B * (size_t)n_heads * (size_t)T
		    * (size_t)T * sizeof(ann_real);

		if (sb <= (size_t)256 * 1024 * 1024) {
			c->w_all = mat_create_dev(B * n_heads * T, T);
			if (c->w_all && !c->w_all->d_data)
				mat_free(&c->w_all);
		}
	}
	/* Host per-sequence caches only when no GPU score buffer / flash. */
	if (!c->w_all && !g_flash_attn) {
		for (b = 0; b < B; b++) {
			c->seq[b] = attn_cache_alloc(T, n_heads, d_head, 1);
			if (!c->seq[b]) {
				attn_pcache_free(&c);
				return NULL;
			}
			c->seq[b]->causal = 1;
		}
	}
	return c;
}

/* Fallback when a fused launch fails after seq[] was skipped at create. */
static int pcache_ensure_seq(attn_pcache *c)
{
	int b;

	for (b = 0; b < c->B; b++) {
		if (c->seq[b])
			continue;
		c->seq[b] = attn_cache_alloc(c->T, c->n_heads, c->d_head, 1);
		if (!c->seq[b])
			return -1;
		c->seq[b]->causal = 1;
	}
	return 0;
}

/* One shared backward scratch set for all layers (backward is serial). */
static mat *g_pc_dq;
static mat *g_pc_dk;
static mat *g_pc_dv;
static mat *g_pc_dconcat;
static mat *g_pc_dtmp;
static int g_pc_n;

static int pcache_ensure_scratch(attn_pcache *c)
{
	if (g_pc_n != c->n || !g_pc_dq) {
		mat_free(&g_pc_dq);
		mat_free(&g_pc_dk);
		mat_free(&g_pc_dv);
		mat_free(&g_pc_dconcat);
		mat_free(&g_pc_dtmp);
		g_pc_n = 0;
		g_pc_dq = mat_create_dev(c->n, LM_D_MODEL);
		g_pc_dk = mat_create_dev(c->n, LM_D_MODEL);
		g_pc_dv = mat_create_dev(c->n, LM_D_MODEL);
		g_pc_dconcat = mat_create_dev(c->n, LM_D_MODEL);
		/* dtmp only serves mat_mul_wt_add's fallback: see pcache_wt_add. */
		if (!attn_vram_lazy())
			g_pc_dtmp = mat_create_dev(c->n, LM_D_MODEL);
		if (g_pc_dq && g_pc_dk && g_pc_dv && g_pc_dconcat) {
			mat_try_pin(g_pc_dq);
			mat_try_pin(g_pc_dk);
			mat_try_pin(g_pc_dv);
			mat_try_pin(g_pc_dconcat);
			mat_try_pin(g_pc_dtmp);
			g_pc_n = c->n;
		}
	}
	return (g_pc_dq && g_pc_dk && g_pc_dv && g_pc_dconcat) ? 0 : -1;
}

/* dx += g W^T: the cuBLAS accumulate needs no scratch; dtmp on first fallback. */
static int pcache_wt_add(attn_pcache *c, mat *dx, const mat *g, const mat *w)
{
	if (!g_pc_dtmp) {
		if (gpu_mat_mul_bt_acc(dx, g, w) == 0)
			return 0;
		g_pc_dtmp = mat_create_dev(c->n, LM_D_MODEL);
		if (!g_pc_dtmp)
			return -1;
		mat_try_pin(g_pc_dtmp);
	}
	return mat_mul_wt_add(dx, g, w, g_pc_dtmp);
}

void attn_pcache_free(attn_pcache **c)
{
	int b;

	if (!c || !*c)
		return;
	if (!(*c)->x_in_alias)
		mat_free(&(*c)->x_in);
	mat_free(&(*c)->q);
	mat_free(&(*c)->k);
	mat_free(&(*c)->v);
	mat_free(&(*c)->concat);
	mat_free(&(*c)->w_all);
	mat_free(&(*c)->lse);
	mat_free(&(*c)->dq);
	mat_free(&(*c)->dk);
	mat_free(&(*c)->dv);
	mat_free(&(*c)->dconcat);
	mat_free(&(*c)->dtmp);
	mat_free(&(*c)->qk_r);
	if ((*c)->seq) {
		for (b = 0; b < (*c)->B; b++)
			attn_cache_free(&(*c)->seq[b]);
		free((*c)->seq);
	}
	free(*c);
	*c = NULL;
}

/* dst (T x d_head) <- columns of head h from rows [row0, row0+T) of src. */
static void copy_head_rows(mat *dst, const mat *src, int row0, int head,
	int d_head)
{
	int t;

	for (t = 0; t < dst->rows; t++)
		memcpy(&dst->data[t * dst->cols],
		    &src->data[(size_t)(row0 + t) * src->cols + head * d_head],
		    (size_t)d_head * sizeof(ann_real));
	dst->on_device = MAT_DEV_HOST;
}

static void write_head_rows(mat *dst, const mat *src, int row0, int head,
	int d_head)
{
	int t;

	for (t = 0; t < src->rows; t++)
		memcpy(&dst->data[(size_t)(row0 + t) * dst->cols + head * d_head],
		    &src->data[t * src->cols],
		    (size_t)d_head * sizeof(ann_real));
}

/*
** QK-norm / RoPE of the packed q and k, between the projection and the
** attention kernels, so every attention path (FA2 on the BF16 qkv rows,
** tensor-core, tiled, host) sees the rotated rows unchanged. The RMS
** buffer is created by the first (uncaptured) forward, like the backward
** scratch.
*/
static int pcache_qk_fwd(attn *a, attn_pcache *c)
{
	int rc;

	rc = gpu_r1b_qk_fwd(c->q, c->k, c->qk_r, c->B, c->T, a->n_heads,
	    a->d_head, a->qk_norm, a->rope, a->rope_theta);
	if (rc == 0)
		return 0;
	if (rc < -1)
		return -1;	/* the BF16 qkv rows hold Q and K: no host copy */
	if (mat_ensure_host(c->q) != 0 || mat_ensure_host(c->k) != 0
	    || mat_ensure_host(c->qk_r) != 0
	    || qk_host_fwd(a, c->q, c->k, c->T, c->qk_r->data) != 0)
		return -1;
	mat_host_dirty(c->qk_r);
	return 0;
}

/* dq, dk of the rotated rows -> of the projections; the inverse of the above. */
static int pcache_qk_bwd(attn *a, attn_pcache *c, mat *dq, mat *dk)
{
	/* The GPU attention paths leave dq / dk (or their BF16 rows) on the device. */
	if (c->fused)
		return gpu_r1b_qk_bwd(dq, dk, c->q, c->k, c->qk_r, c->B, c->T,
		    a->n_heads, a->d_head, a->qk_norm, a->rope, a->rope_theta,
		    c->fused == 5) == 0 ? 0 : -1;
	if (mat_ensure_host(c->q) != 0 || mat_ensure_host(c->k) != 0
	    || mat_ensure_host(c->qk_r) != 0)
		return -1;
	return qk_host_bwd(a, dq, dk, c->q, c->k, c->T, c->qk_r->data);
}

/* Output projection: out = concat Wo (+ res when given, fused on BF16). */
static int attn_project_out(mat *out, attn *a, attn_pcache *c, const mat *res)
{
	if (res && gpu_mat_mul_res(out, c->concat, a->wo, NULL, res) == 0)
		return 0;
	if (mat_mul(out, c->concat, a->wo) != 0)
		return -1;
	return res ? resid_add(out, res) : 0;
}

int attn_mha_forward_packed(mat *out, attn *a, const mat *x, attn_pcache *c)
{
	return attn_mha_forward_packed_res(out, a, x, c, NULL);
}

/*
** Packed forward with the block's residual folded into the output
** projection: out = res + Attn(x) Wo (res may be NULL).
*/
int attn_mha_forward_packed_res(mat *out, attn *a, const mat *x,
	attn_pcache *c, const mat *res)
{
	int i;
	int T;
	int fail;
	int nh;

	if (!out || !a || !x || !c || x->rows != c->n || out->rows != c->n
	    || c->n_heads != a->n_heads || c->d_head != a->d_head)
		return -1;
	T = c->T;
	nh = a->n_heads;
	/*
	** x is the block's LayerNorm output, which lives in the block cache
	** until the backward: keep a pointer instead of a 16 MB copy, so the
	** weight gradients also reuse the BF16 twin the LayerNorm published.
	*/
	if (!c->x_in_alias)
		mat_free(&c->x_in);
	c->x_in = (mat *)x;
	c->x_in_alias = 1;
	/* Fat projections: one (B*T) x D GEMM each (one BF16 GEMM when the fused attention follows). */
	if (a->rope || a->qk_norm) {
		if (!c->qk_r) {
			c->qk_r = mat_create_dev(2 * c->n * nh, 1);
			if (!c->qk_r)
				return -1;
			mat_try_pin(c->qk_r);
		}
		/*
		** A forward without backward (eval) leaves the layer's BF16 qkv
		** rows live: clear them, so only rows this projection writes
		** are taken for Q and K below.
		*/
		gpu_r1b_qk_slot_reset(c->q);
	}
	if (g_flash_attn && c->lse && gpu_attn_fa_usable(T, a->d_head))
		gpu_attn_qkv_bf16_hint(T, a->d_head);
	if (attn_qkv_project(c->q, c->k, c->v, a, x) != 0)
		return -1;
	if ((a->rope || a->qk_norm) && pcache_qk_fwd(a, c) != 0)
		return -1;
	/*
	** Under --flash-attn in BF16 with T % 64 == 0 and no seqlens the FA2
	** mma.sync kernels run first (no T x T scores in HBM); the lse they
	** write feeds their backward. When they cannot run (ANN_FA2=0, QKV
	** rows missing) the TC GemmEx path follows if w_all was allocated
	** (it is not while FA2 is usable), else tiled FA, then legacy / host.
	*/
	c->fused = 0;
	if (g_flash_attn && c->lse
	    && gpu_attn_fa_fwd(c->concat, c->q, c->k, c->v, c->B, T, nh,
	    a->d_head, c->lse) == 0) {
		static int s_fa2_once;

		c->fused = 5;
		if (!s_fa2_once) {
			s_fa2_once = 1;
			fprintf(stderr, "[attn] fused tensor-core attention (FA2 mma.sync)\n");
			fflush(stderr);
		}
		return attn_project_out(out, a, c, res);
	}
	if (c->w_all
	    && gpu_attn_tc_fwd(c->concat, c->w_all, c->q, c->k, c->v, c->B, T,
	    nh, a->d_head) == 0) {
		static int s_tc_once;

		c->fused = 3;
		if (!s_tc_once) {
			s_tc_once = 1;
			fprintf(stderr, "[attn] Tensor-Core strided QK/AV path\n");
			fflush(stderr);
		}
		return attn_project_out(out, a, c, res);
	}
	if (g_flash_attn
	    && gpu_attn_flash_fwd(c->concat, c->q, c->k, c->v, c->B, T, nh,
	    a->d_head, c->lse) == 0) {
		static int s_fa_once;

		c->fused = 4;
		if (!s_fa_once) {
			s_fa_once = 1;
			fprintf(stderr,
			    "[attn] tiled flash (logsumexp, no T×T HBM)\n");
			fflush(stderr);
		}
		return attn_project_out(out, a, c, res);
	}
	if (c->w_all && gpu_attn_causal_fwd(c->concat, c->w_all, c->q, c->k,
	    c->v, c->B, T, nh, a->d_head) == 0) {
		c->fused = 1;
		return attn_project_out(out, a, c, res);
	}
	if (pcache_ensure_seq(c) != 0)
		return -1;
	/* concat too: the host loop writes every row (GPU runs keep it device-only). */
	if (mat_ensure_host(c->q) != 0 || mat_ensure_host(c->k) != 0
	    || mat_ensure_host(c->v) != 0 || mat_ensure_host(c->concat) != 0)
		return -1;
	fail = 0;
	/* Causal attention only inside each sequence: B*H independent items. */
#ifdef _OPENMP
#pragma omp parallel for reduction(|:fail)
#endif
	for (i = 0; i < c->B * nh; i++) {
		attn_cache *s;
		int b;
		int h;

		b = i / nh;
		h = i % nh;
		s = c->seq[b];
		copy_head_rows(s->q_h[h], c->q, b * T, h, a->d_head);
		copy_head_rows(s->k_h[h], c->k, b * T, h, a->d_head);
		copy_head_rows(s->v_h[h], c->v, b * T, h, a->d_head);
		if (self_forward_cache(s->o_h[h], s->q_h[h], s->k_h[h],
		    s->v_h[h], 1, s->attn_w[h], &s->softmax_tmp[h * T]) != 0
		    || mat_ensure_host(s->o_h[h]) != 0)
			fail = 1;
		else
			write_head_rows(c->concat, s->o_h[h], b * T, h,
			    a->d_head);
	}
	if (fail)
		return -1;
	mat_host_dirty(c->concat);
	return attn_project_out(out, a, c, res);
}

int attn_mha_backward_packed(mat *dx, const mat *dout, attn *a,
	const attn_pcache *c_in)
{
	attn_pcache *c;
	mat *dconcat;
	mat *dq;
	mat *dk;
	mat *dv;
	int T;
	int nh;
	int fail;
	double scale;

	if (!dx || !dout || !a || !c_in || dout->rows != c_in->n
	    || dx->rows != c_in->n)
		return -1;
	c = (attn_pcache *)c_in;	/* scratch mats are mutable cache state */
	T = c->T;
	nh = a->n_heads;
	scale = 1.0 / sqrt((double)a->d_head);
	if (pcache_ensure_scratch(c) != 0)
		return -1;
	dconcat = g_pc_dconcat;
	dq = g_pc_dq;
	dk = g_pc_dk;
	dv = g_pc_dv;
	/* Fat weight grads + dconcat over all B*T rows. */
	if (mat_outer_add(a->dwo, c->concat, dout) != 0)
		return -1;
	/*
	** Fused attention backward: dconcat only as the BF16 twin the kernel
	** reads strided (no FP32 write, no head packing); else the FP32 product.
	*/
	if (!(c->fused == 5 && gpu_mat_mul_bt_twin(dconcat, dout, a->wo) == 0)
	    && mat_mul_wt(dconcat, dout, a->wo) != 0)
		return -1;
	if (c->fused == 5) {
		if (gpu_attn_fa_bwd(dq, dk, dv, dconcat, c->concat, c->q, c->k,
		    c->v, c->lse, c->B, T, nh, a->d_head) != 0)
			return -1;
		goto proj;
	}
	if (c->fused == 4) {
		if (gpu_attn_tiled_bwd(dq, dk, dv, dconcat, c->concat, c->q,
		    c->k, c->v, c->lse, c->B, T, nh, a->d_head) != 0)
			return -1;
		goto proj;
	}
	if (c->fused == 3) {
		if (!c->w_all
		    || gpu_attn_tc_bwd(dq, dk, dv, dconcat, c->w_all, c->q,
		    c->k, c->v, c->B, T, nh, a->d_head) != 0)
			return -1;
		goto proj;
	}
	if (c->fused == 1) {
		if (gpu_attn_causal_bwd(dq, dk, dv, dconcat, c->w_all, c->q,
		    c->k, c->v, c->B, T, nh, a->d_head) != 0)
			return -1;
		goto proj;
	}
	(void)mat_ensure_host(dconcat);
	if (mat_ensure_host(c->k) != 0 || mat_ensure_host(c->q) != 0)
		return -1;
	mat_zero(dq);
	mat_zero(dk);
	mat_zero(dv);
	/* The host loop writes their rows: GPU runs may keep them device-only. */
	if (mat_ensure_host(dq) != 0 || mat_ensure_host(dk) != 0
	    || mat_ensure_host(dv) != 0)
		return -1;
	fail = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:fail)
#endif
	{
		mat *dq_h;
		mat *dk_h;
		mat *dv_h;
		mat *do_h;
		mat *dscores;
		mat *k_h;
		mat *q_h;
		ann_real *drow;
		int i;
		int r;
		int cc;

		dq_h = mat_create(T, a->d_head);
		dk_h = mat_create(T, a->d_head);
		dv_h = mat_create(T, a->d_head);
		do_h = mat_create(T, a->d_head);
		dscores = mat_create(T, T);
		k_h = mat_create(T, a->d_head);
		q_h = mat_create(T, a->d_head);
		drow = malloc((size_t)T * sizeof(ann_real));
		if (!dq_h || !dk_h || !dv_h || !do_h || !dscores || !k_h || !q_h
		    || !drow)
			fail = 1;
#ifdef _OPENMP
#pragma omp for
#endif
		for (i = 0; i < c->B * nh; i++) {
			const attn_cache *s;
			int b;
			int h;

			if (fail)
				continue;
			b = i / nh;
			h = i % nh;
			s = c->seq[b];
			copy_head_rows(do_h, dconcat, b * T, h, a->d_head);
			copy_head_rows(k_h, c->k, b * T, h, a->d_head);
			copy_head_rows(q_h, c->q, b * T, h, a->d_head);
			if (mat_mul_at(dv_h, s->attn_w[h], do_h) != 0
			    || mat_mul_bt(dscores, do_h, s->v_h[h]) != 0) {
				fail = 1;
				continue;
			}
			(void)mat_ensure_host(dscores);
			if (gpu_softmax_bwd_rows(dscores->data,
			    s->attn_w[h]->data, dscores->data, T, T) == 0) {
				for (r = 0; r < T; r++)
					for (cc = 0; cc < T; cc++) {
						if (cc > r)
							dscores->data[r * T + cc] = 0.0;
						else
							dscores->data[r * T + cc] *= scale;
					}
			} else {
				for (r = 0; r < T; r++) {
					softmax_bwd_row(&s->attn_w[h]->data[r * T],
					    &dscores->data[r * T], drow, T);
					for (cc = 0; cc < T; cc++) {
						if (cc > r)
							drow[cc] = 0.0;
						dscores->data[r * T + cc] =
						    drow[cc] * scale;
					}
				}
			}
			mat_host_dirty(dscores);
			if (mat_mul(dq_h, dscores, k_h) != 0
			    || mat_mul_at(dk_h, dscores, q_h) != 0) {
				fail = 1;
				continue;
			}
			(void)mat_ensure_host(dq_h);
			(void)mat_ensure_host(dk_h);
			(void)mat_ensure_host(dv_h);
			write_head_rows(dq, dq_h, b * T, h, a->d_head);
			write_head_rows(dk, dk_h, b * T, h, a->d_head);
			write_head_rows(dv, dv_h, b * T, h, a->d_head);
		}
		mat_free(&dq_h);
		mat_free(&dk_h);
		mat_free(&dv_h);
		mat_free(&do_h);
		mat_free(&dscores);
		mat_free(&k_h);
		mat_free(&q_h);
		free(drow);
	}
	if (fail)
		return -1;
	mat_host_dirty(dq);
	mat_host_dirty(dk);
	mat_host_dirty(dv);
proj:
	if ((a->rope || a->qk_norm) && pcache_qk_bwd(a, c, dq, dk) != 0)
		return -1;
	/*
	** The FA2 backward may have left [dQ|dK|dV] as one BF16 row block
	** (B3): one dgrad GEMM with K = 3 D and one batched wgrad. Its dK and
	** dV then exist nowhere else, so a failure there is an error.
	*/
	if (c->fused == 5) {
		int r = gpu_attn_qkv_bwd(dx, a->dwq, a->dwk, a->dwv, c->x_in, dq,
		    a->wq, a->wk, a->wv);

		if (r <= 0)
			return r;
	}
	if (mat_outer_add(a->dwq, c->x_in, dq) != 0
	    || mat_outer_add(a->dwk, c->x_in, dk) != 0
	    || mat_outer_add(a->dwv, c->x_in, dv) != 0)
		return -1;
	if (mat_mul_wt(dx, dq, a->wq) != 0)
		return -1;
	if (pcache_wt_add(c, dx, dk, a->wk) != 0)
		return -1;
	if (pcache_wt_add(c, dx, dv, a->wv) != 0)
		return -1;
	return 0;
}
