/*
**	Layer normalization (per token row) + backward
*/
#include <math.h>
#include <stdlib.h>
#include "gpu.h"
#include "gradutil.h"
#include "layernorm.h"
#include "resid.h"

layernorm *layernorm_create(void)
{
	layernorm *ln;

	ln = malloc(sizeof(layernorm));
	if (!ln)
		return NULL;
	ln->gamma = vec_create(LM_D_MODEL);
	ln->beta = vec_create(LM_D_MODEL);
	ln->dgamma = vec_create(LM_D_MODEL);
	ln->dbeta = vec_create(LM_D_MODEL);
	if (!ln->gamma || !ln->beta || !ln->dgamma || !ln->dbeta) {
		layernorm_free(&ln);
		return NULL;
	}
	vec_fill(ln->gamma, 1.0);
	vec_fill(ln->beta, 0.0);
	vec_zero(ln->dgamma);
	vec_zero(ln->dbeta);
	ln->eps = 1e-5;
	ln->rms = lm_arch_cur.rmsnorm ? 1 : 0;
	return ln;
}

void layernorm_free(layernorm **ln)
{
	if (!ln || !*ln)
		return;
	vec_free(&(*ln)->gamma);
	vec_free(&(*ln)->beta);
	vec_free(&(*ln)->dgamma);
	vec_free(&(*ln)->dbeta);
	free(*ln);
	*ln = NULL;
}

void layernorm_zero_grad(layernorm *ln)
{
	if (!ln)
		return;
	vec_zero(ln->dgamma);
	vec_zero(ln->dbeta);
}

/*
** B12: on the GPU the backward recomputes x_hat = (x - mean) * inv_std from
** the LayerNorm input, bit for bit, so the 16 MB x_hat per LayerNorm (384 MB
** for 12 blocks at 4096 rows) is only allocated when a path needs it.
** ANN_LN_RECOMPUTE=0 stores it as before.
*/
static int ln_recompute_on(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ANN_LN_RECOMPUTE");

		on = (e && e[0] == '0') ? 0 : 1;
	}
	return on && gpu_available();
}

static int ln_xhat_ensure(ln_cache *c)
{
	if (c->x_hat)
		return 0;
	c->x_hat = mat_create_dev(c->T, LM_D_MODEL);
	if (!c->x_hat)
		return -1;
	mat_try_pin(c->x_hat);
	return 0;
}

/*
** A backward that cannot recompute x_hat on the fly: write it from x_src
** on the device (same expression as the forward), then use the stored path.
*/
static int ln_xhat_materialise(const layernorm *ln, ln_cache *c)
{
	ann_real *xh;
	const ann_real *xp;
	int rc;

	if (!c->x_src)
		return c->x_hat ? 0 : -1;
	if (ln_xhat_ensure(c) != 0)
		return -1;
	xh = mat_compute_ptr(c->x_hat);
	xp = mat_compute_ptr_const(c->x_src);
	if (!xh || !xp)
		return -1;
	if (ln->rms)
		rc = gpu_rms_xhat(xh, xp, c->inv_std->data, c->T, LM_D_MODEL);
	else
		rc = gpu_layernorm_xhat(xh, xp, c->mean->data,
		    c->inv_std->data, c->T, LM_D_MODEL);
	if (rc != 0)
		return -1;
	mat_mark_written(c->x_hat, xh);
	c->x_src = NULL;
	return 0;
}

ln_cache *ln_cache_create(int T)
{
	ln_cache *c;

	if (T <= 0)
		return NULL;
	c = malloc(sizeof(ln_cache));
	if (!c)
		return NULL;
	c->T = T;
	c->x_hat = NULL;
	c->x_src = NULL;
	c->mean = vec_create(T);
	c->inv_std = vec_create(T);
	if (!c->mean || !c->inv_std
	    || (!ln_recompute_on() && ln_xhat_ensure(c) != 0)) {
		ln_cache_free(&c);
		return NULL;
	}
	return c;
}

void ln_cache_free(ln_cache **c)
{
	if (!c || !*c)
		return;
	mat_free(&(*c)->x_hat);
	vec_free(&(*c)->mean);
	vec_free(&(*c)->inv_std);
	free(*c);
	*c = NULL;
}

int layernorm_forward(mat *x, const layernorm *ln)
{
	ln_cache *c;
	int rc;

	if (!x || !ln)
		return -1;
	c = ln_cache_create(x->rows);
	if (!c)
		return -1;
	rc = layernorm_forward_cache(x, (layernorm *)ln, c);
	ln_cache_free(&c);
	return rc;
}

/*
** Device forward of either mode: y = norm(x) (y may alias x), x_hat
** written when non-NULL. 0 = done, -1 = take the CPU path.
*/
static int ln_gpu_forward(ann_real *yp, const ann_real *xp,
	const layernorm *ln, ann_real *xh, ln_cache *c, int T, int d)
{
	if (ln->rms)
		return gpu_rms_forward(yp, xp, ln->gamma->data, xh,
		    c->inv_std->data, T, d, ln->eps);
	return gpu_layernorm_forward_ex(yp, xp, ln->gamma->data,
	    ln->beta->data, xh, c->mean->data, c->inv_std->data, T, d, ln->eps);
}

int layernorm_forward_into(mat *out, const mat *in, layernorm *ln, ln_cache *c)
{
	int T;
	int d;
	ann_real *yp;
	ann_real *xp;
	ann_real *xh;

	if (!out || !in || !ln || !c)
		return -1;
	if (out->rows != in->rows || out->cols != in->cols
	    || in->cols != LM_D_MODEL || c->T != in->rows)
		return -1;
	T = in->rows;
	d = in->cols;
	c->x_src = NULL;
	mat_try_pin((mat *)in);
	mat_try_pin(out);
	if (!c->x_hat && out != in) {
		/* B12: no x_hat; the backward recomputes it from in. */
		xp = mat_compute_ptr((mat *)in);
		yp = mat_compute_ptr(out);
		if (xp && yp && ln_gpu_forward(yp, xp, ln, NULL, c, T, d) == 0) {
			mat_mark_written(out, yp);
			c->x_src = in;
			return 0;
		}
	}
	if (ln_xhat_ensure(c) != 0)
		return -1;
	mat_try_pin(c->x_hat);
	xp = mat_compute_ptr((mat *)in);
	yp = mat_compute_ptr(out);
	xh = mat_compute_ptr(c->x_hat);
	if (xp && yp && xh && ln_gpu_forward(yp, xp, ln, xh, c, T, d) == 0) {
		mat_mark_written(out, yp);
		mat_mark_written(c->x_hat, xh);
		return 0;
	}
	if (out != in && resid_copy(out, in) != 0)
		return -1;
	return layernorm_forward_cache(out, ln, c);
}

/* CPU RMSNorm in place: x_hat = x * inv_rms, x = gamma * x_hat. */
static void rms_forward_host(mat *x, const layernorm *ln, ln_cache *c)
{
	int t;
	int j;
	int d = x->cols;
	double ss;
	double inv;
	double v;

	for (t = 0; t < x->rows; t++) {
		ss = 0.0;
		for (j = 0; j < d; j++) {
			v = mat_get(x, t, j);
			ss += v * v;
		}
		inv = 1.0 / sqrt(ss / (double)d + ln->eps);
		c->mean->data[t] = 0.0;
		c->inv_std->data[t] = inv;
		for (j = 0; j < d; j++) {
			v = mat_get(x, t, j) * inv;
			mat_set(c->x_hat, t, j, v);
			mat_set(x, t, j, v * ln->gamma->data[j]);
		}
	}
}

/*
** CPU RMSNorm backward: with g = dy * gamma,
** dx = (g - x_hat * sum(g * x_hat) / d) * inv_rms, dgamma += dy * x_hat.
** dbeta is left alone: beta is not part of the function.
*/
static void rms_backward_host(mat *dx, const mat *dy, layernorm *ln,
	const ln_cache *c)
{
	int t;
	int j;
	int d = LM_D_MODEL;
	double inv;
	double s;
	double g;

	for (t = 0; t < c->T; t++) {
		inv = c->inv_std->data[t];
		s = 0.0;
		for (j = 0; j < d; j++) {
			ln->dgamma->data[j] += mat_get(dy, t, j) * mat_get(c->x_hat, t, j);
			s += mat_get(dy, t, j) * ln->gamma->data[j]
			    * mat_get(c->x_hat, t, j);
		}
		s /= (double)d;
		for (j = 0; j < d; j++) {
			g = mat_get(dy, t, j) * ln->gamma->data[j];
			mat_set(dx, t, j, (g - mat_get(c->x_hat, t, j) * s) * inv);
		}
	}
}

/* Device backward from x_src (x_hat not stored); 0 = done. */
static int ln_gpu_backward_x(mat *dx, const mat *dy, layernorm *ln,
	const ln_cache *c, const ann_real *xp, int accumulate)
{
	if (ln->rms)
		return gpu_rms_backward_x(dx, dy, ln->gamma->data, xp,
		    c->inv_std->data, c->T, LM_D_MODEL, ln->dgamma->data,
		    accumulate);
	return gpu_layernorm_backward_x(dx, dy, ln->gamma->data, xp,
	    c->mean->data, c->inv_std->data, c->T, LM_D_MODEL,
	    ln->dgamma->data, ln->dbeta->data, accumulate);
}

/* Device backward from the stored x_hat (accumulate: dx +=); 0 = done. */
static int ln_gpu_backward_xhat(mat *dx, const mat *dy, layernorm *ln,
	const ln_cache *c, const ann_real *xhp, int accumulate)
{
	if (ln->rms)
		return accumulate
		    ? gpu_rms_backward_acc(dx, dy, ln->gamma->data, xhp,
			c->inv_std->data, c->T, LM_D_MODEL, ln->dgamma->data)
		    : gpu_rms_backward(dx, dy, ln->gamma->data, xhp,
			c->inv_std->data, c->T, LM_D_MODEL, ln->dgamma->data);
	return accumulate
	    ? gpu_layernorm_backward_acc(dx, dy, ln->gamma->data, xhp,
		c->inv_std->data, c->T, LM_D_MODEL, ln->dgamma->data,
		ln->dbeta->data)
	    : gpu_layernorm_backward(dx, dy, ln->gamma->data, xhp,
		c->inv_std->data, c->T, LM_D_MODEL, ln->dgamma->data,
		ln->dbeta->data);
}

int layernorm_forward_cache(mat *x, layernorm *ln, ln_cache *c)
{
	int t;
	int j;
	int T;
	int d;
	double mean;
	double var;
	double inv_std;
	double v;
	ann_real *xp;
	ann_real *xh;

	if (!x || !ln || !c)
		return -1;
	if (x->cols != LM_D_MODEL || c->T != x->rows)
		return -1;

	T = x->rows;
	d = x->cols;
	/* In place: the input is overwritten, so x_hat must be stored. */
	c->x_src = NULL;
	if (ln_xhat_ensure(c) != 0)
		return -1;
	mat_try_pin(x);
	mat_try_pin(c->x_hat);
	xp = mat_compute_ptr(x);
	xh = mat_compute_ptr(c->x_hat);
	if (xp && xh && ln_gpu_forward(xp, xp, ln, xh, c, T, d) == 0) {
		mat_mark_written(x, xp);
		mat_mark_written(c->x_hat, xh);
		return 0;
	}
	(void)mat_ensure_host(x);
	if (ln->rms) {
		rms_forward_host(x, ln, c);
		return 0;
	}
	for (t = 0; t < T; t++) {
		mean = 0.0;
		for (j = 0; j < d; j++)
			mean += mat_get(x, t, j);
		mean /= (double)d;
		c->mean->data[t] = mean;

		var = 0.0;
		for (j = 0; j < d; j++) {
			v = mat_get(x, t, j) - mean;
			var += v * v;
		}
		var /= (double)d;
		inv_std = 1.0 / sqrt(var + ln->eps);
		c->inv_std->data[t] = inv_std;

		for (j = 0; j < d; j++) {
			v = (mat_get(x, t, j) - mean) * inv_std;
			mat_set(c->x_hat, t, j, v);
			mat_set(x, t, j, v * ln->gamma->data[j] + ln->beta->data[j]);
		}
	}
	return 0;
}

int layernorm_backward_add(mat *dx, const mat *dy, layernorm *ln,
	const ln_cache *c, mat *tmp)
{
	ann_real *dxp;
	const ann_real *dyp;
	const ann_real *xhp;

	if (!dx || !dy || !ln || !c || !tmp)
		return -1;
	if (dx->rows != dy->rows || dx->cols != dy->cols)
		return -1;
	if (c->x_src) {
		const ann_real *xp;

		mat_try_pin(dx);
		mat_try_pin((mat *)dy);
		dxp = mat_compute_ptr(dx);
		dyp = mat_compute_ptr_const(dy);
		xp = mat_compute_ptr_const(c->x_src);
		if (dxp && dyp && xp
		    && ln_gpu_backward_x(dx, dy, ln, c, xp, 1) == 0) {
			mat_mark_device(dx);
			return 0;
		}
		if (ln_xhat_materialise(ln, (ln_cache *)c) != 0)
			return -1;
	}
	mat_try_pin(dx);
	mat_try_pin((mat *)dy);
	mat_try_pin(c->x_hat);
	dxp = mat_compute_ptr(dx);
	dyp = mat_compute_ptr_const(dy);
	xhp = mat_compute_ptr_const(c->x_hat);
	if (dxp && dyp && xhp
	    && ln_gpu_backward_xhat(dx, dy, ln, c, xhp, 1) == 0) {
		mat_mark_device(dx);
		return 0;
	}
	if (layernorm_backward(tmp, dy, ln, c) != 0)
		return -1;
	mat_axpy(dx, 1.0, tmp);
	return 0;
}

int layernorm_backward(mat *dx, const mat *dy, layernorm *ln, const ln_cache *c)
{
	int t;
	int j;
	int d;
	double inv_std;
	double sum_dy;
	double sum_dy_xhat;
	double dxhat;
	double term;
	ann_real *dxp;
	const ann_real *dyp;
	const ann_real *xhp;

	if (!dx || !dy || !ln || !c)
		return -1;
	if (dx->rows != dy->rows || dx->cols != dy->cols)
		return -1;
	d = LM_D_MODEL;
	if (c->x_src) {
		const ann_real *xp;

		mat_try_pin(dx);
		mat_try_pin((mat *)dy);
		dxp = mat_compute_ptr(dx);
		dyp = mat_compute_ptr_const(dy);
		xp = mat_compute_ptr_const(c->x_src);
		if (dxp && dyp && xp
		    && ln_gpu_backward_x(dx, dy, ln, c, xp, 0) == 0) {
			mat_mark_device(dx);
			return 0;
		}
		if (ln_xhat_materialise(ln, (ln_cache *)c) != 0)
			return -1;
	}
	mat_try_pin(dx);
	mat_try_pin((mat *)dy);
	mat_try_pin(c->x_hat);
	dxp = mat_compute_ptr(dx);
	dyp = mat_compute_ptr_const(dy);
	xhp = mat_compute_ptr_const(c->x_hat);
	if (dxp && dyp && xhp
	    && ln_gpu_backward_xhat(dx, dy, ln, c, xhp, 0) == 0) {
		mat_mark_device(dx);
		return 0;
	}
	/* dx may be a device-only mat (lm.c's final-norm gradient). */
	if (mat_ensure_host((mat *)dy) != 0 || mat_ensure_host(dx) != 0)
		return -1;
	(void)mat_ensure_host(c->x_hat);
	mat_host_dirty(dx);
	if (ln->rms) {
		rms_backward_host(dx, dy, ln, c);
		return 0;
	}
	for (t = 0; t < c->T; t++) {
		inv_std = c->inv_std->data[t];
		sum_dy = 0.0;
		sum_dy_xhat = 0.0;
		for (j = 0; j < d; j++) {
			ln->dbeta->data[j] += mat_get(dy, t, j);
			ln->dgamma->data[j] += mat_get(dy, t, j) * mat_get(c->x_hat, t, j);
			dxhat = mat_get(dy, t, j) * ln->gamma->data[j];
			sum_dy += dxhat;
			sum_dy_xhat += dxhat * mat_get(c->x_hat, t, j);
		}
		for (j = 0; j < d; j++) {
			dxhat = mat_get(dy, t, j) * ln->gamma->data[j];
			term = (dxhat - (sum_dy + mat_get(c->x_hat, t, j) * sum_dy_xhat) / (double)d)
			    * inv_std;
			mat_set(dx, t, j, term);
		}
	}
	return 0;
}
