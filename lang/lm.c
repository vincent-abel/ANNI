/*
**	Language model forward + backward through Transformer
*/
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "attn.h"
#include "block.h"
#include "gpu.h"
#include "gradutil.h"
#include "lm_adam.h"
#include "lm.h"
#include "ops.h"
#include "posenc.h"
#include "resid.h"
#include "tokenize.h"
#include <stdio.h>

lm_shape lm_shape_cur = { LM_DEFAULT_D_MODEL, LM_DEFAULT_N_HEADS,
    LM_DEFAULT_D_FF, LM_DEFAULT_N_BLOCKS };
static int g_shape_frozen;
lm_arch lm_arch_cur = { 0, 0, 0, 0, 0, 100000.0f };
static double g_z_loss;
/*
** lm_arch_cur.rope of the models of this process, taken at create time (one
** recipe per process): RoPE gives the positions inside attention, so the
** sinusoids are not added to the embeddings.
*/
static int g_lm_rope;
/*
** Mean z term (coef * mean lse^2 over the predicting rows) of the last
** z-loss CE: 1 = g_z_last holds it (host CE), 2 = the device holds the sum
** of lse^2 over g_z_rows rows (fetched only when asked).
*/
static int g_z_state;
static double g_z_last;
static double g_z_coef;
static int g_z_rows;

int lm_arch_set(const lm_arch *a)
{
	/* Written so that a NaN theta (corrupt LMCA, --rope-theta nan) fails. */
	if (!a || !(a->rope_theta > 1.0f && a->rope_theta < 1e30f)) {
		fprintf(stderr, "lm: invalid block recipe (rope_theta must be > 1)\n");
		return -1;
	}
	if (a->rmsnorm == lm_arch_cur.rmsnorm && a->swiglu == lm_arch_cur.swiglu
	    && a->rope == lm_arch_cur.rope && a->qk_norm == lm_arch_cur.qk_norm
	    && a->final_norm == lm_arch_cur.final_norm
	    && a->rope_theta == lm_arch_cur.rope_theta)
		return 0;
	if (g_shape_frozen) {
		fprintf(stderr, "lm: another block recipe asked, but this process "
		    "already holds a model (one recipe per process)\n");
		return -1;
	}
	lm_arch_cur = *a;
	return 0;
}

void lm_arch_force(const lm_arch *a)
{
	if (a)
		lm_arch_cur = *a;
}

void lm_arch_modern(lm_arch *a)
{
	a->rmsnorm = 1;
	a->swiglu = 1;
	a->rope = 1;
	a->qk_norm = 1;
	a->final_norm = 1;
	a->rope_theta = 100000.0f;
}

int lm_arch_is_legacy(void)
{
	return !lm_arch_cur.rmsnorm && !lm_arch_cur.swiglu && !lm_arch_cur.rope
	    && !lm_arch_cur.qk_norm && !lm_arch_cur.final_norm;
}

void lm_set_z_loss(double coef)
{
	double next = coef > 0.0 ? coef : 0.0;

	if (next != g_z_loss) {
		g_z_loss = next;
		g_z_state = 0;
		lm_graph_invalidate();
	}
}

double lm_z_loss(void)
{
	return g_z_loss;
}

double lm_z_loss_last(void)
{
	double s;

	if (g_z_state == 1)
		return g_z_last;
	if (g_z_state == 2 && g_z_rows > 0 && gpu_r1b_z_fetch_sum(&s) == 0)
		return g_z_coef * s / (double)g_z_rows;
	return -1.0;
}

int lm_shape_set(int d_model, int n_heads, int d_ff, int n_blocks)
{
	if (d_model < 1 || n_heads < 1 || d_ff < 1 || n_blocks < 1
	    || d_model % n_heads != 0) {
		fprintf(stderr, "lm: invalid shape D=%d heads=%d FF=%d blocks=%d "
		    "(D must be a multiple of heads)\n", d_model, n_heads, d_ff,
		    n_blocks);
		return -1;
	}
	if (d_model == lm_shape_cur.d_model && n_heads == lm_shape_cur.n_heads
	    && d_ff == lm_shape_cur.d_ff && n_blocks == lm_shape_cur.n_blocks)
		return 0;
	if (g_shape_frozen) {
		fprintf(stderr, "lm: shape D=%d heads=%d FF=%d blocks=%d asked, but "
		    "this process already holds a D=%d heads=%d FF=%d blocks=%d "
		    "model (one shape per process)\n", d_model, n_heads, d_ff,
		    n_blocks, lm_shape_cur.d_model, lm_shape_cur.n_heads,
		    lm_shape_cur.d_ff, lm_shape_cur.n_blocks);
		return -1;
	}
	lm_shape_cur.d_model = d_model;
	lm_shape_cur.n_heads = n_heads;
	lm_shape_cur.d_ff = d_ff;
	lm_shape_cur.n_blocks = n_blocks;
	return 0;
}

void lm_shape_freeze(void)
{
	g_shape_frozen = 1;
}

int lm_shape_frozen(void)
{
	return g_shape_frozen;
}

static double rand_w(void)
{
	return ((double)rand() / (double)RAND_MAX * 2.0 - 1.0)
	    * (0.02 * sqrt(512.0 / (double)LM_D_MODEL));
}

/* S12: reuse CE / pack scratch across microbatches (steady B,T). */
static mat *g_ce_delta;
static mat *g_pack_hc;
static mat *g_pack_dhc;

static mat *reuse_mat(mat **slot, int rows, int cols)
{
	if (*slot && (*slot)->rows == rows && (*slot)->cols == cols)
		return *slot;
	mat_free(slot);
	*slot = mat_create_dev(rows, cols);
	if (*slot)
		mat_try_pin(*slot);
	return *slot;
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

static void softmax_inplace(ann_real *x, int n, ann_real *tmp)
{
	vec in;
	vec out;
	int i;

	if (!x || !tmp || n <= 0)
		return;
	in.data = x;
	in.n = n;
	out.data = tmp;
	out.n = n;
	if (vec_softmax(&out, &in) == 0) {
		for (i = 0; i < n; i++)
			x[i] = tmp[i];
	}
}

static lm *lm_create_with(vocab *v, bpe *tok, int tied)
{
	lm *model;
	int i;
	int n;

	if (!v)
		return NULL;
	lm_shape_freeze();
	model = malloc(sizeof(lm));
	if (!model) {
		vocab_free(&v);
		return NULL;
	}
	model->vocab = v;
	model->bpe = tok;
	model->embed = NULL;
	model->ln_f = NULL;
	model->vocab_size = vocab_size(model->vocab);
	if (!tied)
		model->embed = embed_create(model->vocab_size);
	model->tr = transformer_create();
	model->w_head = mat_create(LM_D_MODEL, model->vocab_size);
	model->b_head = vec_create(model->vocab_size);
	model->dw_head = mat_create(LM_D_MODEL, model->vocab_size);
	model->db_head = vec_create(model->vocab_size);
	if (tied)
		model->embed = embed_create_tied(model->w_head, model->dw_head);
	model->ln_f = lm_arch_cur.final_norm ? layernorm_create() : NULL;
	g_lm_rope = lm_arch_cur.rope;
	if (!model->embed || !model->tr || !model->w_head || !model->b_head
	    || !model->dw_head || !model->db_head
	    || (lm_arch_cur.final_norm && !model->ln_f)) {
		model->bpe = NULL;	/* caller keeps ownership on failure */
		lm_free(&model);
		return NULL;
	}
	n = model->w_head->rows * model->w_head->cols;
	for (i = 0; i < n; i++)
		model->w_head->data[i] = rand_w();
	vec_fill(model->b_head, 0.0);
	lm_zero_grad(model);
	/* G1: persistent device twins for head weights/grads (no-op on CPU). */
	mat_try_pin(model->w_head);
	mat_try_pin(model->dw_head);
	return model;
}

lm *lm_create(void)
{
	return lm_create_with(vocab_byte_create(), NULL, 0);
}

lm *lm_create_vocab(int vocab_size)
{
	return lm_create_with(vocab_sized_create(vocab_size), NULL, 0);
}

lm *lm_create_bpe(bpe *tok)
{
	lm *model;

	if (!tok)
		return NULL;
	model = lm_create_with(bpe_vocab_create(tok), tok, 0);
	if (!model)
		return NULL;
	return model;
}

lm *lm_create_bpe_tied(bpe *tok)
{
	if (!tok)
		return NULL;
	return lm_create_with(bpe_vocab_create(tok), tok, 1);
}

int lm_attach_bpe(lm *model, bpe *tok)
{
	vocab *v;

	if (!model || !tok || tok->vocab_size != model->vocab_size)
		return -1;
	v = bpe_vocab_create(tok);
	if (!v)
		return -1;
	vocab_free(&model->vocab);
	bpe_free(&model->bpe);
	model->vocab = v;
	model->bpe = tok;
	return 0;
}

int lm_encode(const lm *model, const char *text, int *ids, int max_ids)
{
	if (model && model->bpe)
		return bpe_encode(model->bpe, text, ids, max_ids);
	return tokenize_encode(text, ids, max_ids);
}

int lm_decode(const lm *model, const int *ids, int n_ids, char *out, int out_cap)
{
	if (model && model->bpe)
		return bpe_decode(model->bpe, ids, n_ids, out, out_cap);
	return tokenize_decode(ids, n_ids, out, out_cap);
}

void lm_free(lm **model)
{
	if (!model || !*model)
		return;
	vocab_free(&(*model)->vocab);
	bpe_free(&(*model)->bpe);
	embed_free(&(*model)->embed);
	transformer_free(&(*model)->tr);
	mat_free(&(*model)->w_head);
	vec_free(&(*model)->b_head);
	mat_free(&(*model)->dw_head);
	vec_free(&(*model)->db_head);
	layernorm_free(&(*model)->ln_f);
	free(*model);
	*model = NULL;
}

void lm_zero_grad(lm *model)
{
	if (!model)
		return;
	embed_zero_grad(model->embed);
	transformer_zero_grad(model->tr);
	mat_zero(model->dw_head);
	vec_zero(model->db_head);
	if (model->ln_f)
		layernorm_zero_grad(model->ln_f);
}

/*
** mode 0: upload weight twin; 1: weight host-dirty; 2: grad to host;
** 3: pull device-authoritative weight to host (state stays "synced");
** 4: zero grad on host + device twin (no H2D of zeros later);
** 5: free grad device twin (inference/eval never runs backward).
*/
static void wgrad_visit(int mode, mat *w, mat *dw)
{
	if (mode == 0)
		(void)mat_sync_device(w);
	else if (mode == 1)
		mat_host_dirty(w);
	else if (mode == 2)
		(void)mat_ensure_host(dw);
	else if (mode == 3)
		(void)mat_pull_host(w);
	else if (mode == 4)
		mat_zero_dev(dw);
	else
		mat_device_free(dw);
}

/* Visit every weight/grad mat pair that has a GPU consumer (GEMM/outer). */
static void lm_each_wgrad(lm *model, int mode)
{
	int i;
	tblock *b;

	if (!model)
		return;
	wgrad_visit(mode, model->w_head, model->dw_head);
	if (!model->tr)
		return;
	for (i = 0; i < model->tr->n_blocks; i++) {
		b = &model->tr->blocks[i];
		wgrad_visit(mode, b->attn->wq, b->attn->dwq);
		wgrad_visit(mode, b->attn->wk, b->attn->dwk);
		wgrad_visit(mode, b->attn->wv, b->attn->dwv);
		wgrad_visit(mode, b->attn->wo, b->attn->dwo);
		wgrad_visit(mode, b->ffn->w1, b->ffn->dw1);
		wgrad_visit(mode, b->ffn->w2, b->ffn->dw2);
	}
}

void lm_weights_to_device(lm *model)
{
	lm_each_wgrad(model, 0);
	/* Bias / LN vectors: drop device copies cached from an older model. */
	gpu_half_wt_invalidate(NULL);
}

void lm_weights_host_dirty(lm *model)
{
	lm_each_wgrad(model, 1);
	if (model && model->embed)
		mat_host_dirty(model->embed->table);
	gpu_half_wt_invalidate(NULL);
}

void lm_weights_ensure_host(lm *model)
{
	lm_each_wgrad(model, 3);
	if (model && model->embed)
		(void)mat_pull_host(model->embed->table);
}

void lm_wgrads_zero_device(lm *model)
{
	lm_each_wgrad(model, 4);
}

void lm_wgrads_free_device(lm *model)
{
	lm_each_wgrad(model, 5);
	if (model && model->embed && !model->embed->tied)
		mat_device_free(model->embed->dtable);
}

void lm_grads_ensure_host(lm *model)
{
	lm_each_wgrad(model, 2);
}

lm_cache *lm_cache_create(int n)
{
	lm_cache *c;

	if (n <= 0)
		return NULL;
	c = malloc(sizeof(lm_cache));
	if (!c)
		return NULL;
	memset(c, 0, sizeof(*c));
	c->n = n;
	c->B = 1;
	c->T = n;
	c->ids = calloc((size_t)n, sizeof(int));
	c->hidden = mat_create(n, LM_D_MODEL);
	if (!c->ids || !c->hidden) {
		lm_cache_free(&c);
		return NULL;
	}
	mat_try_pin(c->hidden);
	return c;
}

/*
** Final norm state of a cache. lm_cache (lm.h) has no field for it, so the
** ln_f cache (x_hat, mean, inv_std of the last block's output) and the
** gradient buffer in front of it live in this side table, keyed by the
** cache and created on its first forward with a final norm; reused by every
** later microbatch (no allocation inside a captured step).
*/
#define LNF_SLOTS	32

typedef struct {
	const lm_cache	*c;
	ln_cache	*lnc;
	mat		*dpre;
} lnf_slot;

static lnf_slot g_lnf[LNF_SLOTS];

static lnf_slot *lnf_find(const lm_cache *c)
{
	int i;

	for (i = 0; i < LNF_SLOTS; i++)
		if (g_lnf[i].c == c)
			return &g_lnf[i];
	return NULL;
}

static void lnf_release(const lm_cache *c)
{
	lnf_slot *s = lnf_find(c);

	if (!s)
		return;
	ln_cache_free(&s->lnc);
	mat_free(&s->dpre);
	s->c = NULL;
}

static lnf_slot *lnf_get(const lm_cache *c)
{
	lnf_slot *s = lnf_find(c);

	if (s && s->lnc && s->lnc->T == c->n)
		return s;
	if (s)
		lnf_release(c);
	s = lnf_find(NULL);
	if (!s) {
		fprintf(stderr, "lm: more than %d live caches with a final norm\n",
		    LNF_SLOTS);
		return NULL;
	}
	s->lnc = ln_cache_create(c->n);
	s->dpre = NULL;
	if (!s->lnc)
		return NULL;
	s->c = c;
	return s;
}

/*
** hidden = ln_f(hidden) in place when the model has a final norm, x_hat
** stored for the backward. On the device the output must be FP32 (the head
** gathers its rows), which layernorm_forward_cache does not guarantee in
** BF16 batch mode (it may write only the BF16 twin): gpu_r1b_ln_forward_fp32.
*/
static int lm_final_norm(lm *model, lm_cache *c)
{
	layernorm *ln;
	ln_cache *lnc;
	lnf_slot *s;
	ann_real *xp;
	ann_real *xh;

	ln = model->ln_f;
	if (!ln)
		return 0;
	s = lnf_get(c);
	if (!s)
		return -1;
	lnc = s->lnc;
	lnc->x_src = NULL;
	if (!lnc->x_hat) {
		lnc->x_hat = mat_create_dev(lnc->T, LM_D_MODEL);
		if (!lnc->x_hat)
			return -1;
	}
	mat_try_pin(c->hidden);
	mat_try_pin(lnc->x_hat);
	xp = mat_compute_ptr(c->hidden);
	xh = mat_compute_ptr(lnc->x_hat);
	if (xp && xh && xp == c->hidden->d_data
	    && (ln->rms ? gpu_r1b_rms_forward_fp32(xp, xp, ln->gamma->data,
	    xh, lnc->inv_std->data, lnc->T, LM_D_MODEL, ln->eps)
	    : gpu_r1b_ln_forward_fp32(xp, xp, ln->gamma->data,
	    ln->beta->data, xh, lnc->mean->data, lnc->inv_std->data, lnc->T,
	    LM_D_MODEL, ln->eps)) == 0) {
		mat_mark_written(c->hidden, xp);
		mat_mark_written(lnc->x_hat, xh);
		return 0;
	}
	return layernorm_forward_cache(c->hidden, ln, lnc);
}

void lm_cache_free(lm_cache **c)
{
	if (!c || !*c)
		return;
	lnf_release(*c);
	free((*c)->ids);
	mat_free(&(*c)->hidden);
	transformer_cache_free(&(*c)->trc);
	free(*c);
	*c = NULL;
}

int lm_forward_cache(lm *model, const int *ids, int n, lm_cache *c)
{
	int i;

	if (!model || !ids || !c || n <= 0 || c->n != n || c->B != 1)
		return -1;
	for (i = 0; i < n; i++)
		c->ids[i] = ids[i];
	/* Reuse persistent transformer cache when sequence length matches. */
	if (!c->trc || c->trc->T != n || c->trc->B != 1) {
		transformer_cache_free(&c->trc);
		c->trc = transformer_cache_create(n, model->tr);
	}
	if (!c->trc)
		return -1;
	if (embed_lookup(c->hidden, model->embed, ids, n) != 0)
		return -1;
	if (!g_lm_rope)
		posenc_sinusoidal_add(c->hidden);
	if (transformer_forward_cache(c->hidden, model->tr, c->trc) != 0)
		return -1;
	return lm_final_norm(model, c);
}

int lm_forward(mat *hidden, const lm *model, const int *ids, int n)
{
	lm_cache *c;
	int rc;

	if (!hidden || !model || !ids || n <= 0)
		return -1;
	c = lm_cache_create(n);
	if (!c)
		return -1;
	rc = lm_forward_cache((lm *)model, ids, n, c);
	if (rc == 0)
		copy_mat(hidden, c->hidden);
	lm_cache_free(&c);
	return rc;
}

int lm_logits_at(vec *logits, const lm *model, const mat *hidden, int t)
{
	mat hrow;
	mat lrow;
	int v;
	const ann_real *h;

	if (!logits || !model || !hidden || !logits->data)
		return -1;
	/* Forward leaves the row on the device twin. Host data is still the
	** mat_create zeros, so reading it samples the bias and repeats one id. */
	if (mat_pull_host((mat *)hidden) != 0 || !hidden->data)
		return -1;
	if (t < 0 || t >= hidden->rows)
		return -1;
	if (logits->n != model->vocab_size)
		return -1;
	h = &hidden->data[t * hidden->cols];
	{
		/* Stack row views start host-only. The GEMM may pin a twin. */
		hrow.data = (ann_real *)h;
		hrow.d_data = NULL;
		hrow.on_device = MAT_DEV_HOST;
		hrow.rows = 1;
		hrow.cols = LM_D_MODEL;
		lrow.data = logits->data;
		lrow.d_data = NULL;
		lrow.on_device = MAT_DEV_HOST;
		lrow.rows = 1;
		lrow.cols = model->vocab_size;
		if (mat_mul(&lrow, &hrow, model->w_head) != 0)
			return -1;
		/* BATCH GEMM attaches a twin to the stack view and leaves the
		** result there; pull it into logits and drop the twin. */
		if (mat_ensure_host(&lrow) != 0) {
			mat_device_free(&lrow);
			return -1;
		}
		mat_device_free(&lrow);
	}
	for (v = 0; v < model->vocab_size; v++)
		logits->data[v] += model->b_head->data[v];
	return 0;
}

/*
** H1: batched LM head + softmax-CE over all T-1 predicting positions.
**   logits = hidden[0:T-1] @ W_head + b      (one GEMM, GPU when available)
**   delta  = softmax(logits) - onehot(next)  (gpu_softmax_rows or host rows)
**   dW_head += H^T delta                     (one GEMM via mat_outer_add)
**   dhidden = delta W_head^T                 (one OP_T GEMM via mat_mul_wt)
**   db_head += column sums of delta
** The T x V logits/delta matrix is built once and reused in place.
*/
/* logits += b_head on every row (GPU pass, host loop otherwise). */
static void head_bias_add(lm *model, mat *delta, int rows)
{
	ann_real *dp;
	ann_real *row;
	int V;
	int t;
	int v;

	V = model->vocab_size;
	dp = mat_compute_ptr(delta);
	if (dp && gpu_bias_row_add(dp, model->b_head->data, rows, V) == 0)
		mat_mark_written(delta, dp);
	else {
		(void)mat_ensure_host(delta);
		for (t = 0; t < rows; t++) {
			row = &delta->data[(size_t)t * V];
			for (v = 0; v < V; v++)
				row[v] += model->b_head->data[v];
		}
		mat_host_dirty(delta);
	}
}

/*
** Host z-loss CE over the logits rows of delta (bias added): per target row,
** lse = log sum exp(logits), p = softmax, delta = p - onehot + 2 coef lse p
** (the gradient of CE + coef lse^2), db_head += delta; masked rows get zero.
** *ce_sum = the plain CE summed over target rows (z is a training term only).
*/
static int ce_rows_host_z(lm *model, mat *delta, const int *tgt, int rows,
	double coef, double *ce_sum)
{
	ann_real *row;
	double m;
	double s;
	double lse;
	double g;
	double p;
	double z_sum;
	int n;
	int V;
	int t;
	int v;

	if (mat_ensure_host(delta) != 0)
		return -1;
	V = model->vocab_size;
	*ce_sum = 0.0;
	z_sum = 0.0;
	n = 0;
	for (t = 0; t < rows; t++) {
		row = &delta->data[(size_t)t * V];
		if (tgt[t] < 0) {
			memset(row, 0, (size_t)V * sizeof(ann_real));
			continue;
		}
		m = row[0];
		for (v = 1; v < V; v++)
			if (row[v] > m)
				m = row[v];
		s = 0.0;
		for (v = 0; v < V; v++)
			s += exp((double)row[v] - m);
		lse = m + log(s);
		p = exp((double)row[tgt[t]] - lse);
		*ce_sum += -log(p < 1e-12 ? 1e-12 : p);
		z_sum += lse * lse;
		n++;
		g = 1.0 + 2.0 * coef * lse;
		for (v = 0; v < V; v++)
			row[v] = (ann_real)(exp((double)row[v] - lse) * g);
		row[tgt[t]] -= 1.0f;
		for (v = 0; v < V; v++)
			model->db_head->data[v] += row[v];
	}
	g_z_last = n > 0 ? coef * z_sum / (double)n : 0.0;
	mat_host_dirty(delta);
	return 0;
}

/*
** Shared CE core: hv is rows x D (hidden of the predicting positions), tgt[t]
** the target of row t. Fills dhv (rows x D, host view) with dL/dhidden and
** accumulates dW_head / db_head. Also used by the packed path with gathered rows.
*/
static int ce_rows_backward(lm *model, const mat *hv, const int *tgt, int rows,
	mat *dhv, double *mean_ce_out, int tgt_dev)
{
	mat *delta;
	ann_real *tmp;
	ann_real *row;
	double ce_sum;
	double p;
	int V;
	int t;
	int v;
	int n_valid;	/* rows with a target; tgt -1 = masked (no loss) */
	ann_real *ce_dp;	/* fused: logits buffer now holding the BF16 delta */
	int bias_pending;	/* head bias left to the fused CE kernel */
	int rc;
	double zc;	/* z-loss coefficient, 0 = off (the legacy steps) */

	ce_dp = NULL;
	bias_pending = 0;
	zc = g_z_loss;
	V = model->vocab_size;
	n_valid = 0;
	/*
	** tgt_dev: device targets (gpu_ce_targets_staged), every row has one
	** and only the device CE below can read them.
	*/
	if (tgt_dev > 0)
		n_valid = tgt_dev == 1 ? rows : tgt_dev;
	for (t = 0; !tgt_dev && t < rows; t++) {
		if (tgt[t] < -1 || tgt[t] >= V)
			return -1;
		n_valid += tgt[t] >= 0;
	}
	delta = reuse_mat(&g_ce_delta, rows, V);
	if (!delta)
		return -1;
	mat_try_pin(dhv);

	/* 1. logits for every position. */
	{
		if (mat_mul(delta, hv, model->w_head) != 0)
			goto fail;
		/*
		** The fused CE kernel below adds the bias at its load (same
		** FP32 add, one 268 MB pass fewer); added here when it is off
		** and before the FP32 steps when it does not apply.
		*/
		bias_pending = gpu_ce_bias_fused();
		if (!bias_pending)
			head_bias_add(model, delta, rows);
	}

	/*
	** z-loss: the log-sum-exp of each row is needed with the softmax, so
	** softmax, CE, delta and z term are one pass of their own (device
	** kernel, else host rows) instead of steps 2 and 3 below.
	*/
	if (zc > 0.0) {
		ann_real *dp = mat_compute_ptr(delta);

		ce_sum = -1.0;
		rc = dp && dp == delta->d_data
		    ? gpu_r1b_ce_zloss_bf16(dp, tgt, rows, V, zc,
		    bias_pending ? model->b_head->data : NULL,
		    model->db_head->data, mean_ce_out ? &ce_sum : NULL) : -1;
		if (rc == -2)
			goto fail;
		if (rc == 0) {
			ce_dp = dp;
			mat_mark_written(delta, dp);
			g_z_state = 2;
			g_z_coef = zc;
			g_z_rows = n_valid;
			if (mean_ce_out)
				*mean_ce_out = n_valid > 0 && ce_sum >= 0.0
				    ? ce_sum * (double)rows / (double)n_valid
				    : -1.0;
			goto gemms;
		}
		if (bias_pending)
			head_bias_add(model, delta, rows);
		rc = dp && dp == delta->d_data
		    ? gpu_r1b_ce_zloss(dp, tgt, rows, V, zc,
		    model->db_head->data, mean_ce_out ? &ce_sum : NULL) : -1;
		if (rc == -2)
			goto fail;
		if (rc == 0) {
			mat_mark_written(delta, dp);
			g_z_state = 2;
			g_z_coef = zc;
			g_z_rows = n_valid;
			if (mean_ce_out)
				*mean_ce_out = n_valid > 0 && ce_sum >= 0.0
				    ? ce_sum * (double)rows / (double)n_valid
				    : -1.0;
			goto gemms;
		}
		if (tgt_dev || ce_rows_host_z(model, delta, tgt, rows, zc,
		    &ce_sum) != 0)
			goto fail;
		g_z_state = 1;
		if (mean_ce_out)
			*mean_ce_out = n_valid > 0 ? ce_sum / (double)n_valid
			    : -1.0;
		goto gemms;
	}
	g_z_state = 0;

	/*
	** 2+3 in one kernel for BF16 batch training: softmax, CE, db_head and
	** the delta as BF16 only, in place over the logits, for the two GEMMs
	** below (gpu_ce_softmax_delta_bf16). The FP32 delta is never formed.
	*/
	{
		ann_real *dp = mat_compute_ptr(delta);

		ce_sum = -1.0;
		rc = zc == 0.0 && dp && dp == delta->d_data
		    ? gpu_ce_softmax_delta_bf16(dp, tgt, rows, V,
		    bias_pending ? model->b_head->data : NULL,
		    model->db_head->data, mean_ce_out ? &ce_sum : NULL) : -1;
		if (rc == -2)
			goto fail;
		if (rc == 0) {
			ce_dp = dp;
			mat_mark_written(delta, dp);
			if (mean_ce_out)
				*mean_ce_out = n_valid > 0 && ce_sum >= 0.0
				    ? ce_sum * (double)rows / (double)n_valid
				    : -1.0;
			goto gemms;
		}
		if (bias_pending)
			head_bias_add(model, delta, rows);
	}

	/* 2. softmax rows (GPU first, host rows otherwise). */
	{
		ann_real *dp = mat_compute_ptr(delta);

		if (dp && gpu_softmax_rows(dp, rows, V) == 0)
			mat_mark_written(delta, dp);
		else {
			(void)mat_ensure_host(delta);
			if (gpu_softmax_rows(delta->data, rows, V) != 0) {
				tmp = malloc((size_t)V * sizeof(ann_real));
				if (!tmp)
					goto fail;
				for (t = 0; t < rows; t++)
					softmax_inplace(&delta->data[(size_t)t * V],
					    V, tmp);
				free(tmp);
			}
			mat_host_dirty(delta);
		}
	}

	/*
	** 3. S1: CE delta + db_head on GPU when softmax left delta device-side
	** (no full logits D2H). Host fallback otherwise.
	*/
	{
		ann_real *dp = mat_compute_ptr(delta);

		ce_sum = -1.0;
		if (dp
		    && gpu_ce_delta_from_softmax(dp, tgt, rows, V,
		    model->db_head->data, mean_ce_out ? &ce_sum : NULL) == 0) {
			mat_mark_written(delta, dp);
			/* Device mean is over all rows; rescale to target rows. */
			if (mean_ce_out)
				*mean_ce_out = n_valid > 0 && ce_sum >= 0.0
				    ? ce_sum * (double)rows / (double)n_valid
				    : -1.0;
		} else if (tgt_dev)
			goto fail;
		else {
			(void)mat_ensure_host(delta);
			ce_sum = 0.0;
			for (t = 0; t < rows; t++) {
				row = &delta->data[(size_t)t * V];
				if (tgt[t] < 0) {
					memset(row, 0, (size_t)V * sizeof(ann_real));
					continue;
				}
				p = (double)row[tgt[t]];
				if (p < 1e-12)
					p = 1e-12;
				ce_sum += -log(p);
				row[tgt[t]] -= 1.0f;
				for (v = 0; v < V; v++)
					model->db_head->data[v] += row[v];
			}
			if (mean_ce_out)
				*mean_ce_out = n_valid > 0
				    ? ce_sum / (double)n_valid : -1.0;
			mat_host_dirty(delta);
		}
	}

gemms:
	/* 4. dW_head += H^T delta. */
	if (mat_outer_add(model->dw_head, hv, delta) != 0)
		goto fail;

	/* 5. dhv = delta W_head^T. */
	if (mat_mul_wt(dhv, delta, model->w_head) != 0)
		goto fail;
	/* Fused: both GEMMs must have read the BF16 delta, not the FP32 buffer. */
	if (ce_dp && gpu_ce_bf16_delta_done(ce_dp) != 0)
		return -1;
	return 0;
fail:
	if (ce_dp)
		(void)gpu_ce_bf16_delta_done(ce_dp);
	/* Keep g_ce_delta for reuse; caller sees failure. */
	return -1;
}

/*
** H1: batched LM head + softmax-CE over all T-1 predicting positions.
**   logits = hidden[0:T-1] @ W_head + b      (one GEMM, GPU when available)
**   delta  = softmax(logits) - onehot(next)  (gpu_softmax_rows or host rows)
**   dW_head += H^T delta                     (one GEMM via mat_outer_add)
**   dhidden = delta W_head^T                 (one OP_T GEMM via mat_mul_wt)
**   db_head += column sums of delta
** The T x V logits/delta matrix is built once and reused in place.
*/
int lm_loss_backward(lm *model, const lm_cache *c, const int *ids, int n,
	mat *dhidden, double *mean_ce)
{
	mat hv;
	mat dhv;
	int rows;

	if (!model || !c || !ids || !dhidden || n < 2)
		return -1;
	rows = n - 1;
	if (!c->hidden || c->hidden->rows < rows || c->hidden->cols != LM_D_MODEL
	    || dhidden->rows < rows || dhidden->cols != LM_D_MODEL)
		return -1;
	/* Row-prefix view of hidden (contiguous): shares host and device twin. */
	hv.data = c->hidden->data;
	hv.d_data = c->hidden->d_data;
	hv.on_device = c->hidden->on_device;
	hv.rows = rows;
	hv.cols = LM_D_MODEL;
	/* Last row has no loss term. */
	mat_zero(dhidden);
	dhv.data = dhidden->data;
	dhv.d_data = NULL;
	dhv.on_device = MAT_DEV_HOST;
	dhv.rows = rows;
	dhv.cols = LM_D_MODEL;
	if (ce_rows_backward(model, &hv, ids + 1, rows, &dhv, mean_ce, 0) != 0)
		return -1;
	mat_host_dirty(dhidden);
	return 0;
}

/*
** B8: the input gradient stays in transformer_backward's own device buffer
** and goes straight to the embedding scatter: no 16 MB host dx created,
** uploaded and freed (cudaFree synchronises the device) per microbatch.
** ANN_MB_NOSYNC=0 restores the copy.
*/
static int lm_mb_nosync_on(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ANN_MB_NOSYNC");

		on = (e && e[0] == '0') ? 0 : 1;
	}
	return on;
}

int lm_backward(lm *model, const mat *dhidden, const lm_cache *c)
{
	mat *dx;

	if (!model || !dhidden || !c || !c->trc)
		return -1;
	/* Final norm: dhidden is the gradient of its output; the blocks get its input's. */
	if (model->ln_f) {
		lnf_slot *s = lnf_find(c);

		if (!s || !s->lnc)
			return -1;
		if (!s->dpre) {
			s->dpre = mat_create_dev(c->n, LM_D_MODEL);
			if (!s->dpre)
				return -1;
			mat_try_pin(s->dpre);
		}
		if (layernorm_backward(s->dpre, dhidden, model->ln_f, s->lnc)
		    != 0)
			return -1;
		dhidden = s->dpre;
	}
	if (lm_mb_nosync_on()) {
		const mat *g;

		if (transformer_backward_ref(&g, dhidden, model->tr, c->trc) != 0)
			return -1;
		/* posenc is constant add — gradient passes through unchanged */
		return embed_backward(model->embed, g, c->ids, c->n);
	}
	dx = mat_create(c->n, LM_D_MODEL);
	if (!dx)
		return -1;
	if (transformer_backward(dx, dhidden, model->tr, c->trc) != 0) {
		mat_free(&dx);
		return -1;
	}
	/* posenc is constant add — gradient passes through unchanged */
	if (embed_backward(model->embed, dx, c->ids, c->n) != 0) {
		mat_free(&dx);
		return -1;
	}
	mat_free(&dx);
	return 0;
}

lm_cache *lm_cache_create_packed(int B, int T)
{
	lm_cache *c;

	if (B <= 0 || T < 2)
		return NULL;
	if (B == 1)
		return lm_cache_create(T);
	c = malloc(sizeof(lm_cache));
	if (!c)
		return NULL;
	memset(c, 0, sizeof(*c));
	c->B = B;
	c->T = T;
	c->n = B * T;
	c->ids = calloc((size_t)c->n, sizeof(int));
	c->hidden = mat_create_dev(c->n, LM_D_MODEL);
	/* n_blocks / heads are the LM_* constants (transformer_create). */
	if (c->ids && c->hidden)
		c->trc = transformer_cache_create_packed_dims(B, T,
		    LM_N_BLOCKS, LM_N_HEADS, LM_D_HEAD);
	if (!c->ids || !c->hidden || !c->trc) {
		lm_cache_free(&c);
		return NULL;
	}
	mat_try_pin(c->hidden);
	return c;
}

int lm_forward_cache_packed(lm *model, const int *ids, int B, int T,
	lm_cache *c)
{
	int b;
	int t;
	int n;

	if (!model || !ids || !c || B <= 0 || T < 2 || c->B != B || c->T != T
	    || c->n != B * T)
		return -1;
	n = c->n;
	if (B == 1)
		return lm_forward_cache(model, ids, n, c);
	if (!c->trc || c->trc->B != B || c->trc->Tseq != T) {
		transformer_cache_free(&c->trc);
		c->trc = transformer_cache_create_packed(B, T, model->tr);
	}
	if (!c->trc)
		return -1;
	memcpy(c->ids, ids, (size_t)n * sizeof(int));
	/* Embed all B*T ids once, then add positions restarting per sequence. */
	if (embed_lookup(c->hidden, model->embed, ids, n) != 0)
		return -1;
	/* S2: GPU posenc when hidden is device-resident after embed gather. */
	if (!g_lm_rope) {
		ann_real *hp = mat_compute_ptr(c->hidden);

		if (!hp
		    || gpu_posenc_add_packed(hp, B, T, LM_D_MODEL) != 0) {
			(void)mat_ensure_host(c->hidden);
			for (b = 0; b < B; b++)
				for (t = 0; t < T; t++)
					posenc_add_row(&c->hidden->data[
					    (size_t)(b * T + t) * LM_D_MODEL],
					    t);
			mat_host_dirty(c->hidden);
		} else
			mat_mark_written(c->hidden, hp);
	}
	if (transformer_forward_cache(c->hidden, model->tr, c->trc) != 0)
		return -1;
	return lm_final_norm(model, c);
}

/*
** Packed CE: gather hidden rows t = 0..T-2 of every sequence into a compact
** (B*(T-1)) x D matrix, run ONE head GEMM / softmax / dW_head GEMM over all of
** them, then scatter dhidden back (the last row of each sequence stays zero).
*/
int lm_loss_backward_packed(lm *model, const lm_cache *c, const int *ids,
	int B, int T, mat *dhidden, double *mean_ce)
{
	return lm_loss_backward_packed_lens(model, c, ids, B, T, NULL, dhidden,
	    mean_ce);
}

/* Chat fine-tune: per-position loss mask (B*T bytes), NULL = every token. */
static const unsigned char *g_loss_mask;

void lm_loss_set_mask(const unsigned char *mask)
{
	g_loss_mask = mask;
}

/* Target of input position i: -1 when the next token is masked. */
static int packed_target(const int *ids, int i)
{
	if (g_loss_mask && !g_loss_mask[i + 1])
		return -1;
	return ids[i + 1];
}

int lm_loss_backward_packed_lens(lm *model, const lm_cache *c, const int *ids,
	int B, int T, const int *lens, mat *dhidden, double *mean_ce)
{
	mat *hc;
	mat *dhc;
	int *tgt;
	const int *dtgt;
	int rows;
	int b;
	int t;
	int L;
	int rc;
	size_t rb;

	if (!model || !c || !ids || !dhidden || B <= 0 || T < 2 || c->B != B
	    || c->T != T || !c->hidden || dhidden->rows < B * T
	    || dhidden->cols != LM_D_MODEL)
		return -1;
	if (B == 1 && (!lens || lens[0] >= T) && !g_loss_mask)
		return lm_loss_backward(model, c, ids, T, dhidden, mean_ce);
	rows = B * (T - 1);
	/*
	** FP8 requires M % 16 == 0: B*(T-1) (e.g. 2046) misses it and forces
	** the 100k-vocab head GEMMs back to BF16. Run directly on all B*T rows
	** with the last position of each sequence masked (tgt = -1): no pack /
	** unpack pass, and M = B*T (2048) hits the FP8 tensor-core path.
	*/
	if (gpu_fp8() && !lens && !g_loss_mask && (rows & 15) != 0
	    && ((B * T) & 15) == 0 && c->hidden->rows == B * T
	    && dhidden->rows == B * T) {
		int all_rows = B * T;
		const int *pdtgt = gpu_ce_targets_staged_padded(ids, B, T);

		if (pdtgt)
			return ce_rows_backward(model, c->hidden, pdtgt,
			    all_rows, dhidden, mean_ce, rows);
		tgt = malloc((size_t)all_rows * sizeof(int));
		if (!tgt)
			return -1;
		for (b = 0; b < B; b++) {
			for (t = 0; t < T - 1; t++)
				tgt[b * T + t] = ids[b * T + t + 1];
			tgt[b * T + T - 1] = -1;
		}
		rc = ce_rows_backward(model, c->hidden, tgt, all_rows, dhidden,
		    mean_ce, 0);
		free(tgt);
		return rc;
	}
	rb = (size_t)LM_D_MODEL * sizeof(ann_real);
	hc = reuse_mat(&g_pack_hc, rows, LM_D_MODEL);
	dhc = reuse_mat(&g_pack_dhc, rows, LM_D_MODEL);
	/* Staged ids (graph mode): the targets are built on the device. */
	dtgt = !lens && !g_loss_mask ? gpu_ce_targets_staged(ids, B, T) : NULL;
	tgt = dtgt ? NULL : malloc((size_t)rows * sizeof(int));
	if (!hc || !dhc || (!tgt && !dtgt)) {
		free(tgt);
		return -1;
	}
	mat_try_pin(dhidden);
	/* Gather: one kernel on the device; else host. */
	if (c->hidden->d_data && c->hidden->on_device != MAT_DEV_HOST
	    && hc->d_data && gpu_available()
	    && gpu_pack_seq_rows(hc->d_data, c->hidden->d_data, B, T,
	    LM_D_MODEL) == 0) {
		for (b = 0; tgt && b < B; b++)
			for (t = 0; t < T - 1; t++)
				tgt[b * (T - 1) + t] = packed_target(ids, b * T + t);
		hc->on_device = MAT_DEV_DEVICE;
		goto gather_done;
	}
	(void)mat_ensure_host(c->hidden);
	for (b = 0; b < B; b++) {
		memcpy(&hc->data[(size_t)b * (T - 1) * LM_D_MODEL],
		    &c->hidden->data[(size_t)b * T * LM_D_MODEL],
		    (size_t)(T - 1) * rb);
		for (t = 0; tgt && t < T - 1; t++)
			tgt[b * (T - 1) + t] = packed_target(ids, b * T + t);
	}
	mat_host_dirty(hc);
gather_done:
	rc = ce_rows_backward(model, hc, dtgt ? dtgt : tgt, rows, dhc, mean_ce,
	    dtgt != NULL);
	if (rc == 0) {
		mat_zero_dev(dhidden);
		if (dhc->d_data && dhc->on_device != MAT_DEV_HOST
		    && dhidden->d_data && gpu_available()
		    && gpu_unpack_seq_rows(dhidden->d_data, dhc->d_data, B, T,
		    LM_D_MODEL) == 0) {
			dhidden->on_device = MAT_DEV_DEVICE;
		} else {
			(void)mat_ensure_host(dhc);
			(void)mat_ensure_host(dhidden);
			for (b = 0; b < B; b++)
				memcpy(&dhidden->data[(size_t)b * T * LM_D_MODEL],
				    &dhc->data[(size_t)b * (T - 1) * LM_D_MODEL],
				    (size_t)(T - 1) * rb);
			mat_host_dirty(dhidden);
		}
		/* E8: zero grads for pad predict positions (t >= L-1). */
		if (lens) {
			(void)mat_ensure_host(dhidden);
			for (b = 0; b < B; b++) {
				L = lens[b];
				if (L < 2)
					L = 2;
				if (L > T)
					L = T;
				for (t = L - 1; t < T; t++)
					memset(&dhidden->data[
					    (size_t)(b * T + t) * LM_D_MODEL],
					    0, rb);
			}
			mat_host_dirty(dhidden);
		}
	}
	free(tgt);
	return rc;
}

int lm_backward_packed(lm *model, const mat *dhidden, const lm_cache *c)
{
	if (!model || !dhidden || !c || !c->trc || dhidden->rows != c->n)
		return -1;
	/* c->n = B*T rows: transformer_backward / embed_backward are row-wise. */
	{
		int rc = lm_backward(model, dhidden, c);

		gpu_grad_twins_clear();	/* no BF16 gradient twin outlives its microbatch */
		return rc;
	}
}

/*
** S4: CUDA-graph microbatch (--cuda-graphs). The first microbatch after
** every optimizer step runs uncaptured: it rebuilds the BF16 weight twins
** and re-uploads the biases, and leaves every lazily sized buffer and pool
** block in place. The next one with the same B and T is captured once
** (the capture only records; the graph is then launched) and every later
** one replays it: the same kernels on the same addresses, with the new
** token ids staged into the graph's fixed device buffer beforehand.
** Replay is refused (and the graph captured again) whenever an address it
** holds may have changed owner (gpu_graph_replayable); a capture that
** needed anything illegal is dropped, and after LM_GRAPH_MAX_FAILS of those
** the run goes on uncaptured.
*/
#define LM_GRAPH_MAX_FAILS	3

static struct {
	int		on;
	int		B;
	int		T;
	int		warm;		/* an uncaptured microbatch ran in epoch */
	unsigned	epoch;
	int		ready;
	int		fails;
	long		replays;
} g_graph;

void lm_graph_enable(int on)
{
	memset(&g_graph, 0, sizeof(g_graph));
	g_graph.on = on ? 1 : 0;
	gpu_graph_set_mode(g_graph.on);
}

/* Drop the captured graph (its buffers were reused): the next steady microbatch captures again. */
void lm_graph_invalidate(void)
{
	if (!g_graph.ready)
		return;
	g_graph.ready = 0;
	gpu_graph_destroy();
}

long lm_graph_replays(void)
{
	return g_graph.replays;
}

static int graph_body(lm *model, lm_cache *c, mat *dh, const int *ids, int B,
	int T, double *mean_ce)
{
	if (lm_forward_cache_packed(model, ids, B, T, c) != 0
	    || lm_loss_backward_packed(model, c, ids, B, T, dh, mean_ce) != 0)
		return -1;
	return lm_backward_packed(model, dh, c);
}

int lm_graph_step(lm *model, lm_cache *c, mat *dh, const int *ids, int B,
	int T, double *mean_ce)
{
	int steady;
	int rc;

	if (!model || !c || !dh || !ids)
		return -1;
	if (!g_graph.on || B < 2 || g_loss_mask || !gpu_graph_supported()
	    || gpu_ids_stage(ids, c->ids, B * T) != 0)
		return graph_body(model, c, dh, ids, B, T, mean_ce);
	if (g_graph.B != B || g_graph.T != T) {
		gpu_graph_destroy();
		g_graph.ready = 0;
		g_graph.warm = 0;
		g_graph.B = B;
		g_graph.T = T;
	}
	steady = g_graph.warm && g_graph.epoch == gpu_param_epoch();
	if (steady && g_graph.ready && gpu_graph_replay() == 0)
		goto replayed;
	g_graph.ready = 0;
	if (steady && g_graph.fails < LM_GRAPH_MAX_FAILS
	    && gpu_graph_begin() == 0) {
		rc = graph_body(model, c, dh, ids, B, T, NULL);
		if (gpu_graph_end() == 0 && rc == 0 && gpu_graph_replay() == 0) {
			static int said;

			if (!said++)
				fprintf(stderr, "[graph] training microbatch captured "
				    "(B=%d T=%d): steady microbatches replay it\n", B, T);
			g_graph.ready = 1;
			goto replayed;
		}
		/* Nothing of the capture ran: do the microbatch for real. */
		gpu_graph_destroy();
		gpu_grad_twins_clear();
		if (++g_graph.fails == LM_GRAPH_MAX_FAILS) {
			const char *why = gpu_graph_last_error();

			fprintf(stderr, "cuda graphs: capture failed %d times%s%s%s, "
			    "training on without graphs (ANN_GRAPH_DEBUG=1 says why)\n",
			    LM_GRAPH_MAX_FAILS, why[0] ? " (" : "", why, why[0] ? ")" : "");
			gpu_graph_set_mode(0);
		}
	}
	rc = graph_body(model, c, dh, ids, B, T, mean_ce);
	gpu_ids_unstage();
	g_graph.warm = 1;
	g_graph.epoch = gpu_param_epoch();
	return rc;
replayed:
	gpu_ids_unstage();
	/* Host-only state the replay did not touch. */
	gpu_grad_twins_clear();
	g_graph.replays++;
	if (mean_ce && gpu_ce_fetch_mean(mean_ce, B * (T - 1)) != 0)
		*mean_ce = -1.0;
	return 0;
}

/*
** Rough working set of one packed step. Per layer, in B*T*D floats: block
** buffers (x_in, ln1, attn_out, x_mid, ln2, ffn_out = 6), LN x_hat (2), attn
** (x_in, q, k, v, concat = 5), FFN (x_in + pre_act + hidden = 1 + 2*D_FF/D) and
** ~6 live backward temporaries; plus attention scores. Head: logits+delta over
** B*(T-1) x V, plus gathered hidden / dhidden. S14 retunes for flash / ckpt.
*/
size_t lm_packed_bytes(int B, int T, int vocab_size)
{
	double per_layer_acts;
	double scores;
	double rows;
	double bytes;
	double live_blocks;
	double safety;

	if (B <= 0 || T <= 0 || vocab_size <= 0)
		return 0;
	rows = (double)B * (double)T;
	/* SwiGLU keeps its 2 D_FF pre-activation beside the D_FF hidden. */
	per_layer_acts = (6.0 + 2.0 + 5.0 + 1.0
	    + (lm_arch_cur.swiglu ? 3.0 : 2.0) * (double)LM_D_FF / LM_D_MODEL
	    + 6.0) * rows * LM_D_MODEL;
	scores = (double)B * LM_N_HEADS * (double)T * (double)T;
	/*
	** S11: checkpoint keeps ~2 live blocks of acts. Tiled flash (S7/40TF):
	** no T×T HBM — only B·H·T logsumexp (~scores/T). Non-flash keeps
	** scores × live layers (or ×N_BLOCKS without ckpt).
	*/
	{
		int n_ckpt = block_act_checkpoint_blocks();

		if (n_ckpt == 0)
			live_blocks = (double)LM_N_BLOCKS;
		else if (n_ckpt < 0 || n_ckpt >= LM_N_BLOCKS)
			live_blocks = 2.0;
		else
			live_blocks = (double)(LM_N_BLOCKS - n_ckpt) + 1.0;
	}
	bytes = per_layer_acts * live_blocks;
	if (attn_flash_enabled())
		bytes += (double)B * LM_N_HEADS * (double)T;	/* Lstat only */
	else
		bytes += scores * live_blocks;
	bytes += 2.0 * rows * (double)vocab_size;	/* logits + delta */
	bytes += 4.0 * rows * LM_D_MODEL;
	/* S14: 1.35× after S12 reuse (was 1.6). */
	safety = 1.35;
	return (size_t)(bytes * sizeof(float) * safety);
}

int lm_batch_auto(int T, int vocab_size, size_t free_bytes, double frac,
	int max_b, int fallback)
{
	int b;
	double budget;

	if (max_b < 1)
		max_b = 1;
	if (fallback < 1)
		fallback = 1;
	if (free_bytes == 0)
		return fallback < max_b ? fallback : max_b;
	if (frac <= 0.0 || frac > 1.0)
		frac = 0.70;	/* was 0.85; leave headroom for Adam/ fragmented VRAM */
	budget = frac * (double)free_bytes;
	/* Reserve cuBLASLt workspace (~64 MiB) so max B does not OOM. */
	if (budget > 64.0 * 1048576.0)
		budget -= 64.0 * 1048576.0;
	for (b = 1; b < max_b; b++)
		if ((double)lm_packed_bytes(b + 1, T, vocab_size) >= budget)
			break;
	return b;
}

/*
** Probe loss of B packed windows in one forward and one head GEMM (the
** per-window lm_nll built a cache, ran a GEMV and a host FP64 softmax per
** row). logits are never softmaxed in place: gpu_ce_nll_rows writes the FP32
** log-sum-exp - target logit of each row; the host sums them in FP64.
** row_nll[b * (T - 1) + t] = CE of token t + 1 of window b. -1 = not
** applicable (host head, no GPU, B == 1): use lm_nll.
*/
#define NLL_HEAD_CHUNK	1024

int lm_nll_rows_packed(lm *model, lm_cache *c, const int *ids, int B, int T,
	float *row_nll)
{
	mat *hc = NULL;
	mat *lg = NULL;
	mat lg_view;
	int lg_owned = 0;
	int *tgt = NULL;
	ann_real *dp;
	int rows;
	int chunk;
	int off;
	int V;
	int b;
	int t;
	int rc = -1;

	if (!model || !c || !ids || !row_nll || B <= 1 || T < 2 || c->B != B
	    || c->T != T || !gpu_available())
		return -1;
	V = model->vocab_size;
	rows = B * (T - 1);
	if (lm_forward_cache_packed(model, ids, B, T, c) != 0)
		goto out;
	hc = mat_create_dev(rows, LM_D_MODEL);
	tgt = malloc((size_t)rows * sizeof(int));
	if (!hc || !tgt)
		goto out;
	if (!c->hidden->d_data || c->hidden->on_device == MAT_DEV_HOST
	    || !hc->d_data
	    || gpu_pack_seq_rows(hc->d_data, c->hidden->d_data, B, T,
	    LM_D_MODEL) != 0)
		goto out;
	hc->on_device = MAT_DEV_DEVICE;
	for (b = 0; b < B; b++)
		for (t = 0; t < T - 1; t++)
			tgt[b * (T - 1) + t] = ids[b * T + t + 1];
	if (g_ce_delta && g_ce_delta->d_data && g_ce_delta->rows >= rows
	    && g_ce_delta->cols == V) {
		lg_view = *g_ce_delta;
		lg_view.rows = rows;
		lg = &lg_view;
		chunk = rows;
	} else {
		chunk = rows < NLL_HEAD_CHUNK ? rows : NLL_HEAD_CHUNK;
		lg = mat_create_dev(chunk, V);
		lg_owned = 1;
	}
	if (!lg)
		goto out;
	for (off = 0; off < rows; off += chunk) {
		int cur = rows - off < chunk ? rows - off : chunk;
		mat hc_sub;
		mat lg_sub;

		hc_sub.data = NULL;
		hc_sub.d_data = hc->d_data + (size_t)off * (size_t)LM_D_MODEL;
		hc_sub.rows = cur;
		hc_sub.cols = LM_D_MODEL;
		hc_sub.on_device = MAT_DEV_DEVICE;
		lg_sub = *lg;
		lg_sub.rows = cur;
		if (mat_mul(&lg_sub, &hc_sub, model->w_head) != 0)
			goto out;
		dp = mat_compute_ptr(&lg_sub);
		if (!dp || dp != lg_sub.d_data
		    || gpu_bias_row_add(dp, model->b_head->data, cur, V) != 0)
			goto out;
		if (gpu_ce_nll_rows(dp, tgt + off, cur, V, row_nll + off) != 0)
			goto out;
	}
	rc = 0;
out:
	mat_free(&hc);
	if (lg_owned)
		mat_free(&lg);
	free(tgt);
	return rc;
}

/* win_nll[b] = mean CE over the T-1 predicting rows of window b. */
int lm_nll_packed(lm *model, lm_cache *c, const int *ids, int B, int T,
	double *win_nll)
{
	float *per;
	int b;
	int t;
	int rc;

	if (!win_nll || B <= 1 || T < 2)
		return -1;
	per = malloc((size_t)B * (size_t)(T - 1) * sizeof(float));
	if (!per)
		return -1;
	rc = lm_nll_rows_packed(model, c, ids, B, T, per);
	for (b = 0; rc == 0 && b < B; b++) {
		double s = 0.0;

		for (t = 0; t < T - 1; t++)
			s += (double)per[b * (T - 1) + t];
		win_nll[b] = s / (double)(T - 1);
	}
	free(per);
	return rc;
}

double lm_nll(const lm *model, const int *ids, int n)
{
	mat *hidden;
	vec *logits;
	double loss;
	int t;
	int count;

	if (!model || !ids || n < 2)
		return -1.0;
	hidden = mat_create(n, LM_D_MODEL);
	logits = vec_create(model->vocab_size);
	if (!hidden || !logits) {
		mat_free(&hidden);
		vec_free(&logits);
		return -1.0;
	}
	if (lm_forward(hidden, model, ids, n) != 0) {
		mat_free(&hidden);
		vec_free(&logits);
		return -1.0;
	}
	loss = 0.0;
	count = 0;
	for (t = 0; t < n - 1; t++) {
		if (lm_logits_at(logits, model, hidden, t) != 0) {
			mat_free(&hidden);
			vec_free(&logits);
			return -1.0;
		}
		loss += vec_softmax_cross_entropy(logits, ids[t + 1]);
		count++;
	}
	mat_free(&hidden);
	vec_free(&logits);
	if (count == 0)
		return -1.0;
	return loss / (double)count;
}

double lm_perplexity(const lm *model, const int *ids, int n)
{
	double nll;

	nll = lm_nll(model, ids, n);
	if (nll < 0.0)
		return -1.0;
	return exp(nll);
}

double lm_train_steps(lm *model, const char *text, int steps, double lr)
{
	int ids[LM_MAX_CTX];
	int n;
	int step;
	lm_cache *cache;
	mat *dhidden;
	double loss;

	if (!model || !text || steps <= 0 || lr <= 0.0)
		return -1.0;
	n = lm_encode(model, text, ids, LM_MAX_CTX);
	if (n < 2)
		return -1.0;

	cache = lm_cache_create(n);
	dhidden = mat_create(n, LM_D_MODEL);
	if (!cache || !dhidden) {
		lm_cache_free(&cache);
		mat_free(&dhidden);
		return -1.0;
	}

	{
		lm_adam *opt;

		opt = lm_adam_create(model);
		if (!opt) {
			lm_cache_free(&cache);
			mat_free(&dhidden);
			return -1.0;
		}
		for (step = 0; step < steps; step++) {
			lm_adam_zero_grad(model);
			if (lm_forward_cache(model, ids, n, cache) != 0)
				break;
			if (lm_loss_backward(model, cache, ids, n, dhidden,
			    NULL) != 0)
				break;
			if (lm_backward(model, dhidden, cache) != 0)
				break;
			lm_adam_step(opt, lr);
		}
		lm_weights_ensure_host(model);
		lm_adam_free(&opt);
	}

	loss = lm_nll(model, ids, n);
	lm_cache_free(&cache);
	mat_free(&dhidden);
	return loss;
}
