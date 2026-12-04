/*
**	Adam optimizer over flat LM param/grad slots
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "gpu.h"
#include "gradutil.h"
#include "lm_adam.h"

static lm_adam_seg *add_seg(lm_adam *opt, mat *w, mat *dw, vec *wv,
	vec *dwv, int off, int n)
{
	lm_adam_seg *s;

	s = &opt->segs[opt->n_segs++];
	s->w = w;
	s->dw = dw;
	s->wv = wv;
	s->dwv = dwv;
	s->off = off;
	s->n = n;
	s->doff = off;
	s->rows = 1;
	s->cols = n;
	s->block_mat = 0;
	s->muon = 0;
	return s;
}

static void add_mat(lm_adam *opt, int *i, mat *w, mat *dw, int block_mat)
{
	lm_adam_seg *s;
	int k;
	int n;

	if (!w || !dw || !w->data || !dw->data)
		return;
	n = w->rows * w->cols;
	s = add_seg(opt, w, dw, NULL, NULL, *i, n);
	s->rows = w->rows;
	s->cols = w->cols;
	s->block_mat = block_mat;
	for (k = 0; k < n; k++) {
		opt->slots[*i].param = &w->data[k];
		opt->slots[*i].grad = &dw->data[k];
		opt->slots[*i].m = 0.0f;
		opt->slots[*i].v = 0.0f;
		(*i)++;
	}
}

static void add_vec(lm_adam *opt, int *i, vec *w, vec *dw)
{
	int k;

	if (!w || !dw || !w->data || !dw->data)
		return;
	add_seg(opt, NULL, NULL, w, dw, *i, w->n);
	for (k = 0; k < w->n; k++) {
		opt->slots[*i].param = &w->data[k];
		opt->slots[*i].grad = &dw->data[k];
		opt->slots[*i].m = 0.0f;
		opt->slots[*i].v = 0.0f;
		(*i)++;
	}
}

int lm_param_count(const lm *model)
{
	int n;
	int i;

	if (!model || !model->w_head || !model->b_head || !model->embed
	    || !model->embed->table || !model->tr)
		return 0;
	n = model->w_head->rows * model->w_head->cols + model->b_head->n;
	if (!model->embed->tied)
		n += model->embed->table->rows * model->embed->table->cols;
	/* Actual tensor sizes: SwiGLU stores w1 as D x 2*D_FF (gate|up). */
	for (i = 0; i < model->tr->n_blocks; i++) {
		const tblock *b = &model->tr->blocks[i];

		n += b->attn->wq->rows * b->attn->wq->cols
		    + b->attn->wk->rows * b->attn->wk->cols
		    + b->attn->wv->rows * b->attn->wv->cols
		    + b->attn->wo->rows * b->attn->wo->cols;
		n += b->ffn->w1->rows * b->ffn->w1->cols + b->ffn->b1->n
		    + b->ffn->w2->rows * b->ffn->w2->cols + b->ffn->b2->n;
		n += b->ln1->gamma->n + b->ln1->beta->n
		    + b->ln2->gamma->n + b->ln2->beta->n;
	}
	if (model->ln_f)
		n += model->ln_f->gamma->n + model->ln_f->beta->n;
	return n;
}

lm_adam *lm_adam_create(lm *model)
{
	lm_adam *opt;
	int i;
	int n;
	tblock *b;

	if (!model)
		return NULL;
	n = lm_param_count(model);
	opt = malloc(sizeof(lm_adam));
	if (!opt)
		return NULL;
	opt->slots = calloc((size_t)n, sizeof(lm_adam_slot));
	opt->segs = calloc((size_t)(6 + 12 * model->tr->n_blocks),
	    sizeof(lm_adam_seg));
	if (!opt->slots || !opt->segs) {
		free(opt->slots);
		free(opt->segs);
		free(opt);
		return NULL;
	}
	opt->n = n;
	opt->n_segs = 0;
	opt->t = 0;
	opt->h_m = opt->h_v = NULL;
	opt->d_param = opt->d_grad = opt->d_m = opt->d_v = NULL;
	opt->d_param_bf16 = opt->d_m_muon = NULL;
	opt->dev_mv = 0;
	opt->params_valid = 0;
	opt->offload_mv = 0;
	opt->beta1 = 0.9;
	opt->beta2 = 0.999;
	opt->eps = 1e-8;
	opt->weight_decay = 0.0;
	opt->grad_clip = 0.0;
	opt->last_grad_norm = 0.0;
	opt->bf16_master = 0;
	opt->muon = 0;
	opt->muon_mu = 0.95;
	opt->sr_seed = 0x5EEDB16Fu;
	opt->d_muon_ws = NULL;
	opt->muon_max_rc = opt->muon_max_s = 0;
	opt->dev_bytes = 0;
	i = 0;
	/* The head / tied table is not a block matrix: it keeps AdamW. */
	add_mat(opt, &i, model->w_head, model->dw_head, 0);
	add_vec(opt, &i, model->b_head, model->db_head);
	/* The embedding table is updated like every other matrix. */
	if (!model->embed->tied)
		add_mat(opt, &i, model->embed->table, model->embed->dtable,
		    0); /* R2 */
	for (n = 0; n < model->tr->n_blocks; n++) {
		b = &model->tr->blocks[n];
		add_mat(opt, &i, b->attn->wq, b->attn->dwq, 1);
		add_mat(opt, &i, b->attn->wk, b->attn->dwk, 1);
		add_mat(opt, &i, b->attn->wv, b->attn->dwv, 1);
		add_mat(opt, &i, b->attn->wo, b->attn->dwo, 1);
		add_mat(opt, &i, b->ffn->w1, b->ffn->dw1, 1);
		add_vec(opt, &i, b->ffn->b1, b->ffn->db1);
		add_mat(opt, &i, b->ffn->w2, b->ffn->dw2, 1);
		add_vec(opt, &i, b->ffn->b2, b->ffn->db2);
		add_vec(opt, &i, b->ln1->gamma, b->ln1->dgamma);
		add_vec(opt, &i, b->ln1->beta, b->ln1->dbeta);
		add_vec(opt, &i, b->ln2->gamma, b->ln2->dgamma);
		add_vec(opt, &i, b->ln2->beta, b->ln2->dbeta);
	}
	if (model->ln_f) {
		add_vec(opt, &i, model->ln_f->gamma, model->ln_f->dgamma);
		add_vec(opt, &i, model->ln_f->beta, model->ln_f->dbeta);
	}
	opt->n = i;
	opt->n_adam = i;
	return opt;
}

/*
** Device flat layout. Without Muon every run sits at its slot offset (the
** legacy layout, bit for bit). With Muon the AdamW runs come first, packed,
** and the Muon matrices after them: d_v then only covers [0, n_adam).
*/
static void layout_segs(lm_adam *opt)
{
	int i;
	int d = 0;

	opt->muon_max_rc = opt->muon_max_s = 0;
	for (i = 0; i < opt->n_segs; i++) {
		lm_adam_seg *s = &opt->segs[i];

		s->muon = opt->muon && s->block_mat;
		if (!s->muon) {
			s->doff = d;
			d += s->n;
		}
	}
	opt->n_adam = d;
	for (i = 0; i < opt->n_segs; i++) {
		lm_adam_seg *s = &opt->segs[i];
		int sm;

		if (!s->muon)
			continue;
		s->doff = d;
		d += s->n;
		sm = s->rows < s->cols ? s->rows : s->cols;
		if (s->n > opt->muon_max_rc)
			opt->muon_max_rc = s->n;
		if (sm > opt->muon_max_s)
			opt->muon_max_s = sm;
	}
}

/* Slot m/v (checkpoint order) into the host staging (device order). */
static void slots_to_flat(lm_adam *opt)
{
	int i;
	int k;

	for (i = 0; i < opt->n_segs; i++) {
		const lm_adam_seg *s = &opt->segs[i];

		for (k = 0; k < s->n; k++) {
			opt->h_m[s->doff + k] = opt->slots[s->off + k].m;
			if (s->doff + k < opt->n_adam)
				opt->h_v[s->doff + k] = opt->slots[s->off + k].v;
		}
	}
}

/* Host staging (device order) back into the slots; Muon runs keep v = 0. */
static void flat_to_slots(lm_adam *opt)
{
	int i;
	int k;

	for (i = 0; i < opt->n_segs; i++) {
		const lm_adam_seg *s = &opt->segs[i];

		for (k = 0; k < s->n; k++) {
			opt->slots[s->off + k].m = opt->h_m[s->doff + k];
			opt->slots[s->off + k].v = s->muon ? 0.0f
			    : opt->h_v[s->doff + k];
		}
	}
}

/*
** Weights / grads aliased into the flats must not keep pointing into them
** once the flats are freed: pull the weights to host and detach the views,
** so a later mat_free never cudaFree's a slice of the flat.
*/
static void unalias_segs(lm_adam *opt)
{
	int i;

	for (i = 0; i < opt->n_segs; i++) {
		lm_adam_seg *s = &opt->segs[i];
		ann_real *dp = opt->d_param ? opt->d_param + s->doff
		    : (opt->d_param_bf16
		    ? (ann_real *)((char *)opt->d_param_bf16
		    + (size_t)s->doff * 2u) : NULL);

		if (s->w && s->w->d_data && dp && s->w->d_data == dp) {
			(void)mat_pull_host(s->w);
			s->w->d_data = NULL;
			s->w->on_device = MAT_DEV_HOST;
		}
		if (s->dw && s->dw->d_data && opt->d_grad
		    && s->dw->d_data == opt->d_grad + s->doff) {
			s->dw->d_data = NULL;
			s->dw->on_device = MAT_DEV_HOST;
		}
	}
}

static void release_gpu(lm_adam *opt)
{
	unalias_segs(opt);
	gpu_adam_set_bf16_flat(NULL, NULL, 0);
	gpu_free(opt->d_param);
	gpu_free(opt->d_param_bf16);
	gpu_free(opt->d_grad);
	gpu_free(opt->d_m);
	gpu_free(opt->d_m_muon);
	gpu_free(opt->d_v);
	gpu_free(opt->d_muon_ws);
	free(opt->h_m);
	free(opt->h_v);
	opt->d_param = opt->d_grad = opt->d_m = opt->d_v = NULL;
	opt->d_param_bf16 = opt->d_m_muon = NULL;
	opt->d_muon_ws = NULL;
	opt->dev_bytes = 0;
	opt->h_m = opt->h_v = NULL;
	opt->dev_mv = 0;
	opt->params_valid = 0;
}

void lm_adam_free(lm_adam **opt)
{
	if (!opt || !*opt)
		return;
	release_gpu(*opt);
	free((*opt)->slots);
	free((*opt)->segs);
	free(*opt);
	*opt = NULL;
}

void lm_adam_zero_grad(lm *model)
{
	lm_zero_grad(model);
	/* dW twins are only written on device: zero them there, no H2D later. */
	lm_wgrads_zero_device(model);
}

void lm_adam_invalidate(lm_adam *opt)
{
	if (opt)
		opt->params_valid = 0;
}

static int g_adam_offload;

void lm_adam_set_offload(int on)
{
	g_adam_offload = on ? 1 : 0;
}

/* Convert host FP32 floats to BF16 and upload to a device BF16 slice. */
static int upload_host_bf16(void *dst_dev, const ann_real *src_host, int n)
{
	unsigned short *tmp;
	int k;
	int rc;

	if (!dst_dev || !src_host || n <= 0)
		return -1;
	tmp = malloc((size_t)n * sizeof(unsigned short));
	if (!tmp)
		return -1;
	for (k = 0; k < n; k++) {
		union { float f; unsigned u; } b;

		b.f = r1b_bf16_rne(src_host[k]);
		tmp[k] = isnan(b.f) ? (unsigned short)0x7FC0
		    : (unsigned short)(b.u >> 16);
	}
	rc = gpu_memcpy_h2d(dst_dev, tmp, (size_t)n * sizeof(unsigned short));
	free(tmp);
	return rc;
}

/* Download a device BF16 slice into host FP32 floats. */
static int download_bf16_host(ann_real *dst_host, const void *src_dev, int n)
{
	unsigned short *tmp;
	int k;
	int rc;

	if (!dst_host || !src_dev || n <= 0)
		return -1;
	tmp = malloc((size_t)n * sizeof(unsigned short));
	if (!tmp)
		return -1;
	rc = gpu_memcpy_d2h(tmp, src_dev, (size_t)n * sizeof(unsigned short));
	if (rc == 0) {
		for (k = 0; k < n; k++) {
			union { float f; unsigned u; } b;

			b.u = ((unsigned)tmp[k]) << 16;
			dst_host[k] = b.f;
		}
	}
	free(tmp);
	return rc;
}

/* Allocate persistent device flats once; m/v are uploaded on first use. */
static int gpu_buffers_init(lm_adam *opt, int need_mv)
{
	size_t nbytes;
	int i;

	if (!opt->d_param_bf16) {
		/*
		** Drop any pre-pinned per-matrix device twins BEFORE allocating
		** the flats so both never coexist in VRAM (7.65 GiB at 1B).
		*/
		for (i = 0; i < opt->n_segs; i++) {
			lm_adam_seg *s = &opt->segs[i];

			if (s->w && s->w->d_data
			    && s->w->on_device != MAT_DEV_ALIASED) {
				if (s->w->on_device == MAT_DEV_DEVICE)
					(void)mat_pull_host(s->w);
				mat_device_free(s->w);
			}
			if (s->dw && s->dw->d_data
			    && s->dw->on_device != MAT_DEV_ALIASED) {
				if (s->dw->on_device == MAT_DEV_DEVICE)
					(void)mat_ensure_host(s->dw);
				mat_device_free(s->dw);
			}
		}
		gpu_graph_pool_release();
		nbytes = (size_t)opt->n * sizeof(ann_real);
		opt->h_m = malloc(nbytes);
		opt->h_v = malloc(nbytes);
		if (!opt->bf16_master)
			opt->d_param = gpu_malloc(nbytes);
		opt->d_grad = gpu_malloc(nbytes);
		/* BF16 twin of the flat masters (sole master under --bf16-master). */
		opt->d_param_bf16 = gpu_malloc((size_t)opt->n * 2u);
		if (!opt->h_m || !opt->h_v || (!opt->bf16_master && !opt->d_param)
		    || !opt->d_grad
		    || !opt->d_param_bf16) {
			release_gpu(opt);
			return -1;
		}
		/* Muon: Newton-Schulz scratch, allocated once, not per step. */
		if (opt->muon && opt->muon_max_rc > 0) {
			opt->d_muon_ws = gpu_malloc(gpu_r1b_muon_ws_bytes(
			    opt->muon_max_rc, opt->muon_max_s));
			if (!opt->d_muon_ws) {
				release_gpu(opt);
				return -1;
			}
		}
		slots_to_flat(opt);
		gpu_adam_set_bf16_flat(opt->d_param_bf16, opt->d_param, opt->n);
		/*
		** Alias mat weight/grad twins into the flat buffers so gather /
		** scatter become no-ops (Adam updates weights in place).
		*/
		for (i = 0; i < opt->n_segs; i++) {
			lm_adam_seg *s = &opt->segs[i];
			size_t nb;
			ann_real *dp;
			ann_real *dg;

			if (!s->w || !s->dw)
				continue;
			nb = (size_t)s->n * sizeof(ann_real);
			dp = opt->d_param ? opt->d_param + s->doff
			    : (ann_real *)((char *)opt->d_param_bf16
			    + (size_t)s->doff * 2u);
			dg = opt->d_grad + s->doff;
			if (s->w->d_data && s->w->on_device != MAT_DEV_HOST) {
				if (opt->d_param
				    ? gpu_memcpy_d2d(dp, s->w->d_data, nb) != 0
				    : gpu_adam_seed_bf16_flat(dp, s->w->d_data,
				    s->n) != 0) {
					release_gpu(opt);
					return -1;
				}
				mat_device_free(s->w);
			} else if (s->w->data) {
				if (opt->d_param
				    ? gpu_memcpy_h2d(dp, s->w->data, nb) != 0
				    : upload_host_bf16(dp, s->w->data, s->n) != 0) {
					release_gpu(opt);
					return -1;
				}
				mat_device_free(s->w);
			} else
				continue;
			s->w->d_data = dp;
			s->w->on_device = MAT_DEV_ALIASED;
			/*
			** The first step's gradient already sits in the dW twin
			** (or host): carry it into the flat. Zeroing here made
			** step 1 a pure weight-decay step for every matrix.
			*/
			if (s->dw->d_data && s->dw->on_device != MAT_DEV_HOST) {
				if (gpu_memcpy_d2d(dg, s->dw->d_data, nb) != 0) {
					release_gpu(opt);
					return -1;
				}
			} else if (s->dw->data) {
				if (gpu_memcpy_h2d(dg, s->dw->data, nb) != 0) {
					release_gpu(opt);
					return -1;
				}
			} else
				(void)gpu_memset(dg, 0, nb);
			mat_device_free(s->dw);
			s->dw->d_data = dg;
			s->dw->on_device = MAT_DEV_ALIASED;
		}
		opt->params_valid = 1;
		gpu_half_wt_invalidate(NULL);	/* old twin addrs are gone */
		if (opt->d_param && gpu_adam_seed_bf16_flat(opt->d_param_bf16,
		    opt->d_param, opt->n) != 0) {
			release_gpu(opt);
			return -1;
		}
		gpu_device_sync();
	}
	nbytes = (size_t)opt->n * sizeof(ann_real);
	/* S13: re-alloc m/v each step when offloaded between steps. */
	if (need_mv && !opt->d_m) {
		/* v only for the AdamW runs: all of them without Muon. */
		size_t vbytes = (size_t)opt->n_adam * sizeof(ann_real);
		int muon_bf16 = opt->muon && opt->bf16_master
		    && opt->n > opt->n_adam;
		size_t mbytes = muon_bf16 ? vbytes : nbytes;

		opt->d_m = gpu_malloc(mbytes);
		opt->d_v = gpu_malloc(vbytes);
		if (muon_bf16)
			opt->d_m_muon = gpu_malloc(
			    (size_t)(opt->n - opt->n_adam) * 2u);
		if (!opt->d_m || !opt->d_v || (muon_bf16 && !opt->d_m_muon)) {
			release_gpu(opt);
			return -1;
		}
		if (gpu_memcpy_h2d(opt->d_m, opt->h_m, mbytes) != 0
		    || (muon_bf16 && upload_host_bf16(opt->d_m_muon,
		    opt->h_m + opt->n_adam, opt->n - opt->n_adam) != 0)
		    || gpu_memcpy_h2d(opt->d_v, opt->h_v, vbytes) != 0) {
			release_gpu(opt);
			return -1;
		}
	}
	/* param (when FP32) + BF16 twin + grad + m (BF16 for Muon under bf16_master), v, NS ws. */
	{
		size_t mb = opt->d_m ? (opt->d_m_muon
		    ? (size_t)opt->n_adam * 4u + (size_t)(opt->n - opt->n_adam) * 2u
		    : (size_t)opt->n * 4u) : 0;
		size_t vb = opt->d_v ? (size_t)opt->n_adam * 4u : 0;

		opt->dev_bytes = (size_t)opt->n * ((opt->d_param ? 4u : 0u) + 2u + 4u)
		    + mb + vb + (opt->d_muon_ws
		    ? gpu_r1b_muon_ws_bytes(opt->muon_max_rc, opt->muon_max_s) : 0);
	}
	if (opt->offload_mv || g_adam_offload)
		opt->offload_mv = 1;
	return 0;
}

int lm_adam_to_device(lm_adam *opt)
{
	if (!opt || !gpu_available())
		return 0;
	return gpu_buffers_init(opt, !(opt->offload_mv || g_adam_offload));
}

/* After step: D2H m/v and free device twins to reclaim VRAM. */
static void adam_offload_mv(lm_adam *opt)
{
	size_t nbytes;

	if (!opt || !opt->offload_mv || !opt->d_m || !opt->d_v || !opt->h_m
	    || !opt->h_v)
		return;
	nbytes = (size_t)(opt->d_m_muon ? opt->n_adam : opt->n)
	    * sizeof(ann_real);
	if (gpu_memcpy_d2h(opt->h_m, opt->d_m, nbytes) != 0
	    || (opt->d_m_muon && download_bf16_host(opt->h_m + opt->n_adam,
	    opt->d_m_muon, opt->n - opt->n_adam) != 0)
	    || gpu_memcpy_d2h(opt->h_v, opt->d_v, (size_t)opt->n_adam
	    * sizeof(ann_real)) != 0)
		return;
	flat_to_slots(opt);
	gpu_free(opt->d_m);
	gpu_free(opt->d_m_muon);
	gpu_free(opt->d_v);
	opt->d_m = opt->d_v = NULL;
	opt->d_m_muon = NULL;
	opt->dev_mv = 0;
}

void lm_adam_sync_host(lm_adam *opt)
{
	size_t nbytes;
	int i;

	if (!opt)
		return;
	/* Weights: device-authoritative mats -> host (state becomes synced). */
	for (i = 0; i < opt->n_segs; i++)
		if (opt->segs[i].w)
			(void)mat_pull_host(opt->segs[i].w);
	if (!opt->dev_mv || !opt->d_m || !opt->d_v)
		return;
	nbytes = (size_t)(opt->d_m_muon ? opt->n_adam : opt->n)
	    * sizeof(ann_real);
	if (gpu_memcpy_d2h(opt->h_m, opt->d_m, nbytes) != 0
	    || (opt->d_m_muon && download_bf16_host(opt->h_m + opt->n_adam,
	    opt->d_m_muon, opt->n - opt->n_adam) != 0)
	    || gpu_memcpy_d2h(opt->h_v, opt->d_v, (size_t)opt->n_adam
	    * sizeof(ann_real)) != 0)
		return;
	flat_to_slots(opt);
	opt->dev_mv = 0;
}

/* Bring this segment's param + grad into the flat device buffers. */
static int seg_gather(lm_adam *opt, const lm_adam_seg *s)
{
	size_t nb;
	ann_real *dp;
	ann_real *dg;
	mat *w;
	mat *dw;

	nb = (size_t)s->n * sizeof(ann_real);
	dp = opt->d_param ? opt->d_param + s->doff
	    : (ann_real *)((char *)opt->d_param_bf16 + (size_t)s->doff * 2u);
	dg = opt->d_grad + s->doff;
	if (s->wv) {
		/* Bias / LN vecs are host-resident (tiny): plain H2D. */
		if ((opt->d_param
		    ? gpu_memcpy_h2d(dp, s->wv->data, nb) != 0
		    : upload_host_bf16(dp, s->wv->data, s->n) != 0)
		    || gpu_memcpy_h2d(dg, s->dwv->data, nb) != 0)
			return -1;
		return 0;
	}
	w = s->w;
	dw = s->dw;
	/* Aliased into d_param/d_grad: already in place. */
	if (w->on_device == MAT_DEV_ALIASED && dw->on_device == MAT_DEV_ALIASED
	    && w->d_data == dp && dw->d_data == dg)
		return 0;
	if (w->d_data && w->on_device != MAT_DEV_HOST) {
		/* Device twin is current (device- or host-synced). */
		if (!opt->params_valid && w->d_data != dp
		    && (opt->d_param
		    ? gpu_memcpy_d2d(dp, w->d_data, nb) != 0
		    : gpu_adam_seed_bf16_flat(dp, w->d_data, s->n) != 0))
			return -1;
	} else if (opt->d_param
	    ? gpu_memcpy_h2d(dp, w->data, nb) != 0
	    : upload_host_bf16(dp, w->data, s->n) != 0) {
		return -1;	/* host is authoritative (or no twin) */
	}
	if (dw->d_data && dw->on_device != MAT_DEV_HOST)
		return gpu_memcpy_d2d(dg, dw->d_data, nb) == 0 ? 0 : -1;
	return gpu_memcpy_h2d(dg, dw->data, nb) == 0 ? 0 : -1;
}

/* Publish updated params to the weight's device twin (+ host if needed). */
static int seg_scatter(lm_adam *opt, const lm_adam_seg *s)
{
	size_t nb;
	ann_real *dp;
	mat *w;

	nb = (size_t)s->n * sizeof(ann_real);
	dp = opt->d_param ? opt->d_param + s->doff
	    : (ann_real *)((char *)opt->d_param_bf16 + (size_t)s->doff * 2u);
	if (s->wv) {
		if (!opt->d_param) {
			if (gpu_adam_pull_bf16_wt(s->wv->data, dp,
			    (size_t)s->n) != 0)
				return -1;
			vec_zero(s->dwv);
			return 0;
		}
		/* One stream sync after every vec, not one sync per vec. */
		if (gpu_host_pin(s->wv->data, nb) != 0
		    || gpu_memcpy_d2h_async(s->wv->data, dp, nb) != 0)
			return -1;
		vec_zero(s->dwv);
		return 0;
	}
	w = s->w;
	if (w->on_device == MAT_DEV_ALIASED && w->d_data == dp) {
		/* In-place Adam already wrote w->d_data; flat d_grad zeroed once. */
		return 0;
	}
	if (!opt->d_param) {
		if (w->d_data == dp) {
			w->on_device = MAT_DEV_ALIASED;
			mat_zero_dev(s->dw);
			return 0;
		}
		if (gpu_adam_pull_bf16_wt(w->data, dp, (size_t)s->n) != 0)
			return -1;
		mat_host_dirty(w);
		mat_zero_dev(s->dw);
		return 0;
	}
	if (w->d_data && gpu_memcpy_d2d(w->d_data, dp, nb) == 0) {
		w->on_device = MAT_DEV_DEVICE;	/* host stale until pulled */
	} else {
		if (gpu_memcpy_d2h(w->data, dp, nb) != 0)
			return -1;
		mat_host_dirty(w);
	}
	mat_zero_dev(s->dw);
	return 0;
}

/*
** Device-resident step: param/grad/m/v live on the GPU. dW is gathered D2D
** from the grad twins, the update runs in place on d_param, and the result is
** scattered D2D into each weight's d_data (no host pack/unpack, no D2H). Only
** host-consumed segments (embedding table, bias/LN vecs) cross PCIe.
*/
/* ANN_GNORM_EVERY=N prints the grad norm every N steps (0 = never). */
static int adam_gnorm_every(void)
{
	static int every = -1;
	const char *e;

	if (every < 0) {
		e = getenv("ANN_GNORM_EVERY");
		every = e ? atoi(e) : 0;
		if (every < 0)
			every = 0;
	}
	return every;
}

static int adam_step_gpu(lm_adam *opt, double lr, double grad_scale)
{
	int i;

	if (gpu_buffers_init(opt, 1) != 0)
		return -1;
	/*
	** Same-stream gather → Adam → scatter (async D2D). One sync after
	** scatter so host bias/LN mirrors from D2H are visible before return.
	*/
	for (i = 0; i < opt->n_segs; i++)
		if (seg_gather(opt, &opt->segs[i]) != 0)
			goto fail;
	/* Same clip and decay as the host path below, on the device grads. */
	if (opt->grad_clip > 0.0 || adam_gnorm_every() > 0) {
		double ss;
		double norm;

		if (gpu_grad_sumsq(opt->d_grad, opt->n, &ss) != 0)
			goto fail;
		norm = sqrt(ss) * fabs(grad_scale);
		opt->last_grad_norm = norm;
		if (!isfinite(norm)) {
			/* Skip a non-finite step instead of poisoning m/v. */
			if (gpu_memset(opt->d_grad, 0, (size_t)opt->n
			    * sizeof(ann_real)) != 0)
				goto fail;
			fprintf(stderr, "[adam] step %d skipped: grad norm %g\n",
			    opt->t, norm);
			opt->params_valid = 1;
			return 0;
		}
		if (adam_gnorm_every() > 0 && opt->t % adam_gnorm_every() == 0)
			fprintf(stderr, "[adam] step %d grad norm %.4g%s\n", opt->t,
			    norm, opt->grad_clip > 0.0 && norm > opt->grad_clip
			    ? " (clipped)" : "");
		if (opt->grad_clip > 0.0 && norm > opt->grad_clip)
			grad_scale *= opt->grad_clip / norm;
	}
	gpu_adam_set_weight_decay(opt->weight_decay);
	/* AdamW over [0, n_adam): the whole flat unless Muon is on. */
	if (opt->bf16_master) {
		if (gpu_r1b_adam_step_sr(opt->d_param, opt->d_param_bf16,
		    opt->d_grad, opt->d_m, opt->d_v, opt->n_adam, lr,
		    opt->beta1, opt->beta2, opt->eps, opt->t, grad_scale,
		    opt->sr_seed, 0) != 0)
			goto fail;
	} else if (gpu_adam_step_dev_bf16(opt->d_param, opt->d_param_bf16,
	    opt->d_grad, opt->d_m, opt->d_v, opt->n_adam, lr, opt->beta1,
	    opt->beta2, opt->eps, opt->t, grad_scale) != 0)
		goto fail;
	/* Device weights and moments are now updated: do not fall back to CPU. */
	for (i = 0; opt->muon && i < opt->n_segs; i++) {
		const lm_adam_seg *s = &opt->segs[i];

		if (s->muon && gpu_r1b_muon_step(
		    opt->d_param ? opt->d_param + s->doff : NULL,
		    (char *)opt->d_param_bf16 + (size_t)s->doff * 2u,
		    opt->d_grad + s->doff,
		    opt->d_m_muon ? (void *)((char *)opt->d_m_muon
		    + (size_t)(s->doff - opt->n_adam) * 2u)
		    : (void *)(opt->d_m + s->doff), s->rows,
		    s->cols, lr, opt->muon_mu, grad_scale, opt->bf16_master,
		    opt->sr_seed, opt->t, s->doff, opt->d_muon_ws,
		    opt->muon_max_rc, opt->muon_max_s) != 0)
			goto fail_mutated;
	}
	opt->dev_mv = 1;
	for (i = 0; i < opt->n_segs; i++)
		if (seg_scatter(opt, &opt->segs[i]) != 0)
			goto fail_mutated;
	if (gpu_stream_sync() != 0)
		goto fail_mutated;
	/* adam_kernel zeros d_grad; BF16 flat twins already rewritten in-kernel. */
	/*
	** No device-wide sync here. Epoch save pulls host via
	** lm_weights_ensure_host.
	*/
	opt->params_valid = 1;
	if (g_adam_offload)
		opt->offload_mv = 1;
	adam_offload_mv(opt);
	return 0;
fail:
	opt->params_valid = 0;
	return -1;
fail_mutated:
	opt->params_valid = 0;
	return -2;
}

int lm_muon_newton_schulz(const ann_real *x, ann_real *out, int rows,
	int cols)
{
	int s = rows < cols ? rows : cols;
	int l = rows < cols ? cols : rows;
	int tr = rows > cols;
	int n = rows * cols;
	float *xf;
	float *xb;
	float *af;
	float *ab;
	double ss = 0.0;
	float scale;
	int it;
	int i;
	int j;
	int k;

	if (!x || !out || rows <= 0 || cols <= 0)
		return -1;
	xf = malloc((size_t)n * sizeof(float));
	xb = malloc((size_t)n * sizeof(float));
	af = malloc((size_t)s * (size_t)s * sizeof(float));
	ab = malloc((size_t)s * (size_t)s * sizeof(float));
	if (!xf || !xb || !af || !ab) {
		free(xf);
		free(xb);
		free(af);
		free(ab);
		return -1;
	}
	/* X = x / (|x|_F + eps), s x l (the transpose when rows > cols). */
	for (k = 0; k < n; k++)
		ss += (double)x[k] * (double)x[k];
	scale = 1.0f / ((float)sqrt(ss) + R1B_NS_EPS);
	for (k = 0; k < n; k++)
		xf[tr ? (k % cols) * rows + k / cols : k] = x[k] * scale;
	for (k = 0; k < n; k++)
		xb[k] = r1b_bf16_rne(xf[k]);
	/*
	** The GPU's steps with the GPU's roundings: BF16 GEMM inputs, FP32
	** accumulation (double here), FP32 a X and b A terms.
	*/
	for (it = 0; it < R1B_NS_STEPS; it++) {
		for (i = 0; i < s; i++)
			for (j = 0; j < s; j++) {
				double acc = 0.0;

				for (k = 0; k < l; k++)
					acc += (double)xb[i * l + k]
					    * (double)xb[j * l + k];
				af[i * s + j] = (float)acc;
			}
		for (k = 0; k < s * s; k++)
			ab[k] = r1b_bf16_rne(af[k]);
		for (i = 0; i < s; i++)
			for (j = 0; j < s; j++) {
				double acc = 0.0;

				for (k = 0; k < s; k++)
					acc += (double)ab[i * s + k]
					    * (double)ab[k * s + j];
				af[i * s + j] = R1B_NS_C * (float)acc
				    + R1B_NS_B * af[i * s + j];
			}
		for (k = 0; k < s * s; k++)
			ab[k] = r1b_bf16_rne(af[k]);
		/* X = a X + B X: row i of X reads only old xb, so in place. */
		for (i = 0; i < s; i++)
			for (j = 0; j < l; j++) {
				double acc = 0.0;

				for (k = 0; k < s; k++)
					acc += (double)ab[i * s + k]
					    * (double)xb[k * l + j];
				xf[i * l + j] = R1B_NS_A * xf[i * l + j]
				    + (float)acc;
			}
		for (k = 0; k < n; k++)
			xb[k] = r1b_bf16_rne(xf[k]);
	}
	for (k = 0; k < n; k++)
		out[k] = xf[tr ? (k % cols) * rows + k / cols : k];
	free(xf);
	free(xb);
	free(af);
	free(ab);
	return 0;
}

/*
** Host Muon on one block matrix (reference for the GPU step, same order
** and FP32 math): M = mu M + g, U = g + mu M, O = NS5(U), then
** W = W - lr 0.2 sqrt(max) O - lr wd W, stochastically rounded with BF16
** master weights.
*/
static void muon_seg_host(lm_adam *opt, const lm_adam_seg *s, double lr,
	double grad_scale)
{
	float *u;
	float *o;
	float mu = (float)opt->muon_mu;
	float gs = (float)grad_scale;
	float lrs;
	float lrwd;
	int k;

	u = malloc((size_t)s->n * sizeof(float));
	o = malloc((size_t)s->n * sizeof(float));
	for (k = 0; u && o && k < s->n; k++) {
		lm_adam_slot *sl = &opt->slots[s->off + k];
		float gg = *sl->grad * gs;
		float m_old = opt->bf16_master ? r1b_bf16_rne(sl->m) : sl->m;
		float mm = mu * m_old + gg;

		sl->m = opt->bf16_master ? r1b_bf16_rne(mm) : mm;
		u[k] = gg + mu * mm;
	}
	if (!u || !o || lm_muon_newton_schulz(u, o, s->rows, s->cols) != 0) {
		fprintf(stderr, "[muon] out of host memory: step %d skips a "
		    "%d x %d matrix\n", opt->t, s->rows, s->cols);
		free(u);
		free(o);
		return;
	}
	lrs = (float)(lr * 0.2 * sqrt((double)(s->rows > s->cols ? s->rows
	    : s->cols)));
	lrwd = (float)lr * (opt->weight_decay > 0.0
	    ? (float)opt->weight_decay : 0.0f);
	for (k = 0; k < s->n; k++) {
		lm_adam_slot *sl = &opt->slots[s->off + k];
		float p = *sl->param;

		p = p - lrs * o[k] - lrwd * p;
		if (opt->bf16_master)
			p = r1b_bf16_sr(p, r1b_sr_hash(opt->sr_seed,
			    (unsigned)opt->t, (unsigned)(s->doff + k)));
		*sl->param = p;
		*sl->grad = 0.0f;
		sl->v = 0.0f;
	}
	free(u);
	free(o);
}

void lm_adam_set_bf16_master(lm_adam *opt, int on)
{
	if (!opt || (on ? 1 : 0) == opt->bf16_master)
		return;
	if (opt->d_param || opt->d_param_bf16) {
		lm_adam_sync_host(opt);
		release_gpu(opt);
	}
	opt->bf16_master = on ? 1 : 0;
}

void lm_adam_set_muon(lm_adam *opt, int on)
{
	if (!opt || (on ? 1 : 0) == opt->muon)
		return;
	/* The device layout changes: m/v back to the slots, flats rebuilt. */
	if (opt->d_param || opt->d_param_bf16) {
		lm_adam_sync_host(opt);
		release_gpu(opt);
	}
	opt->muon = on ? 1 : 0;
	layout_segs(opt);
}

size_t lm_adam_device_bytes(const lm_adam *opt)
{
	return opt ? opt->dev_bytes : 0;
}

void lm_adam_step(lm_adam *opt, double lr)
{
	lm_adam_step_scaled(opt, lr, 1.0);
}

void lm_adam_step_scaled(lm_adam *opt, double lr, double grad_scale)
{
	int i;
	int k;
	double g;
	double mhat;
	double vhat;
	double bc1;
	double bc2;

	if (!opt || lr <= 0.0)
		return;
	opt->t++;
	/*
	** Batch mode leaves the FFN bias column sums (db1/db2) in device
	** accumulators; the sync flushes them into the host grads that
	** seg_gather uploads. Without it those grads are never applied.
	*/
	gpu_device_sync();
	if (gpu_available()) {
		int grc = adam_step_gpu(opt, lr, grad_scale);

		if (grc == 0) {
			gpu_op_prof_dump();	/* ANN_OP_PROF=1 only */
			/*
			** Host bias / LN vectors were rewritten by the D2H scatter:
			** drop their cached device copies so the next forward uploads
			** the updated values instead of the ones cached at step 1.
			*/
			gpu_half_wt_invalidate(NULL);
			return;
		}
		if (grc == -2) {
			fprintf(stderr, "[adam] step %d: GPU step failed "
			    "mid-update; skipping host fallback to avoid "
			    "double-stepping\n", opt->t);
			gpu_half_wt_invalidate(NULL);
			return;
		}
	}
	/* Say it once: on a GPU run this path is many times slower. */
	if (gpu_available()) {
		static int warned;

		if (!warned++)
			fprintf(stderr, "[adam] step %d: GPU step failed, "
			    "host fallback from now on (much slower)\n",
			    opt->t);
	}
	/* Host fallback: bring resident m/v, weights and grads back first. */
	lm_adam_sync_host(opt);
	for (i = 0; i < opt->n_segs; i++) {
		if (opt->segs[i].w)
			(void)mat_ensure_host(opt->segs[i].w);
		if (opt->segs[i].dw)
			(void)mat_ensure_host(opt->segs[i].dw);
	}
	if (opt->d_m) {
		/* Moments now live in slots; re-upload next GPU step. */
		release_gpu(opt);
	}
	bc1 = 1.0 - pow(opt->beta1, (double)opt->t);
	bc2 = 1.0 - pow(opt->beta2, (double)opt->t);
	if (opt->grad_clip > 0.0) {
		double norm = 0.0;
		double s;

		for (i = 0; i < opt->n; i++) {
			g = *opt->slots[i].grad * grad_scale;
			norm += g * g;
		}
		norm = sqrt(norm);
		if (norm > opt->grad_clip) {
			s = opt->grad_clip / (norm + 1e-12);
			grad_scale *= s;
		}
	}
	/* Segment by segment: the segments cover the slots in order. */
	for (k = 0; k < opt->n_segs; k++) {
		const lm_adam_seg *s = &opt->segs[k];

		if (s->muon) {
			muon_seg_host(opt, s, lr, grad_scale);
			continue;
		}
		for (i = s->off; i < s->off + s->n; i++) {
			g = *opt->slots[i].grad * grad_scale;
			opt->slots[i].m = opt->beta1 * opt->slots[i].m + (1.0 - opt->beta1) * g;
			opt->slots[i].v = opt->beta2 * opt->slots[i].v + (1.0 - opt->beta2) * g * g;
			mhat = opt->slots[i].m / bc1;
			vhat = opt->slots[i].v / bc2;
			*opt->slots[i].param -= lr * mhat / (sqrt(vhat) + opt->eps);
			if (opt->weight_decay > 0.0)
				*opt->slots[i].param -= lr * opt->weight_decay
				    * *opt->slots[i].param;
			if (opt->bf16_master)
				*opt->slots[i].param = r1b_bf16_sr(
				    *opt->slots[i].param, r1b_sr_hash(
				    opt->sr_seed, (unsigned)opt->t,
				    (unsigned)(s->doff + i - s->off)));
			*opt->slots[i].grad = 0.0f;
		}
	}
	/* Host wrote weights and zeroed grads: device twins are stale. */
	for (i = 0; i < opt->n_segs; i++) {
		if (opt->segs[i].w)
			mat_host_dirty(opt->segs[i].w);
		if (opt->segs[i].dw)
			mat_host_dirty(opt->segs[i].dw);
	}
	gpu_half_wt_invalidate(NULL);
}
