#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <time.h>
#include "../main.h"
#include "quant.h"

static void test_mse_known(void)
{
	network *net;
	const int sizes[] = {1};
	const double target[] = {0.25};
	double mse;

	srand(1);
	net = network_create_sizes(1, sizes, 1);
	net->inputs[0] = 0.0;
	network_set_inputs(net, net->inputs, 1);
	network_forward(net);
	net->out->neuron->output = 0.75;
	mse = network_mse(net, target, 1);
	assert(fabs(mse - 0.25) < 1e-9);
	network_free(&net);
}

static void test_forward_shape(void)
{
	network *net;
	const int sizes[] = {3, 2};
	const double in[] = {0.2, 0.8};

	srand(2);
	net = network_create_sizes(2, sizes, 2);
	assert(network_output_size(net) == 2);
	network_set_inputs(net, in, 2);
	network_forward(net);
	assert(net->out->neuron->output >= 0.0);
	assert(net->out->neuron->output <= 1.0);
	assert(net->out->neuron->prev != NULL);
	assert(net->out->neuron->prev->output >= 0.0);
	assert(net->out->neuron->prev->output <= 1.0);
	network_free(&net);
}

static void test_create_free_cycle(void)
{
	network *net;
	const int sizes[] = {3, 2, 1};
	int i;

	for (i = 0; i < 20; i++) {
		srand((unsigned int)i + 1);
		net = network_create_sizes(2, sizes, 3);
		network_forward(net);
		network_free(&net);
		assert(net == NULL);
	}
}

static void test_create_rejects_empty(void)
{
	const int bad[] = {2, 0};
	network *net;

	net = network_create_sizes(2, bad, 2);
	assert(net == NULL);
	net = network_create_sizes(1, bad, 0);
	assert(net == NULL);
	net = network_create_sizes(0, bad, 1);
	assert(net == NULL);
}

static void test_cross_entropy(void)
{
	vec *probs;
	vec *logits;
	double ce;
	double sce;

	probs = vec_create(3);
	logits = vec_create(2);
	assert(probs && logits);
	probs->data[0] = 0.1;
	probs->data[1] = 0.7;
	probs->data[2] = 0.2;
	ce = vec_cross_entropy(probs, 1);
	assert(fabs(ce - (-log(0.7))) < 1e-4);
	logits->data[0] = 1.0;
	logits->data[1] = 2.0;
	sce = vec_softmax_cross_entropy(logits, 1);
	assert(fabs(sce - (-log(exp(2.0) / (exp(1.0) + exp(2.0))))) < 1e-4);
	vec_free(&probs);
	vec_free(&logits);
}

static void test_softmax(void)
{
	vec *in;
	vec *out;
	double sum;

	in = vec_create(2);
	out = vec_create(2);
	assert(in && out);
	in->data[0] = 1.0;
	in->data[1] = 2.0;
	assert(vec_softmax(out, in) == 0);
	sum = out->data[0] + out->data[1];
	assert(fabs(sum - 1.0) < 1e-4);
	assert(fabs(out->data[0] - exp(1.0) / (exp(1.0) + exp(2.0))) < 1e-4);
	assert(fabs(out->data[1] - exp(2.0) / (exp(1.0) + exp(2.0))) < 1e-4);
	vec_free(&in);
	vec_free(&out);
}

static void test_mat_mul_blocked_matches_naive(void)
{
	mat *a;
	mat *b;
	mat *c_block;
	mat *c_naive;
	int i;
	int n = 37;

	a = mat_create(n, n);
	b = mat_create(n, n);
	c_block = mat_create(n, n);
	c_naive = mat_create(n, n);
	assert(a && b && c_block && c_naive);
	srand(3);
	for (i = 0; i < n * n; i++) {
		a->data[i] = (double)(rand() % 11) - 5.0;
		b->data[i] = (double)(rand() % 11) - 5.0;
	}
	assert(mat_mul(c_block, a, b) == 0);
	assert(mat_mul_naive(c_naive, a, b) == 0);
	for (i = 0; i < n * n; i++)
		assert(fabs(c_block->data[i] - c_naive->data[i]) < 1e-4);
	mat_free(&a);
	mat_free(&b);
	mat_free(&c_block);
	mat_free(&c_naive);
}

static void test_tensor_views(void)
{
	const int shape1[] = {4};
	const int shape2[] = {2, 3};
	tensor *t1;
	tensor *t2;
	vec view_v;
	mat view_m;
	int idx[] = {1, 2};
	ann_real *p;

	t1 = tensor_create(shape1, 1);
	t2 = tensor_create(shape2, 2);
	assert(t1 && t2);
	assert(t1->size == 4);
	assert(t2->size == 6);
	assert(tensor_as_vec(&view_v, t1) == 0);
	assert(view_v.n == 4);
	assert(view_v.data == t1->data);
	tensor_fill(t2, 0.0);
	p = tensor_at(t2, idx);
	assert(p != NULL);
	*p = 7.5;
	assert(tensor_as_mat(&view_m, t2) == 0);
	assert(view_m.rows == 2 && view_m.cols == 3);
	assert(fabs(mat_get(&view_m, 1, 2) - 7.5) < 1e-4);
	tensor_free(&t1);
	tensor_free(&t2);
}

static void test_mat_mul_known(void)
{
	mat *a;
	mat *b;
	mat *c;
	vec *x;
	vec *y;

	a = mat_create(2, 2);
	b = mat_create(2, 2);
	c = mat_create(2, 2);
	x = vec_create(2);
	y = vec_create(2);
	assert(a && b && c && x && y);
	mat_set(a, 0, 0, 1.0);
	mat_set(a, 0, 1, 2.0);
	mat_set(a, 1, 0, 3.0);
	mat_set(a, 1, 1, 4.0);
	x->data[0] = 1.0;
	x->data[1] = 0.0;
	assert(mat_vec_mul(y, a, x) == 0);
	assert(fabs(y->data[0] - 1.0) < 1e-4);
	assert(fabs(y->data[1] - 3.0) < 1e-4);
	mat_set(b, 0, 0, 0.0);
	mat_set(b, 0, 1, 1.0);
	mat_set(b, 1, 0, 1.0);
	mat_set(b, 1, 1, 0.0);
	assert(mat_mul(c, a, b) == 0);
	assert(fabs(mat_get(c, 0, 0) - 2.0) < 1e-4);
	assert(fabs(mat_get(c, 0, 1) - 1.0) < 1e-4);
	assert(fabs(mat_get(c, 1, 0) - 4.0) < 1e-4);
	assert(fabs(mat_get(c, 1, 1) - 3.0) < 1e-4);
	mat_free(&a);
	mat_free(&b);
	mat_free(&c);
	vec_free(&x);
	vec_free(&y);
}

static void test_vec_dot_axpy(void)
{
	vec *a;
	vec *b;
	vec *y;

	a = vec_create(3);
	b = vec_create(3);
	y = vec_create(3);
	assert(a && b && y);
	a->data[0] = 1.0;
	a->data[1] = 2.0;
	a->data[2] = 3.0;
	b->data[0] = 4.0;
	b->data[1] = 5.0;
	b->data[2] = 6.0;
	assert(fabs(vec_dot(a, b) - 32.0) < 1e-4);
	y->data[0] = 3.0;
	y->data[1] = 0.0;
	y->data[2] = 1.0;
	vec_axpy(y, 2.0, a);
	assert(fabs(y->data[0] - 5.0) < 1e-4);
	assert(fabs(y->data[1] - 4.0) < 1e-4);
	assert(fabs(y->data[2] - 7.0) < 1e-4);
	vec_free(&a);
	vec_free(&b);
	vec_free(&y);
}

static void test_xor_trains(void)
{
	network *net;
	const int sizes[] = {4, 1};
	double mse;
	int s;
	int correct;
	double out;

	srand(1);
	net = network_create_sizes(XOR_INPUTS, sizes, 2);
	network_train(net, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS, 5000, 0.5);
	mse = network_mse_dataset(net, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS);
	assert(mse < 0.01);

	correct = 0;
	for (s = 0; s < XOR_SAMPLES; s++) {
		network_set_inputs(net, xor_inputs + s * XOR_INPUTS, XOR_INPUTS);
		network_forward(net);
		out = net->out->neuron->output;
		if ((out >= 0.5) == (xor_targets[s] >= 0.5))
			correct++;
	}
	assert(correct == XOR_SAMPLES);
	network_free(&net);
}

static void test_serialize_roundtrip(void)
{
	network *net;
	network *loaded;
	const int sizes[] = {4, 1};
	const char *path = "tests/tmp_xor.ann";
	double out_a;
	double out_b;
	int s;

	srand(1);
	net = network_create_sizes(XOR_INPUTS, sizes, 2);
	network_train(net, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS, 2000, 0.5);
	assert(network_save(net, path) == 0);
	loaded = network_load(path);
	assert(loaded != NULL);
	assert(loaded->n_inputs == net->n_inputs);
	assert(network_output_size(loaded) == network_output_size(net));

	for (s = 0; s < XOR_SAMPLES; s++) {
		network_set_inputs(net, xor_inputs + s * XOR_INPUTS, XOR_INPUTS);
		network_forward(net);
		out_a = net->out->neuron->output;
		network_set_inputs(loaded, xor_inputs + s * XOR_INPUTS, XOR_INPUTS);
		network_forward(loaded);
		out_b = loaded->out->neuron->output;
		assert(fabs(out_a - out_b) < 1e-9);
	}
	remove(path);
	network_free(&net);
	network_free(&loaded);
}

static void test_xor_adam(void)
{
	network *net;
	adam *opt;
	const int sizes[] = {4, 1};
	double mse;
	int s;
	int correct;
	double out;

	srand(1);
	net = network_create_sizes(XOR_INPUTS, sizes, 2);
	opt = adam_create(net);
	assert(opt != NULL);
	network_train_adam(net, opt, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS, 2000, 0.05);
	mse = network_mse_dataset(net, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS);
	assert(mse < 0.05);

	correct = 0;
	for (s = 0; s < XOR_SAMPLES; s++) {
		network_set_inputs(net, xor_inputs + s * XOR_INPUTS, XOR_INPUTS);
		network_forward(net);
		out = net->out->neuron->output;
		if ((out >= 0.5) == (xor_targets[s] >= 0.5))
			correct++;
	}
	assert(correct == XOR_SAMPLES);
	adam_free(&opt);
	network_free(&net);
}

static void test_xor_minibatches(void)
{
	network *net;
	const int sizes[] = {4, 1};
	double mse;
	int s;
	int correct;
	double out;

	srand(1);
	net = network_create_sizes(XOR_INPUTS, sizes, 2);
	network_train_mb(net, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS, 5000, 0.5, 2);
	mse = network_mse_dataset(net, xor_inputs, xor_targets,
		XOR_SAMPLES, XOR_OUTPUTS);
	assert(mse < 0.02);

	correct = 0;
	for (s = 0; s < XOR_SAMPLES; s++) {
		network_set_inputs(net, xor_inputs + s * XOR_INPUTS, XOR_INPUTS);
		network_forward(net);
		out = net->out->neuron->output;
		if ((out >= 0.5) == (xor_targets[s] >= 0.5))
			correct++;
	}
	assert(correct == XOR_SAMPLES);
	network_free(&net);
}

static void test_tokenize_roundtrip(void)
{
	const char *text = "Hello";
	int ids[16];
	char out[16];
	int n;

	n = tokenize_encode(text, ids, 16);
	assert(n == 5);
	assert(ids[0] == VOCAB_SPECIALS + (unsigned char)'H');
	assert(ids[4] == VOCAB_SPECIALS + (unsigned char)'o');
	assert(tokenize_decode(ids, n, out, 16) == 5);
	assert(strcmp(out, text) == 0);
}






static void test_attn_mha(void)
{
	attn *a;
	mat *x;
	mat *out;

	a = attn_create();
	assert(a);
	x = mat_create(3, LM_D_MODEL);
	out = mat_create(3, LM_D_MODEL);
	assert(x && out);
	mat_fill(x, 0.05);
	assert(attn_mha(out, a, x, 0) == 0);
	attn_free(&a);
	mat_free(&x); mat_free(&out);
}

static void test_attn_self(void)
{
	mat *q;
	mat *k;
	mat *v;
	mat *out;
	int i;

	q = mat_create(2, 4);
	k = mat_create(2, 4);
	v = mat_create(2, 4);
	out = mat_create(2, 4);
	assert(q && k && v && out);
	mat_fill(q, 0.25);
	mat_fill(k, 0.25);
	mat_fill(v, 0.0);
	for (i = 0; i < 4; i++) {
		mat_set(v, 0, i, 2.0);
		mat_set(v, 1, i, 4.0);
	}
	assert(attn_self(out, q, k, v, 0) == 0);
	/* equal Q/K rows => uniform weights => mean of V rows */
	assert(fabs(mat_get(out, 0, 0) - 3.0) < 1e-4);
	assert(fabs(mat_get(out, 1, 0) - 3.0) < 1e-4);
	mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
}

static void test_attn_qkv(void)
{
	attn *a;
	mat *x;
	mat *q;
	mat *k;
	mat *v;

	a = attn_create();
	assert(a);
	x = mat_create(3, LM_D_MODEL);
	q = mat_create(3, LM_D_MODEL);
	k = mat_create(3, LM_D_MODEL);
	v = mat_create(3, LM_D_MODEL);
	assert(x && q && k && v);
	mat_fill(x, 0.1);
	assert(attn_qkv_project(q, k, v, a, x) == 0);
	attn_free(&a);
	mat_free(&x); mat_free(&q); mat_free(&k); mat_free(&v);
}

static void test_posenc_changes(void)
{
	mat *m;
	double before;

	m = mat_create(2, LM_D_MODEL);
	assert(m);
	mat_fill(m, 0.0);
	posenc_sinusoidal_add(m);
	before = mat_get(m, 1, 0);
	assert(fabs(before) > 0.0 || fabs(mat_get(m, 1, 1)) > 0.0);
	mat_free(&m);
}

static void test_embed_lookup(void)
{
	embed *e;
	mat *out;
	int ids[2];

	e = embed_create(8);
	assert(e != NULL);
	out = mat_create(2, LM_D_MODEL);
	assert(out != NULL);
	ids[0] = 1;
	ids[1] = 2;
	assert(embed_lookup(out, e, ids, 2) == 0);
	assert(fabs(mat_get(out, 0, 0) - mat_get(e->table, 1, 0)) < 1e-4);
	embed_free(&e);
	mat_free(&out);
}

static void test_vocab_byte(void)
{
	vocab *v;

	v = vocab_byte_create();
	assert(v != NULL);
	assert(vocab_size(v) == LM_BYTE_VOCAB + VOCAB_SPECIALS);
	assert(strcmp(vocab_token(v, VOCAB_BOS), "<bos>") == 0);
	assert(vocab_id(v, "<eos>") == VOCAB_EOS);
	assert(vocab_id(v, "A") == VOCAB_SPECIALS + (unsigned char)'A');
	vocab_free(&v);
	assert(v == NULL);
}








static void test_ffn_relu_path(void)
{
	ffn *f;
	mat *x;

	f = ffn_create();
	assert(f);
	x = mat_create(2, LM_D_MODEL);
	assert(x);
	mat_fill(x, 0.1);
	assert(ffn_forward(x, f) == 0);
	ffn_free(&f);
	mat_free(&x);
}


static void test_layernorm_zero_mean(void)
{
	layernorm *ln;
	mat *x;
	double mean;
	int j;

	ln = layernorm_create();
	assert(ln);
	x = mat_create(1, LM_D_MODEL);
	assert(x);
	for (j = 0; j < LM_D_MODEL; j++)
		mat_set(x, 0, j, (double)j);
	assert(layernorm_forward(x, ln) == 0);
	mean = 0.0;
	for (j = 0; j < LM_D_MODEL; j++)
		mean += mat_get(x, 0, j);
	mean /= (double)LM_D_MODEL;
	assert(fabs(mean) < 1e-4);
	layernorm_free(&ln);
	mat_free(&x);
}


static void test_resid_add(void)
{
	mat *a;
	mat *b;

	a = mat_create(2, 2);
	b = mat_create(2, 2);
	assert(a && b);
	mat_fill(a, 1.0);
	mat_fill(b, 2.0);
	assert(resid_add(a, b) == 0);
	assert(fabs(mat_get(a, 0, 0) - 3.0) < 1e-4);
	mat_free(&a); mat_free(&b);
}


static void test_attn_causal(void)
{
	mat *q;
	mat *k;
	mat *v;
	mat *out;
	int i;

	q = mat_create(2, 4);
	k = mat_create(2, 4);
	v = mat_create(2, 4);
	out = mat_create(2, 4);
	assert(q && k && v && out);
	mat_fill(q, 0.25);
	mat_fill(k, 0.25);
	mat_fill(v, 0.0);
	for (i = 0; i < 4; i++) {
		mat_set(v, 0, i, 2.0);
		mat_set(v, 1, i, 8.0);
	}
	assert(attn_self(out, q, k, v, 1) == 0);
	assert(fabs(mat_get(out, 0, 0) - 2.0) < 1e-4);
	mat_free(&q); mat_free(&k); mat_free(&v); mat_free(&out);
}


static void test_transformer_block(void)
{
	transformer *tr;
	mat *x;

	tr = transformer_create();
	assert(tr);
	x = mat_create(4, LM_D_MODEL);
	assert(x);
	mat_fill(x, 0.02);
	assert(transformer_forward(x, tr) == 0);
	transformer_free(&tr);
	mat_free(&x);
}


static void test_lm_ntp_loss_drops(void)
{
	lm *model;
	int ids[LM_MAX_CTX];
	int n;
	double before;
	double after;

	srand(2);
	model = lm_create();
	assert(model);
	n = tokenize_encode("hello", ids, LM_MAX_CTX);
	assert(n >= 2);
	before = lm_nll(model, ids, n);
	after = lm_train_steps(model, "hello", 15, 0.001);
	assert(before > 0.0);
	assert(after > 0.0);
	assert(after < before);
	lm_free(&model);
}





static void test_lm_train_corpus(void)
{
	lm *model;
	lm_adam *opt;
	text_dataset *ds;
	double loss;

	srand(11);
	model = lm_create();
	ds = text_dataset_load("data/toy_micro.txt", 8);
	opt = lm_adam_create(model);
	assert(model && ds && opt);
	/* Micro fixture + no window eval: D=256 full toy_tiny is too slow for CI. */
	loss = lm_train_corpus(model, ds, opt, 1, 2, 0.01, 0, NULL, 0, 0, 0);
	assert(loss > 0.0);
	lm_adam_free(&opt);
	text_dataset_free(&ds);
	lm_free(&model);
}

static double mat_abs_sum(const mat *m)
{
	int i;
	int n;
	double s;

	mat_ensure_host((mat *)m);
	n = m->rows * m->cols;
	s = 0.0;
	for (i = 0; i < n; i++)
		s += fabs((double)m->data[i]);
	return s;
}

/* Sum |grad| over head, embed, and every block's attention / FFN weights. */
static double lm_grad_abs_sum(lm *model)
{
	double s;
	int i;
	tblock *b;

	lm_grads_ensure_host(model);
	s = mat_abs_sum(model->dw_head) + mat_abs_sum(model->embed->dtable);
	for (i = 0; i < model->tr->n_blocks; i++) {
		b = &model->tr->blocks[i];
		s += mat_abs_sum(b->attn->dwq) + mat_abs_sum(b->attn->dwk)
		    + mat_abs_sum(b->attn->dwv) + mat_abs_sum(b->attn->dwo)
		    + mat_abs_sum(b->ffn->dw1) + mat_abs_sum(b->ffn->dw2);
	}
	return s;
}

/* Packed B=3 (fat GEMMs, per-sequence causal attention) == 3 sequential steps. */
/* Chat fine-tune: masked positions add no loss and no hidden gradient. */
static void test_lm_loss_mask(void)
{
	enum { NB = 2, TT = 8 };
	lm *model;
	lm_cache *cp;
	mat *dh;
	int ids[NB * TT];
	unsigned char mask[NB * TT];
	double ce_all;
	double ce_ones;
	double ce_some;
	double row;
	int i;
	int d;

	srand(22);
	model = lm_create();
	cp = lm_cache_create_packed(NB, TT);
	dh = mat_create(NB * TT, LM_D_MODEL);
	assert(model && cp && dh);
	for (i = 0; i < NB * TT; i++)
		ids[i] = 'a' + (rand() % 20);
	assert(lm_forward_cache_packed(model, ids, NB, TT, cp) == 0);
	lm_zero_grad(model);
	assert(lm_loss_backward_packed(model, cp, ids, NB, TT, dh, &ce_all) == 0);
	memset(mask, 1, sizeof(mask));
	lm_loss_set_mask(mask);
	lm_zero_grad(model);
	assert(lm_loss_backward_packed(model, cp, ids, NB, TT, dh, &ce_ones) == 0);
	assert(fabs(ce_all - ce_ones) < 1e-5);
	/* Keep only the targets at t = 2 and 5 of each sequence. */
	memset(mask, 0, sizeof(mask));
	mask[2] = mask[5] = mask[TT + 2] = mask[TT + 5] = 1;
	lm_zero_grad(model);
	assert(lm_loss_backward_packed(model, cp, ids, NB, TT, dh, &ce_some) == 0);
	lm_loss_set_mask(NULL);
	assert(ce_some > 0.0 && fabs(ce_some - ce_all) > 1e-6);
	(void)mat_ensure_host(dh);
	for (i = 0; i < NB * TT; i++) {
		row = 0.0;
		for (d = 0; d < LM_D_MODEL; d++)
			row += fabs(dh->data[(size_t)i * LM_D_MODEL + d]);
		/* Hidden row t predicts token t + 1. */
		if (i % TT == 1 || i % TT == 4)
			assert(row > 0.0);
		else
			assert(row == 0.0);
	}
	mat_free(&dh);
	lm_cache_free(&cp);
	lm_free(&model);
}

static void test_lm_packed_matches_sequential(void)
{
	enum { NB = 3, TT = 8 };
	lm *model;
	lm_cache *c1;
	lm_cache *cp;
	mat *dh1;
	mat *dhp;
	int ids[NB * TT];
	int b;
	int t;
	double seq_norm;
	double pack_norm;
	double seq_head;
	double pack_head;

	srand(21);
	model = lm_create();
	assert(model);
	for (b = 0; b < NB; b++)
		for (t = 0; t < TT; t++)
			ids[b * TT + t] = 'a' + (rand() % 20);
	c1 = lm_cache_create(TT);
	cp = lm_cache_create_packed(NB, TT);
	dh1 = mat_create(TT, LM_D_MODEL);
	dhp = mat_create(NB * TT, LM_D_MODEL);
	assert(c1 && cp && dh1 && dhp);
	assert(cp->B == NB && cp->T == TT && cp->n == NB * TT);

	lm_zero_grad(model);
	for (b = 0; b < NB; b++) {
		assert(lm_forward_cache(model, &ids[b * TT], TT, c1) == 0);
		assert(lm_loss_backward(model, c1, &ids[b * TT], TT, dh1,
		    NULL) == 0);
		assert(lm_backward(model, dh1, c1) == 0);
	}
	seq_norm = lm_grad_abs_sum(model);
	seq_head = mat_abs_sum(model->dw_head);

	lm_zero_grad(model);
	assert(lm_forward_cache_packed(model, ids, NB, TT, cp) == 0);
	assert(lm_loss_backward_packed(model, cp, ids, NB, TT, dhp, NULL) == 0);
	assert(lm_backward_packed(model, dhp, cp) == 0);
	pack_norm = lm_grad_abs_sum(model);
	pack_head = mat_abs_sum(model->dw_head);

	assert(seq_norm > 0.0 && pack_norm > 0.0);
	assert(fabs(pack_norm - seq_norm) <= 1e-3 * seq_norm);
	assert(fabs(pack_head - seq_head) <= 1e-3 * seq_head);

	/* Shape mismatch is rejected, not silently misused. */
	assert(lm_forward_cache_packed(model, ids, NB - 1, TT, cp) != 0);
	/* B=1 packed cache is the classic cache. */
	lm_cache_free(&cp);
	cp = lm_cache_create_packed(1, TT);
	assert(cp && cp->B == 1 && cp->n == TT);
	assert(lm_forward_cache_packed(model, ids, 1, TT, cp) == 0);

	assert(lm_batch_auto(64, 256, 0, 0.85, 64, 8) == 8);
	assert(lm_batch_auto(64, 256, (size_t)1 << 30, 0.85, 64, 8) >= 1);
	assert(lm_batch_auto(64, 256, (size_t)1 << 34, 0.85, 64, 8) == 64);

	lm_cache_free(&c1);
	lm_cache_free(&cp);
	mat_free(&dh1);
	mat_free(&dhp);
	lm_free(&model);
}

static void test_lm_serialize_roundtrip(void)
{
	lm *a;
	lm *b;
	int ids[LM_MAX_CTX];
	int n;
	double nll_a;
	double nll_b;

	srand(12);
	a = lm_create();
	assert(a);
	n = tokenize_encode("hello", ids, LM_MAX_CTX);
	lm_train_steps(a, "hello", 5, 0.01);
	nll_a = lm_nll(a, ids, n);
	assert(lm_save(a, "objects/test_lm.bin") == 0);
	b = lm_load("objects/test_lm.bin");
	assert(b);
	nll_b = lm_nll(b, ids, n);
	assert(fabs(nll_a - nll_b) < 1e-4);
	lm_free(&a);
	lm_free(&b);
}

/* Write ctx into the max_ctx header field (sixth int32) of a saved model. */
static void set_saved_ctx(const char *path, int ctx)
{
	FILE *fp;

	fp = fopen(path, "r+b");
	assert(fp);
	assert(fseek(fp, 5 * (long)sizeof(int), SEEK_SET) == 0);
	assert(fwrite(&ctx, sizeof(int), 1, fp) == 1);
	fclose(fp);
}

/* Sinusoidal positions: a shorter-context model loads, a longer one does not. */
static void test_lm_load_shorter_ctx(void)
{
	lm *a;
	lm *b;

	srand(13);
	a = lm_create();
	assert(a);
	assert(lm_save(a, "objects/test_lm_ctx.bin") == 0);
	set_saved_ctx("objects/test_lm_ctx.bin", LM_MAX_CTX / 8);
	b = lm_load("objects/test_lm_ctx.bin");
	assert(b);
	assert(fabs(b->w_head->data[0] - a->w_head->data[0]) < 1e-7);
	lm_free(&b);
	set_saved_ctx("objects/test_lm_ctx.bin", LM_MAX_CTX * 2);
	assert(lm_load("objects/test_lm_ctx.bin") == NULL);
	set_saved_ctx("objects/test_lm_ctx.bin", 0);
	assert(lm_load("objects/test_lm_ctx.bin") == NULL);
	lm_free(&a);
}

/*
** Runtime shape: invalid shapes are refused, and once a model exists the
** process keeps its shape, including against a checkpoint of another one.
*/
static void test_lm_shape_guard(void)
{
	lm *a;
	FILE *fp;
	int d;

	assert(lm_shape_set(LM_D_MODEL, LM_N_HEADS, LM_D_FF, LM_N_BLOCKS) == 0);
	assert(lm_shape_set(LM_D_MODEL + 1, LM_N_HEADS, LM_D_FF, LM_N_BLOCKS) == -1);
	assert(lm_shape_set(LM_D_MODEL, 0, LM_D_FF, LM_N_BLOCKS) == -1);
	srand(14);
	a = lm_create();
	assert(a);
	assert(lm_shape_frozen());
	d = LM_D_MODEL;
	assert(lm_shape_set(2 * d, LM_N_HEADS, LM_D_FF, LM_N_BLOCKS) == -1);
	assert(LM_D_MODEL == d);
	assert(lm_save(a, "objects/test_lm_shape.bin") == 0);
	d *= 2;
	fp = fopen("objects/test_lm_shape.bin", "r+b");
	assert(fp);
	assert(fseek(fp, 2 * (long)sizeof(int), SEEK_SET) == 0);
	assert(fwrite(&d, sizeof(int), 1, fp) == 1);
	fclose(fp);
	assert(lm_load("objects/test_lm_shape.bin") == NULL);
	assert(LM_D_MODEL == d / 2);
	lm_free(&a);
}

/* --lr-sched-from: warmup and cosine restart at the given Adam step. */
static void test_lr_sched_from(void)
{
	lm_train_set_lr_schedule(100, 1000, "cosine");
	lm_train_set_lr_sched_from(0);
	assert(fabs(lm_train_step_lr(1.0, 29000) - 0.0) < 1e-12);
	lm_train_set_lr_sched_from(29000);
	assert(fabs(lm_train_step_lr(1.0, 29000) - 0.01) < 1e-12);
	assert(fabs(lm_train_step_lr(1.0, 29099) - 1.0) < 1e-12);
	assert(fabs(lm_train_step_lr(1.0, 29600) - 0.5) < 1e-12);
	assert(fabs(lm_train_step_lr(1.0, 31000) - 0.0) < 1e-12);
	assert(fabs(lm_train_step_lr(1.0, 10) - 0.01) < 1e-12);
	lm_train_set_lr_sched_from(0);
	lm_train_set_lr_schedule(0, 0, "none");
}

static void test_lm_merge_average(void)
{
	lm *a;
	lm *b;
	lm *models[2];
	lm *m;
	int i;
	double sum;

	srand(17);
	a = lm_create();
	b = lm_create();
	assert(a && b);
	a->w_head->data[0] = 2.0;
	b->w_head->data[0] = 4.0;
	models[0] = a;
	models[1] = b;
	assert(lm_merge_average(models, 2, &m) == 0);
	assert(m);
	assert(fabs(m->w_head->data[0] - 3.0) < 1e-4);
	sum = 0.0;
	for (i = 0; i < m->b_head->n; i++)
		sum += fabs(m->b_head->data[i]
		    - 0.5 * (a->b_head->data[i] + b->b_head->data[i]));
	assert(sum < 1e-4);
	lm_free(&a);
	lm_free(&b);
	lm_free(&m);
}

static void test_lm_checkpoint_resume(void)
{
	lm *a;
	lm *b;
	lm_adam *oa;
	lm_adam *ob;
	text_dataset *ds;
	double loss1;
	double loss2;
	int epoch;
	int step;

	srand(13);
	a = lm_create();
	ds = text_dataset_load("data/toy_micro.txt", 8);
	oa = lm_adam_create(a);
	assert(a && ds && oa);
	loss1 = lm_train_corpus(a, ds, oa, 1, 2, 0.01, 0, NULL, 0, 0, 0);
	assert(lm_save_checkpoint(a, oa, 1, 0, "objects/test_ckpt.bin") == 0);
	b = lm_load_checkpoint("objects/test_ckpt.bin", &ob, &epoch, &step);
	assert(b && ob && epoch == 1);
	loss2 = lm_train_corpus(b, ds, ob, 1, 2, 0.01, 0, NULL, 0, 0, 0);
	assert(loss2 > 0.0 && loss1 > 0.0);
	lm_adam_free(&oa);
	lm_adam_free(&ob);
	text_dataset_free(&ds);
	lm_free(&a);
	lm_free(&b);
}

/* Mid-epoch checkpoint: same window order on resume, position kept. */
static void test_lm_mid_epoch_resume(void)
{
	int a[64];
	int b[64];
	int seen[64];
	int i;
	int same;
	lm *m;
	lm *m2;
	lm_adam *o;
	lm_adam *o2;
	text_dataset *ds;
	int epoch;
	int step;
	FILE *fp;

	lm_train_set_shuffle_seed(7);
	lm_train_epoch_order(a, 64, 3);
	lm_train_epoch_order(b, 64, 3);
	assert(memcmp(a, b, sizeof(a)) == 0);
	memset(seen, 0, sizeof(seen));
	for (i = 0; i < 64; i++) {
		assert(a[i] >= 0 && a[i] < 64 && !seen[a[i]]);
		seen[a[i]] = 1;
	}
	lm_train_epoch_order(b, 64, 4);
	same = memcmp(a, b, sizeof(a)) == 0;
	assert(!same);

	srand(15);
	m = lm_create();
	o = m ? lm_adam_create(m) : NULL;
	ds = text_dataset_load("data/toy_micro.txt", 8);
	assert(m && o && ds);
	assert(lm_save_checkpoint(m, o, 2, 5, "objects/test_mid.bin") == 0);
	fp = fopen("objects/test_mid.bin.tmp", "rb");
	assert(!fp);
	m2 = lm_load_checkpoint("objects/test_mid.bin", &o2, &epoch, &step);
	assert(m2 && o2 && epoch == 2 && step == 5);
	/* Resume near the end: only the last windows of the epoch run. */
	lm_train_set_resume_pos(text_dataset_n_windows(ds) - 2);
	assert(lm_train_corpus(m2, ds, o2, 1, 2, 0.01, 0, NULL, epoch, 0, 0)
	    > 0.0);
	lm_adam_free(&o);
	lm_adam_free(&o2);
	text_dataset_free(&ds);
	lm_free(&m);
	lm_free(&m2);
	remove("objects/test_mid.bin");
}

/* Mid-epoch resume rebuilds the same window order from seed and epoch. */
static void test_lm_epoch_order(void)
{
	int a[100];
	int b[100];
	int seen[100];
	int i;
	int same;

	lm_train_set_shuffle_seed(7);
	lm_train_epoch_order(a, 100, 3);
	lm_train_epoch_order(b, 100, 3);
	memset(seen, 0, sizeof(seen));
	for (i = 0; i < 100; i++) {
		assert(a[i] == b[i]);
		assert(a[i] >= 0 && a[i] < 100 && !seen[a[i]]);
		seen[a[i]] = 1;
	}
	lm_train_epoch_order(b, 100, 4);
	same = 0;
	for (i = 0; i < 100; i++)
		same += a[i] == b[i];
	assert(same < 100);
	lm_train_set_shuffle_seed(1);
}

/* A checkpoint keeps the epoch and window it reached; no .tmp is left. */
static void test_lm_checkpoint_mid_epoch(void)
{
	lm *a;
	lm *b;
	lm_adam *oa;
	lm_adam *ob;
	FILE *fp;
	int epoch;
	int step;

	srand(15);
	a = lm_create();
	oa = lm_adam_create(a);
	assert(a && oa);
	assert(lm_save_checkpoint(a, oa, 2, 1234, "objects/test_mid.bin") == 0);
	fp = fopen("objects/test_mid.bin.tmp", "rb");
	assert(!fp);
	b = lm_load_checkpoint("objects/test_mid.bin", &ob, &epoch, &step);
	assert(b && ob && epoch == 2 && step == 1234);
	remove("objects/test_mid.bin");
	lm_adam_free(&oa);
	lm_adam_free(&ob);
	lm_free(&a);
	lm_free(&b);
}

static void test_lm_perplexity(void)
{
	lm *model;
	text_dataset *ds;
	int ids[LM_MAX_CTX];
	int n;
	double ppl;

	srand(14);
	model = lm_create();
	ds = text_dataset_load("data/toy_val.txt", 4);
	assert(model && ds);
	assert(text_dataset_window(ds, 0, ids, &n) == 0);
	ppl = lm_perplexity(model, ids, n);
	assert(ppl >= 1.0);
	lm_free(&model);
	text_dataset_free(&ds);
}

static void test_lm_generate_from_checkpoint(void)
{
	lm *model;
	lm_adam *opt;
	text_dataset *ds;
	lm *loaded;
	char out[128];
	int n;

	srand(15);
	model = lm_create();
	ds = text_dataset_load("data/toy_micro.txt", 8);
	opt = lm_adam_create(model);
	assert(model && ds && opt);
	lm_train_corpus(model, ds, opt, 1, 2, 0.01, 0, NULL, 0, 0, 0);
	assert(lm_save_checkpoint(model, opt, 1, 0, "objects/gen_ckpt.bin") == 0);
	loaded = lm_load_checkpoint("objects/gen_ckpt.bin", NULL, NULL, NULL);
	assert(loaded);
	n = lm_generate(loaded, "he", out, (int)sizeof(out), 4, 0.0, 0, 1.0);
	assert(n > 0);
	lm_adam_free(&opt);
	text_dataset_free(&ds);
	lm_free(&model);
	lm_free(&loaded);
}

static void test_text_dataset(void)
{
	text_dataset *ds;
	int ids[LM_MAX_CTX];
	int n;
	int nw;

	ds = text_dataset_load("data/toy_tiny.txt", 8);
	assert(ds);
	nw = text_dataset_n_windows(ds);
	assert(nw > 0);
	assert(text_dataset_window(ds, 0, ids, &n) == 0);
	assert(n == 8);
	text_dataset_free(&ds);
}

/* Pretokenized id files load (mapped on POSIX) and slice into windows. */
static void test_text_dataset_ids_file(void)
{
	text_dataset *ds;
	FILE *fp;
	int vals[40];
	int ids[LM_MAX_CTX];
	int n;
	int i;

	for (i = 0; i < 40; i++)
		vals[i] = 300 + i;
	fp = fopen("objects/test_ids.bin", "wb");
	assert(fp && fwrite(vals, sizeof(int), 40, fp) == 40);
	fclose(fp);
	ds = text_dataset_load_ids("objects/test_ids.bin", 8);
	assert(ds && ds->n_ids == 40);
	text_dataset_set_stride(ds, 8);
	assert(text_dataset_n_windows(ds) == 5);
	assert(text_dataset_window(ds, 4, ids, &n) == 0);
	assert(n == 8 && ids[0] == 332 && ids[7] == 339);
	text_dataset_free(&ds);
	assert(!ds);
	remove("objects/test_ids.bin");
}

/* *_mids.bin: negative ids decode to -(v+1) and come back masked. */
static void test_text_dataset_masked_ids(void)
{
	text_dataset *ds;
	FILE *fp;
	int vals[8] = { 10, -12, -13, 14, 15, -17, 18, 19 };
	int ids[LM_MAX_CTX];
	unsigned char loss[LM_MAX_CTX];
	int n;

	fp = fopen("objects/test_chat_mids.bin", "wb");
	assert(fp && fwrite(vals, sizeof(int), 8, fp) == 8);
	fclose(fp);
	ds = text_dataset_load_tok("objects/test_chat_mids.bin", 8, NULL);
	assert(ds && ds->masked);
	assert(text_dataset_window_mask(ds, 0, ids, loss, &n) == 0 && n == 8);
	assert(ids[0] == 10 && ids[1] == 11 && ids[2] == 12 && ids[5] == 16);
	assert(loss[0] == 1 && loss[1] == 0 && loss[2] == 0 && loss[3] == 1);
	assert(loss[5] == 0 && loss[7] == 1);
	assert(text_dataset_head(ds, ids, 4) == 4 && ids[1] == 11);
	text_dataset_free(&ds);
	remove("objects/test_chat_mids.bin");
}

/* Pretokenized mixes pass 2^31 ids: window count must not overflow. */
static void test_text_dataset_huge_ids(void)
{
	text_dataset ds;

	memset(&ds, 0, sizeof(ds));
	ds.n_ids = 3000000000L;
	ds.window = 256;
	ds.stride = 256;
	assert(text_dataset_n_windows(&ds) == 11718750);
	ds.stride = 1;
	assert(text_dataset_n_windows(&ds) == INT_MAX);
}

static void test_chat_reply_cut(void)
{
	char a[] = " Paris is the capital.\nUser: and Spain?\nAssistant: Madrid";
	char b[] = "def f(x):\n    return x\n\nAssistant: more";
	char c[] = "plain answer \n\n";

	chat_reply_cut(a);
	assert(strcmp(a, " Paris is the capital.") == 0);
	chat_reply_cut(b);
	assert(strcmp(b, "def f(x):\n    return x") == 0);
	chat_reply_cut(c);
	assert(strcmp(c, "plain answer") == 0);
}

static const char bpe_sample[] =
	"the cat sat on the mat. the cat saw the other cat on the mat.\n"
	"the hat and the bat sat on the mat too. caf\xc3\xa9 au lait!\n";

/* New vocabs keep indentation in one word; old ones encode as before. */
static void test_bpe_ws_runs(void)
{
	static const char code[] = "\n        return x\n        return y\n";
	bpe *tok;
	bpe *old;
	bpe *back;
	int ids[64];
	int n_new;
	int n_old;
	char out[64];

	tok = bpe_train_text(code, strlen(code), 300);
	assert(tok && tok->ws_runs);
	n_new = bpe_encode(tok, "        return", ids, 64);
	assert(bpe_decode(tok, ids, n_new, out, sizeof(out)) == 14);
	assert(strcmp(out, "        return") == 0);
	old = bpe_clone(tok);
	assert(old && old->ws_runs);
	old->ws_runs = 0;
	n_old = bpe_encode(old, "        return", ids, 64);
	assert(n_new < n_old);
	assert(bpe_save(tok, "objects/test_ws.vocab") == 0);
	back = bpe_load("objects/test_ws.vocab");
	assert(back && back->ws_runs && bpe_equal(back, tok));
	bpe_free(&back);
	assert(bpe_save(old, "objects/test_ws.vocab") == 0);
	back = bpe_load("objects/test_ws.vocab");
	assert(back && !back->ws_runs && !bpe_equal(back, tok));
	bpe_free(&back);
	bpe_free(&old);
	bpe_free(&tok);
}

/* One table: both paths land in dw_head, and the file round-trips without it. */
static void test_lm_tied(void)
{
	bpe *tok;
	lm *m;
	lm *loaded;
	lm_cache *cache;
	mat *dh;
	lm_info info;
	ann_real row[LM_D_MODEL];
	int ids[6];
	int n;
	int j;
	double g;
	double num;
	double lp;
	double lm_;
	double saved;
	const double eps = 1e-2;

	srand(9);
	tok = bpe_train_text(bpe_sample, strlen(bpe_sample), 280);
	assert(tok);
	m = lm_create_bpe_tied(tok);
	assert(m && m->embed->tied && m->embed->table == m->w_head);
	tok = bpe_clone(m->bpe);
	assert(tok);
	loaded = lm_create_bpe(tok);
	assert(loaded);
	assert(lm_param_count(loaded) - lm_param_count(m)
	    == m->w_head->rows * m->w_head->cols);
	lm_free(&loaded);
	assert(embed_lookup_row(row, m->embed, 7) == 0);
	for (j = 0; j < LM_D_MODEL; j++)
		assert(fabs(row[j] - mat_get(m->w_head, j, 7) * m->embed->scale)
		    < 1e-6);

	/* The input token ids[1] is also the first target. */
	n = lm_encode(m, "the cat the", ids, 6);
	assert(n >= 2);
	cache = lm_cache_create(n);
	dh = mat_create(n, LM_D_MODEL);
	assert(cache && dh);
	lm_zero_grad(m);
	assert(lm_forward_cache(m, ids, n, cache) == 0);
	assert(lm_loss_backward(m, cache, ids, n, dh, NULL) == 0);
	assert(lm_backward(m, dh, cache) == 0);
	g = mat_get(m->dw_head, 0, ids[1]);
	saved = mat_get(m->w_head, 0, ids[1]);
	mat_set(m->w_head, 0, ids[1], saved + eps);
	lp = lm_nll(m, ids, n);
	mat_set(m->w_head, 0, ids[1], saved - eps);
	lm_ = lm_nll(m, ids, n);
	mat_set(m->w_head, 0, ids[1], saved);
	num = (lp - lm_) / (2.0 * eps) * (double)(n - 1);
	assert(fabs(g - num) < 5e-2 * (1.0 + fabs(num)));
	lm_cache_free(&cache);
	mat_free(&dh);

	/* Scatter alone: a repeated token sums its rows, times the scale. */
	lm_zero_grad(m);
	dh = mat_create(2, LM_D_MODEL);
	assert(dh);
	for (j = 0; j < LM_D_MODEL; j++) {
		mat_set(dh, 0, j, 0.25 + (double)j);
		mat_set(dh, 1, j, 0.5);
	}
	ids[0] = ids[1] = 7;
	assert(embed_backward(m->embed, dh, ids, 2) == 0);
	for (j = 0; j < LM_D_MODEL; j++)
		assert(fabs(mat_get(m->dw_head, j, 7)
		    - (0.75 + (double)j) * m->embed->scale) < 1e-3);
	assert(mat_get(m->dw_head, 0, 8) == 0.0);
	mat_free(&dh);

	assert(lm_save(m, "objects/test_lm_tied.bin") == 0);
	assert(lm_info_peek("objects/test_lm_tied.bin", &info) == 0);
	assert(info.magic_kind == LM_INFO_MAGIC_LMCT && info.is_bpe);
	assert(info.n_merges == m->bpe->n_merges);
	loaded = lm_load("objects/test_lm_tied.bin");
	assert(loaded && loaded->embed->tied
	    && loaded->embed->table == loaded->w_head);
	assert(loaded->bpe->ws_runs && bpe_equal(loaded->bpe, m->bpe));
	assert(fabs(loaded->w_head->data[3] - m->w_head->data[3]) < 1e-7);
	lm_free(&loaded);
	lm_free(&m);
}

static void test_bpe_roundtrip(void)
{
	bpe *b;
	bpe *b2;
	int ids[256];
	char out[256];
	int n;
	int nb;
	const char *unseen = "a cat on the roof, na\xc3\xafve  \t\n\n x";

	b = bpe_train_text(bpe_sample, strlen(bpe_sample), 300);
	assert(b);
	assert(b->vocab_size > BPE_BASE && b->vocab_size <= 300);
	assert(b->n_merges == b->vocab_size - BPE_BASE);
	n = bpe_encode(b, bpe_sample, ids, 256);
	assert(n > 0 && n < (int)strlen(bpe_sample));
	assert(bpe_decode(b, ids, n, out, sizeof(out)) == (int)strlen(bpe_sample));
	assert(strcmp(out, bpe_sample) == 0);
	/* Unseen text still round-trips through the byte fallback. */
	n = bpe_encode(b, unseen, ids, 256);
	assert(n > 0);
	assert(bpe_decode(b, ids, n, out, sizeof(out)) == (int)strlen(unseen));
	assert(strcmp(out, unseen) == 0);
	/* Training is deterministic. */
	b2 = bpe_train_text(bpe_sample, strlen(bpe_sample), 300);
	assert(b2 && bpe_equal(b, b2));
	bpe_free(&b2);
	/* Text vocab file save/load. */
	assert(bpe_save(b, "objects/test_bpe.vocab") == 0);
	b2 = bpe_load("objects/test_bpe.vocab");
	assert(b2 && bpe_equal(b, b2));
	nb = bpe_encode(b2, bpe_sample, ids, 256);
	assert(nb > 0);
	bpe_free(&b2);
	/* Fewer merges than requested is fine; zero merges == byte ids. */
	b2 = bpe_train_text("ab", 2, BPE_BASE);
	assert(b2 && b2->n_merges == 0);
	assert(bpe_encode(b2, "ab", ids, 8) == 2);
	assert(ids[0] == VOCAB_SPECIALS + 'a');
	bpe_free(&b2);
	bpe_free(&b);
}

static void test_bpe_lm_checkpoint(void)
{
	bpe *tok;
	lm *a;
	lm *c;
	lm *loaded;
	int ids[32];
	char out[64];
	int n;

	srand(5);
	tok = bpe_train_text(bpe_sample, strlen(bpe_sample), 280);
	assert(tok);
	a = lm_create_bpe(tok);
	assert(a && a->vocab_size == tok->vocab_size && a->bpe == tok);
	assert(lm_save(a, "objects/test_lm_bpe.bin") == 0);
	loaded = lm_load("objects/test_lm_bpe.bin");
	assert(loaded && loaded->bpe && bpe_equal(loaded->bpe, a->bpe));
	assert(loaded->vocab_size == a->vocab_size);
	n = lm_encode(loaded, "the cat", ids, 32);
	assert(n > 0 && n < 7);
	assert(lm_decode(loaded, ids, n, out, sizeof(out)) == 7);
	assert(strcmp(out, "the cat") == 0);
	assert(lm_generate(loaded, "the cat", out, (int)sizeof(out), 2, 0.0, 0,
	    1.0) >= 0);
	/* Byte models still use the legacy LMCF layout and byte tokenizer. */
	c = lm_create();
	assert(c && c->bpe == NULL);
	tok = bpe_clone(a->bpe);
	assert(tok && lm_attach_bpe(c, tok) != 0);	/* size mismatch */
	bpe_free(&tok);
	lm_free(&c);
	lm_free(&a);
	lm_free(&loaded);
}

static void write_letter_docs(const char *path, int ndocs, int len)
{
	FILE *fp;
	int d;
	int i;

	fp = fopen(path, "w");
	assert(fp);
	for (d = 0; d < ndocs; d++) {
		for (i = 0; i < len; i++)
			fputc('a' + d, fp);
		fputs("\n\n", fp);
	}
	fclose(fp);
}

/* Bit mask of letters present in a dataset; asserts every window is single-letter. */
static unsigned int dataset_letters(const text_dataset *ds, int window)
{
	unsigned int mask;
	int ids[LM_MAX_CTX];
	int n;
	int i;
	int k;

	mask = 0;
	for (i = 0; i < text_dataset_n_windows(ds); i++) {
		assert(text_dataset_window(ds, i, ids, &n) == 0 && n == window);
		for (k = 1; k < window; k++)
			assert(ids[k] == ids[0]);	/* no window crosses documents */
		mask |= 1u << (ids[0] - VOCAB_SPECIALS - 'a');
	}
	return mask;
}

static unsigned int stream_letters(text_stream *st, long *count)
{
	unsigned int mask;
	int ids[LM_MAX_CTX];
	int n;
	int k;

	mask = 0;
	*count = 0;
	while (text_stream_next(st, ids, &n) == 1) {
		(*count)++;
		for (k = 0; k < n; k++) {
			if (ids[k] != VOCAB_EOS)
				mask |= 1u << (ids[k] - VOCAB_SPECIALS - 'a');
		}
	}
	return mask;
}

static void test_split_and_stream(void)
{
	const char *path = "objects/test_docs.txt";
	text_split sp;
	text_dataset *tr;
	text_dataset *va;
	text_stream *st;
	text_stream *sv;
	unsigned int mt;
	unsigned int mv;
	long ct;
	long cv;
	int mode;
	int ids[LM_MAX_CTX];
	int n;

	write_letter_docs(path, 20, 40);
	for (mode = TEXT_SPLIT_DOC; mode <= TEXT_SPLIT_OFFSET; mode++) {
		assert(text_split_init(&sp, path, mode, 0.3, 1) == 0);
		assert(text_dataset_load_split(path, 8, NULL, &sp, &tr, &va) == 0);
		assert(tr && va);
		mt = dataset_letters(tr, 8);
		mv = dataset_letters(va, 8);
		assert(mt && mv && (mt & mv) == 0);	/* disjoint documents */
		assert((mt | mv) == (1u << 20) - 1);	/* every document used */
		/* Streaming sees exactly the same documents on each side. */
		st = text_stream_open(path, 8, NULL, &sp, TEXT_SIDE_TRAIN, 0, 0, 1);
		sv = text_stream_open(path, 8, NULL, &sp, TEXT_SIDE_VAL, 0, 0, 1);
		assert(st && sv);
		assert(stream_letters(st, &ct) == mt && ct > 0);
		assert(stream_letters(sv, &cv) == mv && cv > 0);
		text_stream_free(&st);
		text_stream_free(&sv);
		text_dataset_free(&tr);
		text_dataset_free(&va);
	}
	/* Offset split: validation is the tail of the file. */
	assert(text_split_init(&sp, path, TEXT_SPLIT_OFFSET, 0.25, 1) == 0);
	assert(text_dataset_load_split(path, 8, NULL, &sp, &tr, &va) == 0);
	mt = dataset_letters(tr, 8);
	mv = dataset_letters(va, 8);
	assert(mt == (1u << 15) - 1 && mv == ((1u << 20) - 1) - ((1u << 15) - 1));
	text_dataset_free(&tr);
	text_dataset_free(&va);

	/* Packing: 20 docs * (40 ids + EOS), stride window-1 => 117 windows. */
	st = text_stream_open(path, 8, NULL, NULL, TEXT_SIDE_ALL, 0, 0, 1);
	assert(st && text_stream_stride(st) == 7);
	for (n = 0; text_stream_next(st, ids, &mode) == 1; n++)
		assert(mode == 8);
	assert(n == 117 && text_stream_count(st) == 117);
	assert(text_stream_rewind(st) == 0 && text_stream_last_count(st) == 117);
	assert(text_stream_next(st, ids, &n) == 1 && ids[0] == VOCAB_SPECIALS + 'a');
	text_stream_free(&st);
	/* Shuffle buffer yields the same multiset of windows, different order. */
	st = text_stream_open(path, 8, NULL, NULL, TEXT_SIDE_ALL, 0, 16, 7);
	assert(st);
	stream_letters(st, &ct);
	assert(ct == 117);
	assert(text_stream_rewind(st) == 0);
	stream_letters(st, &ct);
	assert(ct == 117);
	text_stream_free(&st);
}

static void test_lm_backprop_head(void)
{
	lm *model;
	lm_cache *cache;
	mat *dhidden;
	int ids[4];
	int n;
	double g_analytic;
	double g_numeric;
	double eps;
	double loss_p;
	double loss_m;
	double saved;

	srand(7);
	model = lm_create();
	assert(model);
	n = tokenize_encode("hi", ids, LM_MAX_CTX);
	assert(n >= 2);
	cache = lm_cache_create(n);
	dhidden = mat_create(n, LM_D_MODEL);
	assert(cache && dhidden);
	lm_zero_grad(model);
	assert(lm_forward_cache(model, ids, n, cache) == 0);
	assert(lm_loss_backward(model, cache, ids, n, dhidden, NULL) == 0);
	assert(lm_backward(model, dhidden, cache) == 0);
	g_analytic = mat_get(model->dw_head, 0, ids[1]);
	eps = 1e-2;
	saved = mat_get(model->w_head, 0, ids[1]);
	mat_set(model->w_head, 0, ids[1], saved + eps);
	loss_p = lm_nll(model, ids, n);
	mat_set(model->w_head, 0, ids[1], saved - eps);
	loss_m = lm_nll(model, ids, n);
	mat_set(model->w_head, 0, ids[1], saved);
	g_numeric = (loss_p - loss_m) / (2.0 * eps);
	/* mean NLL vs sum of CE: scale by (n-1) for comparable grad */
	g_numeric *= (double)(n - 1);
	assert(fabs(g_analytic - g_numeric) < 2e-2 || fabs(g_analytic) < 1e-6);
	lm_cache_free(&cache);
	mat_free(&dhidden);
	lm_free(&model);
}

static void test_lm_generate_smoke(void)
{
	lm *model;
	char out[128];
	int n;

	srand(3);
	model = lm_create();
	assert(model);
	lm_train_steps(model, "ab", 10, 0.01);
	n = lm_generate(model, "a", out, (int)sizeof(out), 4, 0.0, 0, 1.0);
	assert(n > 0);
	assert(out[0] != '\0');
	lm_free(&model);
}

static void test_gpu_stub(void)
{
	assert(gpu_available() == 0);
	assert(strcmp(gpu_backend_name(), "cpu") == 0);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	assert(gpu_sync_mode() == GPU_SYNC_BATCH);
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	assert(gpu_sync_mode() == GPU_SYNC_EAGER);
}

static void test_gpu_gemm_bwd_stub(void)
{
	mat *a;
	mat *b;
	mat *c;
	mat *da;
	mat *db;

	a = mat_create(2, 2);
	b = mat_create(2, 2);
	c = mat_create(2, 2);
	da = mat_create(2, 2);
	db = mat_create(2, 2);
	assert(a && b && c && da && db);
	assert(gpu_mat_mul_bt(c, a, b) != 0);
	assert(gpu_mat_mul_at(c, a, b) != 0);
	assert(gpu_mat_outer_add(da, a, b) != 0);
	assert(gpu_dec_create(1, 2, 2, 2, 2, 1) == NULL);
	mat_free(&a);
	mat_free(&b);
	mat_free(&c);
	mat_free(&da);
	mat_free(&db);
}

/* mat_mark_written: host pointer means the host wrote; no twin on CPU. */
static void test_mat_mark_written_cpu(void)
{
	mat *m = mat_create(2, 2);

	assert(m);
	mat_mark_written(m, m->data);
	assert(m->on_device == MAT_DEV_HOST);
	mat_mark_written(m, NULL);
	assert(m->on_device == MAT_DEV_HOST);
	mat_mark_device(m);			/* no d_data: stays host */
	assert(m->on_device == MAT_DEV_HOST);
	mat_free(&m);
}

static void test_mat_device_pin_cpu(void)
{
	mat *m;

	m = mat_create(2, 3);
	assert(m);
	assert(m->d_data == NULL);
	mat_try_pin(m);
	/* Stub: pin must not allocate. */
	assert(m->d_data == NULL);
	assert(mat_device_alloc(m) != 0);
	mat_free(&m);
}

static void test_lm_decoder_cpu(void)
{
	lm *model;
	char out[128];
	int n;

	srand(31);
	model = lm_create();
	assert(model);
	assert(lm_decoder_create(model) == NULL);
	n = lm_generate(model, "hi", out, (int)sizeof(out), 4, 0.0, 0, 1.0);
	assert(n > 0);
	assert(out[0] != '\0');
	lm_free(&model);
}

static void test_qmat_roundtrip(void)
{
	mat *m;
	qmat *q;
	vec *y;
	ann_real x[2];
	double ref0;
	double ref1;

	m = mat_create(2, 2);
	assert(m);
	mat_set(m, 0, 0, 1.0);
	mat_set(m, 0, 1, -2.0);
	mat_set(m, 1, 0, 0.5);
	mat_set(m, 1, 1, 0.25);
	q = qmat_from_mat(m);
	y = vec_create(2);
	assert(q && y);
	x[0] = 1.0;
	x[1] = 2.0;
	ref0 = 1.0 * 1.0 + 2.0 * 0.5;
	ref1 = 1.0 * -2.0 + 2.0 * 0.25;
	assert(qmat_gemv_t(y, q, x) == 0);
	assert(fabs(y->data[0] - ref0) < 0.05);
	assert(fabs(y->data[1] - ref1) < 0.05);
	qmat_free(&q);
	vec_free(&y);
	mat_free(&m);
}

static void test_ann_dot_simd(void)
{
	ann_real a[4] = {1.0, 2.0, 3.0, 4.0};
	ann_real b[4] = {5.0, 6.0, 7.0, 8.0};
	ann_real x[16];
	ann_real y[16];
	double ref;
	int i;

	assert(fabs(ann_dot(a, b, 4) - 70.0) < 1e-4);
	ref = 0.0;
	for (i = 0; i < 16; i++) {
		x[i] = (double)(i + 1);
		y[i] = (double)(16 - i);
		ref += x[i] * y[i];
	}
	assert(fabs(ann_dot(x, y, 16) - ref) < 1e-4);
	assert(ann_simd_backend() != NULL);
}

static void test_mat_mul_bt_known(void)
{
	mat *a;
	mat *b;
	mat *c;

	a = mat_create(2, 3);
	b = mat_create(2, 3);
	c = mat_create(2, 2);
	assert(a && b && c);
	/* a rows: [1,0,0] and [0,1,0]; b same -> I_2 */
	mat_set(a, 0, 0, 1.0);
	mat_set(a, 1, 1, 1.0);
	mat_set(b, 0, 0, 1.0);
	mat_set(b, 1, 1, 1.0);
	assert(mat_mul_bt(c, a, b) == 0);
	assert(fabs(mat_get(c, 0, 0) - 1.0) < 1e-4);
	assert(fabs(mat_get(c, 0, 1) - 0.0) < 1e-4);
	assert(fabs(mat_get(c, 1, 0) - 0.0) < 1e-4);
	assert(fabs(mat_get(c, 1, 1) - 1.0) < 1e-4);
	assert(mat_row(c, 0) == c->data);
	mat_free(&a);
	mat_free(&b);
	mat_free(&c);
}

static void test_arena_bump(void)
{
	arena *a;
	ann_real *p;
	ann_real *q;

	a = arena_create(1024);
	assert(a);
	p = arena_alloc(a, 8 * sizeof(ann_real));
	q = arena_alloc(a, 4 * sizeof(ann_real));
	assert(p && q);
	assert((char *)q > (char *)p);
	arena_reset(a);
	assert(a->used == 0);
	arena_free(&a);
	assert(a == NULL);
}

static void test_lm_cache_reuse(void)
{
	lm *model;
	lm_cache *c;
	transformer_cache *trc0;
	int ids[8];
	int i;

	srand(21);
	model = lm_create();
	c = lm_cache_create(8);
	assert(model && c);
	for (i = 0; i < 8; i++)
		ids[i] = i + 1;
	assert(lm_forward_cache(model, ids, 8, c) == 0);
	trc0 = c->trc;
	assert(trc0 != NULL);
	assert(lm_forward_cache(model, ids, 8, c) == 0);
	assert(c->trc == trc0);
	lm_cache_free(&c);
	lm_free(&model);
}


static void test_lm_rejects_double_magic(void)
{
	FILE *fp;
	int magic;
	lm *m;

	magic = (int)LM_MAGIC_F64;
	fp = fopen("objects/test_lmck.bin", "wb");
	assert(fp);
	assert(fwrite(&magic, sizeof(int), 1, fp) == 1);
	fclose(fp);
	assert(LM_MAGIC == 0x46434D4CUL);
	assert((int)sizeof(ann_real) == 4);
	m = lm_load("objects/test_lmck.bin");
	assert(m == NULL);
}

/* lm bench step hook: production pack_run + Adam, loss falls on a fixed batch. */
static void test_lm_bench_packed(void)
{
	lm *m;
	lm_adam *o;
	lm_step_time st[6];
	int ids[2 * 8];
	int B;
	int i;
	double f;
	double p;

	srand(3);
	m = lm_create_vocab(300);
	o = m ? lm_adam_create(m) : NULL;
	assert(m && o && m->vocab_size == 300);
	for (i = 0; i < 2 * 8; i++)
		ids[i] = VOCAB_SPECIALS + (i * 7) % 200;
	B = 2;
	assert(lm_train_bench_packed(m, o, ids, &B, 8, 1e-3, 1, 6, 1, st) == 0);
	assert(B == 2);
	for (i = 0; i < 6; i++) {
		assert(st[i].ms >= 0.0);
		assert(st[i].fwd_ms >= 0.0 && st[i].adam_ms >= 0.0);
	}
	assert(st[0].ce > 0.0 && st[5].ce > 0.0 && st[5].ce < st[0].ce);
	/* FLOP model: 6*(L*(4D^2 + 2*D*FF) + D*V) + 6*L*T*D. */
	p = (double)LM_N_BLOCKS * (4.0 * LM_D_MODEL * LM_D_MODEL
	    + 2.0 * LM_D_MODEL * LM_D_FF) + (double)LM_D_MODEL * 300.0;
	f = 6.0 * p + 6.0 * LM_N_BLOCKS * 8.0 * LM_D_MODEL;
	assert(fabs(lm_bench_flops_per_token(8, 300) - f) < 1e-6 * f);
	lm_adam_free(&o);
	lm_free(&m);
}

/* run1b seams, one per worker. */
#include "r1b_rms.inc"
#include "r1b_swiglu.inc"
#include "r1b_rope.inc"
#include "r1b_opt.inc"
#include "r1b_lm.inc"
#include "r1b_sched.inc"

static void test_train_flops_meter(void)
{
	double f_relu;
	double f_sw;
	double expected_sw;

	f_relu = lm_train_flops_per_token(1000, 0, 64);
	f_sw = lm_train_flops_per_token(1000, 1, 64);
	expected_sw = 6.0 * ((double)LM_N_BLOCKS * (4.0 * LM_D_MODEL * LM_D_MODEL
	    + 3.0 * LM_D_MODEL * LM_D_FF) + (double)LM_D_MODEL * 1000.0)
	    + 6.0 * (double)LM_N_BLOCKS * 64.0 * LM_D_MODEL;
	assert(fabs(f_sw - expected_sw) < 1e-6);
	/* SwiGLU adds 6 * L * D * FF FLOPs/tok over 2-matrix ReLU FFN. */
	assert(fabs((f_sw - f_relu)
	    - 6.0 * (double)LM_N_BLOCKS * LM_D_MODEL * LM_D_FF) < 1e-6);
	/* Head term is 6 * D * V. */
	assert(fabs((lm_train_flops_per_token(2000, 1, 64) - f_sw)
	    - 6.0 * (double)LM_D_MODEL * 1000.0) < 1e-6);
}

static void test_ffn_cache_alias_init(void)
{
	ffn *f;
	ffn_cache *c;
	mat *x;
	mat *y;
	int i;

	f = ffn_create();
	x = mat_create(4, LM_D_MODEL);
	y = mat_create(4, LM_D_MODEL);
	assert(f && x && y);
	for (i = 0; i < 8; i++) {
		c = ffn_cache_create(4);
		assert(c && c->x_in_alias == 0);
		assert(ffn_forward_cache_res(y, x, f, c, NULL) == 0);
		assert(c->x_in_alias == 1);
		ffn_cache_free(&c);
	}
	mat_free(&y);
	mat_free(&x);
	ffn_free(&f);
}

int main(void)
{
	test_ffn_cache_alias_init();
	test_mse_known();
	test_forward_shape();
	test_create_free_cycle();
	test_create_rejects_empty();
	test_vec_dot_axpy();
	test_mat_mul_known();
	test_tensor_views();
	test_mat_mul_blocked_matches_naive();
	test_softmax();
	test_cross_entropy();
	test_xor_trains();
	test_xor_minibatches();
	test_xor_adam();
	test_serialize_roundtrip();
	test_tokenize_roundtrip();
	test_vocab_byte();
	test_embed_lookup();
	test_posenc_changes();
	test_attn_qkv();
	test_attn_self();
	test_attn_mha();
	test_ffn_relu_path();
	test_layernorm_zero_mean();
	test_resid_add();
	test_attn_causal();
	test_transformer_block();
	test_lm_ntp_loss_drops();
	test_lm_generate_smoke();
	test_lm_backprop_head();
	test_text_dataset();
	test_text_dataset_ids_file();
	test_text_dataset_masked_ids();
	test_text_dataset_huge_ids();
	test_chat_reply_cut();
	test_bpe_roundtrip();
	test_bpe_lm_checkpoint();
	test_bpe_ws_runs();
	test_lm_tied();
	test_split_and_stream();
	test_lm_train_corpus();
	test_lm_packed_matches_sequential();
	test_lm_loss_mask();
	test_lm_serialize_roundtrip();
	test_lm_load_shorter_ctx();
	test_lm_shape_guard();
	test_lr_sched_from();
	test_lm_merge_average();
	test_lm_checkpoint_resume();
	test_lm_epoch_order();
	test_lm_checkpoint_mid_epoch();
	test_lm_mid_epoch_resume();
	test_lm_rejects_double_magic();
	test_lm_perplexity();
	test_lm_generate_from_checkpoint();
	test_arena_bump();
	test_lm_cache_reuse();
	test_mat_mul_bt_known();
	test_ann_dot_simd();
	test_qmat_roundtrip();
	test_lm_decoder_cpu();
	test_gpu_stub();
	test_mat_mark_written_cpu();
	test_mat_device_pin_cpu();
	test_gpu_gemm_bwd_stub();
	{
		lm *m;
		lm_adam *o;
		double ms;

		m = lm_create();
		o = m ? lm_adam_create(m) : NULL;
		assert(m && o);
		ms = lm_bench_train_ms(m, o, 8, 2);
		assert(ms >= 0.0);
		lm_adam_free(&o);
		lm_free(&m);
	}
	test_lm_bench_packed();
	test_train_flops_meter();
	test_r1b_rms();
	test_r1b_swiglu();
	test_r1b_rope();
	test_r1b_opt();
	test_r1b_lm();
	test_r1b_sched();
	puts("ok");
	return 0;
}
