/*
**	Code steering edit of an LM, without training (CPU only).
**
**	  scripts/lm_steer MODEL                 # measure, then try edits on held-out text
**	  scripts/lm_steer MODEL L ALPHA OUT     # apply one edit and save the model to OUT
**
**	The residual stream after block L is averaged over code windows and over
**	web windows (training ids); their difference, times ALPHA, is added to
**	block L's FFN output bias b2, which is added to every position's residual.
**	The model then reads any context a little more as code. Each edit is scored
**	by the mean NLL on held-out code and web windows (the validation ids).
**
**	Environment: LM_STEER_WIN (windows per class for the means, default 48),
**	LM_STEER_EVAL (windows per class for the scores, default 24).
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "block.h"
#include "ffn.h"
#include "lm.h"
#include "lm_serialize.h"

#define W	256	/* window: below ATT_BLOCK, the host attention stays cheap */
#define TRAIN	"data/mix_train_ids.bin"
#define VAL_CODE "data/mix_val_code_ids.bin"
#define VAL_WEB	"data/mix_val_web_ids.bin"
#define CODE_IDS 603362012L	/* code ids at the end of TRAIN (build_mix.log) */
#define WEB_OFF	2000000000L

static int env_int(const char *name, int def)
{
	const char *v = getenv(name);

	return v && atoi(v) > 0 ? atoi(v) : def;
}

/* n windows of W ids, spread evenly over [off, off + span) of an int32 file. */
static int *read_windows(const char *path, long off, long span, int n)
{
	FILE *f;
	int *ids;
	long step;
	int i;

	ids = malloc((size_t)n * W * sizeof(int));
	f = fopen(path, "rb");
	if (!ids || !f) {
		fprintf(stderr, "lm_steer: cannot read %s\n", path);
		exit(1);
	}
	if (span <= 0) {
		fseek(f, 0, SEEK_END);
		span = ftell(f) / 4 - off;
	}
	step = (span - W) / n;
	for (i = 0; i < n; i++)
		if (fseek(f, (off + i * step) * 4, SEEK_SET) != 0
		    || fread(ids + (size_t)i * W, sizeof(int), W, f) != W) {
			fprintf(stderr, "lm_steer: short read in %s\n", path);
			exit(1);
		}
	fclose(f);
	return ids;
}

/* Adds the mean residual after each block over n windows into sums[L][D]. */
static void residual_means(lm *m, const int *ids, int n, double *sums)
{
	lm_cache *c;
	const mat *r;
	int nb = m->tr->n_blocks;
	int i;
	int l;
	int t;
	int d;

	c = lm_cache_create(W);
	if (!c)
		exit(1);
	memset(sums, 0, (size_t)nb * LM_D_MODEL * sizeof(double));
	for (i = 0; i < n; i++) {
		if (lm_forward_cache(m, ids + (size_t)i * W, W, c) != 0)
			exit(1);
		for (l = 0; l < nb; l++) {
			r = l + 1 < nb ? c->trc->bc[l + 1].x_in : c->hidden;
			for (t = 0; t < W; t++)
				for (d = 0; d < LM_D_MODEL; d++)
					sums[(size_t)l * LM_D_MODEL + d]
					    += r->data[(size_t)t * LM_D_MODEL + d];
		}
	}
	for (d = 0; d < nb * LM_D_MODEL; d++)
		sums[d] /= (double)n * W;
	lm_cache_free(&c);
}

static double mean_nll(const lm *m, const int *ids, int n)
{
	double s = 0.0;
	int i;

	for (i = 0; i < n; i++)
		s += lm_nll(m, ids + (size_t)i * W, W);
	return s / n;
}

static void add_edit(lm *m, int l, double alpha, const double *delta)
{
	vec *b2 = m->tr->blocks[l].ffn->b2;
	int d;

	for (d = 0; d < LM_D_MODEL; d++)
		b2->data[d] += (ann_real)(alpha * delta[(size_t)l * LM_D_MODEL + d]);
}

int main(int argc, char **argv)
{
	static const int layers[] = { 1, 3, 5, 7, 9, 11 };
	static const double alphas[] = { 0.25, 0.5, 1.0 };
	int nwin = env_int("LM_STEER_WIN", 48);
	int neval = env_int("LM_STEER_EVAL", 24);
	lm *m;
	double *code;
	double *web;
	int *ids;
	int *ec;
	int *ew;
	double c0;
	double w0;
	int nb;
	int i;
	int j;
	int d;

	if (argc != 2 && argc != 5) {
		fprintf(stderr, "usage: lm_steer MODEL [LAYER ALPHA OUT]\n");
		return 2;
	}
	m = lm_load_any(argv[1]);
	if (!m)
		return 1;
	nb = m->tr->n_blocks;
	code = malloc((size_t)nb * LM_D_MODEL * sizeof(double));
	web = malloc((size_t)nb * LM_D_MODEL * sizeof(double));
	if (!code || !web)
		return 1;
	{
		FILE *f = fopen(TRAIN, "rb");
		long n;

		if (!f)
			return 1;
		fseek(f, 0, SEEK_END);
		n = ftell(f) / 4;
		fclose(f);
		ids = read_windows(TRAIN, n - CODE_IDS, CODE_IDS, nwin);
		residual_means(m, ids, nwin, code);
		free(ids);
		ids = read_windows(TRAIN, WEB_OFF, 400000000L, nwin);
		residual_means(m, ids, nwin, web);
		free(ids);
	}
	for (d = 0; d < nb * LM_D_MODEL; d++)
		code[d] -= web[d];	/* code now holds the code - web delta */
	for (i = 0; i < nb; i++) {
		double n2 = 0.0;

		for (d = 0; d < LM_D_MODEL; d++)
			n2 += code[(size_t)i * LM_D_MODEL + d]
			    * code[(size_t)i * LM_D_MODEL + d];
		printf("block %2d: |code - web| %.3f\n", i, sqrt(n2));
	}
	ec = read_windows(VAL_CODE, 0, 0, neval);
	ew = read_windows(VAL_WEB, 0, 0, neval);
	c0 = mean_nll(m, ec, neval);
	w0 = mean_nll(m, ew, neval);
	printf("unedited: code NLL %.4f  web NLL %.4f\n", c0, w0);
	if (argc == 5) {
		int l = atoi(argv[2]);
		double a = atof(argv[3]);

		if (l < 0 || l >= nb)
			return 2;
		add_edit(m, l, a, code);
		printf("block %d alpha %.2f: code NLL %.4f  web NLL %.4f\n", l, a,
		    mean_nll(m, ec, neval), mean_nll(m, ew, neval));
		if (lm_save(m, argv[4]) != 0) {
			fprintf(stderr, "lm_steer: cannot save %s\n", argv[4]);
			return 1;
		}
		printf("saved %s\n", argv[4]);
		lm_free(&m);
		return 0;
	}
	for (i = 0; i < (int)(sizeof(layers) / sizeof(layers[0])); i++)
		for (j = 0; j < (int)(sizeof(alphas) / sizeof(alphas[0])); j++) {
			double c1;
			double w1;

			if (layers[i] >= nb)
				continue;
			vec *b2 = m->tr->blocks[layers[i]].ffn->b2;
			ann_real keep[LM_D_MODEL];

			memcpy(keep, b2->data, sizeof(keep));
			add_edit(m, layers[i], alphas[j], code);
			c1 = mean_nll(m, ec, neval);
			w1 = mean_nll(m, ew, neval);
			memcpy(b2->data, keep, sizeof(keep));
			printf("block %2d alpha %.2f: code NLL %.4f (%+.4f)  web NLL %.4f (%+.4f)\n",
			    layers[i], alphas[j], c1, c1 - c0, w1, w1 - w0);
			fflush(stdout);
		}
	lm_free(&m);
	return 0;
}
