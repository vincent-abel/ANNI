/* run1b seam: CPU tests of worker sched (included by test_ann.c). */

static int sched_near(double a, double b)
{
	return fabs(a - b) <= 1e-12 * (fabs(b) > 1.0 ? fabs(b) : 1.0);
}

/*
** WSD: warmup W steps of S tokens, constant, then linear decay to lr_min
** over the last F of the budget N. Checked at start, mid-warmup, stable,
** start of decay, mid-decay and end; a schedule from tokens does not see
** the step counter of the process (a resume lands on the same lr).
*/
static void test_r1b_sched_wsd(void)
{
	const double base = 3e-4;
	const double lmin = 3e-5;
	const long S = 1000;	/* tokens per step */
	const long N = 1000000;	/* budget */
	const double F = 0.2;
	double start;
	long t;

	lm_train_set_lr_schedule(10, 0, "wsd");
	lm_train_set_lr_sched_from(0);
	lm_train_set_step_tokens(S);
	lm_train_set_token_budget(N);
	lm_train_set_wsd(F, lmin);
	assert(lm_train_sched_wsd());
	/* Warmup: (step + 1) / W with step = tokens / S. */
	assert(sched_near(lm_train_tokens_lr(base, 0), base * 1.0 / 10.0));
	assert(sched_near(lm_train_tokens_lr(base, 4 * S), base * 5.0 / 10.0));
	assert(sched_near(lm_train_tokens_lr(base, 9 * S), base));
	/* Stable. */
	assert(sched_near(lm_train_tokens_lr(base, 10 * S), base));
	assert(sched_near(lm_train_tokens_lr(base, N / 2), base));
	/* Decay from (1 - F) N to N. */
	start = (double)N * (1.0 - F);
	assert(sched_near(lm_train_tokens_lr(base, (long)start), base));
	t = (long)start + (long)(F * (double)N / 2.0);
	assert(sched_near(lm_train_tokens_lr(base, t),
	    lmin + (base - lmin) * 0.5));
	assert(sched_near(lm_train_tokens_lr(base, N), lmin));
	assert(sched_near(lm_train_tokens_lr(base, 2 * N), lmin));
	/* Monotone through the decay. */
	assert(lm_train_tokens_lr(base, t + S) < lm_train_tokens_lr(base, t));

	/*
	** Resume continuity: a process restarted at Adam step 7 (or with a
	** step offset) gets the lr of the same tokens.
	*/
	{
		double a = lm_train_tokens_lr(base, t);

		lm_train_set_lr_sched_from(123);
		assert(lm_train_tokens_lr(base, t) == a);
		lm_train_set_lr_sched_from(0);
	}

	/* Default decay fraction 0.15, lr_min 0. */
	lm_train_set_wsd(-1.0, 0.0);
	assert(sched_near(lm_train_tokens_lr(base, (long)(0.85 * N)), base));
	assert(sched_near(lm_train_tokens_lr(base, N), 0.0));

	/* Restore: no schedule, no budget. */
	lm_train_set_lr_schedule(0, 0, "none");
	lm_train_set_token_budget(0);
	lm_train_set_wsd(0.15, 0.0);
	lm_train_set_step_tokens(1);
	assert(!lm_train_sched_wsd());
}

/*
** The corpus loop stops at the token budget with a checkpoint and does not
** flag the run as stopped on request; the lr follows the tokens.
*/
typedef struct	sched_probe {
	double	base_lr;
	int	steps;
	int	saves;
	int	saw_decay;
} sched_probe;

static void sched_probe_cb(const train_progress *p, void *ud)
{
	sched_probe *sp = (sched_probe *)ud;

	if (p->event == TRAIN_EV_STEP) {
		long at0 = (long)sp->steps * 16L;
		double want = lm_train_tokens_lr(sp->base_lr, at0);

		assert(sched_near(p->lr, want));
		if (p->lr < sp->base_lr)
			sp->saw_decay = 1;
		sp->steps++;
	} else if (p->event == TRAIN_EV_SAVE) {
		sp->saves++;
	}
}

static void test_r1b_sched_budget_stop(void)
{
	text_dataset *ds;
	lm *m;
	lm_adam *opt;
	lm *back;
	lm_adam *bopt;
	sched_probe sp;
	int ep;
	int step;
	int nw;
	long budget;

	ds = text_dataset_load("data/toy_micro.txt", 8);
	assert(ds);
	text_dataset_set_stride(ds, 8);
	nw = text_dataset_n_windows(ds);
	assert(nw >= 4);
	srand(5);
	m = lm_create();
	opt = lm_adam_create(m);
	assert(m && opt);
	/* Half of the first epoch, in steps of 2 windows. */
	budget = (long)(nw / 2 / 2 * 2) * 8;
	lm_train_set_token_budget(budget);
	lm_train_set_wsd(0.5, 1e-4);
	lm_train_set_lr_schedule(1, 0, "wsd");
	memset(&sp, 0, sizeof(sp));
	sp.base_lr = 1e-3;
	lm_train_set_progress(sched_probe_cb, &sp);
	assert(lm_train_corpus(m, ds, opt, 3, 2, 1e-3, 0,
	    "objects/test_r1b_budget.bin", 0, 0, 0) >= 0.0);
	assert(lm_train_budget_reached());
	assert(!lm_train_stopped());
	assert(opt->t == (int)(budget / 16));
	assert(sp.steps == opt->t && sp.saw_decay && sp.saves == 1);
	back = lm_load_checkpoint("objects/test_r1b_budget.bin", &bopt, &ep,
	    &step);
	assert(back && bopt);
	assert(ep == 0 && (long)step * 8 == budget);
	assert(bopt->t == opt->t);
	lm_free(&back);
	lm_adam_free(&bopt);

	/* Exact epoch-boundary budget: flags budget_reached and saves once. */
	budget = (long)nw * 8;
	lm_train_set_token_budget(budget);
	memset(&sp, 0, sizeof(sp));
	sp.base_lr = 1e-3;
	assert(lm_train_corpus(m, ds, opt, 2, 2, 1e-3, 0,
	    "objects/test_r1b_budget.bin", 0, 0, 0) >= 0.0);
	assert(lm_train_budget_reached());
	assert(!lm_train_stopped());
	assert(sp.saves == 1);
	back = lm_load_checkpoint("objects/test_r1b_budget.bin", &bopt, &ep,
	    &step);
	assert(back && bopt && ep == 1 && step == 0);
	lm_free(&back);
	lm_adam_free(&bopt);

	lm_train_set_progress(NULL, NULL);
	lm_train_set_token_budget(0);
	lm_train_set_wsd(0.15, 0.0);
	lm_train_set_lr_schedule(0, 0, "none");
	lm_train_set_step_tokens(1);
	remove("objects/test_r1b_budget.bin");
	lm_adam_free(&opt);
	lm_free(&m);
	text_dataset_free(&ds);
}

static char *sched_slurp(const char *path)
{
	FILE *fp;
	char *buf;
	long n;

	fp = fopen(path, "rb");
	assert(fp);
	assert(fseek(fp, 0, SEEK_END) == 0);
	n = ftell(fp);
	assert(n > 0);
	assert(fseek(fp, 0, SEEK_SET) == 0);
	buf = malloc((size_t)n + 1);
	assert(buf && fread(buf, 1, (size_t)n, fp) == (size_t)n);
	buf[n] = '\0';
	fclose(fp);
	return buf;
}

static int sched_count(const char *s, const char *key)
{
	int c;

	c = 0;
	while ((s = strstr(s, key)) != NULL) {
		c++;
		s += strlen(key);
	}
	return c;
}

/* The manifest names the command line, escapes it, keeps earlier starts. */
static void test_r1b_sched_manifest(void)
{
	static char *args[] = { "anni", "lm", "train", "--data",
	    "a \"b\".txt", "--token-budget", "1000" };
	lm_run_manifest mf;
	const char *ck = "objects/test_r1b_manifest.bin";
	const char *path = "objects/test_r1b_manifest.bin.manifest.json";
	char *s;

	remove(path);
	memset(&mf, 0, sizeof(mf));
	mf.argc = 7;
	mf.argv = args;
	mf.data = "data/toy_micro.txt";
	mf.vocab_size = 260;
	mf.window = 8;
	mf.batch = 2;
	mf.lr = 1e-3;
	mf.beta1 = 0.9;
	mf.beta2 = 0.95;
	mf.eps = 1e-8;
	lm_train_set_token_budget(1000);
	lm_train_set_tokens_per_step(64);
	assert(lm_train_write_manifest(ck, &mf) == 0);
	s = sched_slurp(path);
	assert(strstr(s, "\"command\": \"anni lm train --data a \\\"b\\\".txt "
	    "--token-budget 1000\""));
	assert(strstr(s, "\"git_commit\": \""));
	assert(strstr(s, "\"token_budget\": 1000"));
	assert(strstr(s, "\"d_model\": "));
	assert(strstr(s, "\"grad_accum\": 4"));
	assert(strstr(s, "\"rope_theta\": "));
	assert(strstr(s, "\"z_loss\": "));
	assert(strstr(s, "\"beta2\": 0.95"));
	assert(strstr(s, "\"bytes\": "));
	assert(strstr(s, "\"resume\": null"));
	assert(sched_count(s, "\"started_at\"") == 2);	/* top + one start */
	free(s);
	/* A resume appends a start and keeps the first. */
	mf.resume = ck;
	mf.prev_epoch = 1;
	mf.prev_step = 3;
	mf.adam_t = 17;
	assert(lm_train_write_manifest(ck, &mf) == 0);
	s = sched_slurp(path);
	assert(sched_count(s, "\"started_at\"") == 3);
	assert(strstr(s, "\"adam_t\": 17"));
	assert(strstr(s, "\"adam_t\": 0"));
	free(s);
	assert(lm_train_write_manifest(ck, &mf) == 0);
	s = sched_slurp(path);
	assert(sched_count(s, "\"started_at\"") == 4);
	free(s);
	lm_train_set_token_budget(0);
	lm_train_set_tokens_per_step(0);
	remove(path);
}

/* lm eval on a saved model: same NLL as lm_nll_windows on the same windows. */
static void test_r1b_sched_eval(void)
{
	const char *mp = "objects/test_r1b_eval.bin";
	const char *ip = "objects/test_r1b_eval_ids.bin";
	const char *jp = "objects/test_r1b_eval.json";
	const char *files[2];
	lm_eval_result res[2];
	text_dataset *ds;
	lm *m;
	lm *back;
	FILE *fp;
	int vals[200];
	double want;
	char *s;
	int i;

	srand(9);
	m = lm_create();
	assert(m && lm_save(m, mp) == 0);
	for (i = 0; i < 200; i++)
		vals[i] = VOCAB_SPECIALS + 'a' + (i * 7) % 26;
	fp = fopen(ip, "wb");
	assert(fp && fwrite(vals, sizeof(int), 200, fp) == 200);
	fclose(fp);
	remove(jp);
	files[0] = ip;
	files[1] = ip;
	assert(lm_eval_run(mp, files, 2, 8, 5, jp, res) == 0);
	back = lm_load_any(mp);
	ds = text_dataset_load_tok(ip, 8, NULL);
	assert(back && ds);
	text_dataset_set_stride(ds, 8);
	want = lm_nll_windows(back, ds, 5);
	assert(want > 0.0);
	assert(fabs(res[0].nll - want) < 1e-9);
	assert(fabs(res[1].nll - res[0].nll) < 1e-12);
	/* Same model before the save, within the weight storage precision. */
	assert(fabs(lm_nll_windows(m, ds, 5) - want) < 1e-4);
	assert(res[0].windows == 5 && res[0].file_windows == 25);
	assert(res[0].se > 0.0);
	assert(fabs(res[0].ppl - exp(res[0].nll)) < 1e-9);
	/* Byte vocabulary: one byte per token. */
	assert(fabs(res[0].bytes_per_token - 1.0) < 1e-12);
	assert(fabs(res[0].bpb - res[0].nll / log(2.0)) < 1e-9);
	s = sched_slurp(jp);
	assert(strstr(s, "\"nll\": "));
	assert(strstr(s, "\"bits_per_byte\": "));
	assert(sched_count(s, "\"path\": ") == 2);
	free(s);
	text_dataset_free(&ds);
	lm_free(&back);
	lm_free(&m);

	/* Byte-vocab specials (< VOCAB_SPECIALS) contribute 0 bytes. */
	for (i = 0; i < 200; i++)
		vals[i] = (i % 8 == 1) ? VOCAB_BOS : VOCAB_SPECIALS + 'a';
	fp = fopen(ip, "wb");
	assert(fp && fwrite(vals, sizeof(int), 200, fp) == 200);
	fclose(fp);
	files[0] = ip;
	assert(lm_eval_run(mp, files, 1, 8, 5, NULL, res) == 0);
	assert(fabs(res[0].bytes_per_token - 6.0 / 7.0) < 1e-12);

	/* LMCA + BPE model and a missing first file: valid JSON, bpt > 1. */
	{
		const char *sample = "the quick brown fox jumps over the lazy dog "
		    "the quick brown fox jumps over the lazy dog "
		    "the quick brown fox jumps over the lazy dog ";
		lm_arch prev = lm_arch_cur;
		lm_arch mod;
		bpe *tok;
		lm *mb;
		int bid[64];
		int nb;

		lm_arch_modern(&mod);
		lm_arch_force(&mod);
		tok = bpe_train_text(sample, strlen(sample), 280);
		assert(tok);
		nb = bpe_encode_n(tok, sample, strlen(sample), bid, 64);
		assert(nb >= 16);
		mb = lm_create_bpe(tok);
		assert(mb && lm_save(mb, mp) == 0);
		fp = fopen(ip, "wb");
		assert(fp && fwrite(bid, sizeof(int), (size_t)nb, fp) == (size_t)nb);
		fclose(fp);
		remove(jp);
		files[0] = "objects/test_r1b_eval_missing.bin";
		files[1] = ip;
		assert(lm_eval_run(mp, files, 2, 8, 2, jp, res) == -1);
		assert(res[1].nll > 0.0);
		assert(res[1].bytes_per_token > 1.0);
		s = sched_slurp(jp);
		assert(strstr(s, "\"files\": [{\"path\": ") != NULL);
		assert(strstr(s, "\"files\": [,") == NULL);
		free(s);
		lm_free(&mb);
		lm_arch_force(&prev);
	}
	remove(mp);
	remove(ip);
	remove(jp);
}

static void test_r1b_sched(void)
{
	test_r1b_sched_wsd();
	test_r1b_sched_budget_stop();
	test_r1b_sched_manifest();
	test_r1b_sched_eval();
}
