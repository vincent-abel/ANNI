/*
** run1b seam: GPU tests of worker fa (included by test_gpu.c).
**
** FA2 attention at head size 128 (the 1B run: 12 heads of 128). The test
** build's model has d_head 16, so the kernels are driven directly through
** gpu_fa2_selftest (gpu_cuda.cu) on random BF16-representable q, k, v, dO
** and compared with a double-precision causal attention on the host. The
** same check at d_head 64 (the shape the FA2 kernels already served) sets
** the BF16 error scale: d 128 must stay within a fixed bound of it.
** Note: test_gpu.c defines B and T as macros; names here avoid them.
*/
#include <time.h>

int	gpu_fa2_selftest(int nb, int nt, int nh, int dh, const float *q,
		const float *k, const float *v, const float *dO, float *o,
		float *lse, float *dq, float *dk, float *dv, int fused,
		int iters, double *ms);

/* Round to the nearest BF16 (ties to even), as the device conversions do. */
static float r1b_fa_bf16(float x)
{
	unsigned int u;

	memcpy(&u, &x, sizeof(u));
	u += 0x7fffu + ((u >> 16) & 1u);
	u &= 0xffff0000u;
	memcpy(&x, &u, sizeof(x));
	return x;
}

static float r1b_fa_rand(unsigned *s)
{
	*s = *s * 1664525u + 1013904223u;
	return (float)((*s >> 8) & 0xffffff) / 8388608.0f - 1.0f;
}

/*
** Host reference in double, model layout [b][t][h*dh]: O, lse, then the
** backward with D_i = <dO_i, O_i>, dS = P (dP - D), dQ = scale dS K,
** dK = scale dS^T Q, dV = P^T dO.
*/
static void r1b_fa_ref(int nb, int nt, int nh, int dh, const float *q,
	const float *k, const float *v, const float *dO, double *o, double *lse,
	double *dq, double *dk, double *dv)
{
	const int d = nh * dh;
	const double scale = 1.0 / sqrt((double)dh);
	double *p = (double *)malloc((size_t)nt * sizeof(double));
	int b, h, i, j, c;

	assert(p);
	memset(dq, 0, (size_t)nb * nt * d * sizeof(double));
	memset(dk, 0, (size_t)nb * nt * d * sizeof(double));
	memset(dv, 0, (size_t)nb * nt * d * sizeof(double));
	for (b = 0; b < nb; b++)
		for (h = 0; h < nh; h++)
			for (i = 0; i < nt; i++) {
				const size_t ri = ((size_t)b * nt + i) * d + (size_t)h * dh;
				double m = -1e300, l = 0.0, di = 0.0;

				for (j = 0; j <= i; j++) {
					const size_t rj = ((size_t)b * nt + j) * d + (size_t)h * dh;
					double s = 0.0;

					for (c = 0; c < dh; c++)
						s += (double)q[ri + c] * k[rj + c];
					p[j] = s * scale;
					if (p[j] > m)
						m = p[j];
				}
				for (j = 0; j <= i; j++) {
					p[j] = exp(p[j] - m);
					l += p[j];
				}
				for (c = 0; c < dh; c++)
					o[ri + c] = 0.0;
				for (j = 0; j <= i; j++) {
					const size_t rj = ((size_t)b * nt + j) * d + (size_t)h * dh;

					p[j] /= l;
					for (c = 0; c < dh; c++)
						o[ri + c] += p[j] * v[rj + c];
				}
				lse[((size_t)b * nh + h) * nt + i] = m + log(l);
				for (c = 0; c < dh; c++)
					di += (double)dO[ri + c] * o[ri + c];
				for (j = 0; j <= i; j++) {
					const size_t rj = ((size_t)b * nt + j) * d + (size_t)h * dh;
					double dp = 0.0, ds;

					for (c = 0; c < dh; c++) {
						dp += (double)dO[ri + c] * v[rj + c];
						dv[rj + c] += p[j] * dO[ri + c];
					}
					ds = p[j] * (dp - di) * scale;
					for (c = 0; c < dh; c++) {
						dq[ri + c] += ds * k[rj + c];
						dk[rj + c] += ds * q[ri + c];
					}
				}
			}
	free(p);
}

/* max |got - ref| / max |ref|. */
static double r1b_fa_err(const float *got, const double *ref, size_t n)
{
	double md = 0.0, mr = 0.0;
	size_t i;

	for (i = 0; i < n; i++) {
		const double e = fabs((double)got[i] - ref[i]);

		if (e > md)
			md = e;
		if (fabs(ref[i]) > mr)
			mr = fabs(ref[i]);
	}
	return mr > 0.0 ? md / mr : md;
}

/*
** One shape: errors of O, lse (absolute), dQ, dK, dV (relative to the
** largest reference value) for both D_i variants, worst of the two in err[].
*/
static void r1b_fa_check(int nb, int nt, int nh, int dh, double *err)
{
	const size_t n = (size_t)nb * nt * nh * dh;
	const size_t nr = (size_t)nb * nh * nt;
	float *in = (float *)malloc(4 * n * sizeof(float));
	float *out = (float *)malloc((4 * n + nr) * sizeof(float));
	double *ref = (double *)malloc((4 * n + nr) * sizeof(double));
	unsigned seed = 0x5eed1u + (unsigned)dh;
	size_t i;
	int fused, j;

	assert(in && out && ref);
	/* q, k at 2x amplitude: peakier softmax rows than uniform attention. */
	for (i = 0; i < 4 * n; i++)
		in[i] = r1b_fa_bf16(r1b_fa_rand(&seed) * (i < 2 * n ? 2.0f : 1.0f));
	r1b_fa_ref(nb, nt, nh, dh, in, in + n, in + 2 * n, in + 3 * n, ref,
	    ref + 4 * n, ref + n, ref + 2 * n, ref + 3 * n);
	for (j = 0; j < 5; j++)
		err[j] = 0.0;
	/* 0 = separate D_i, 1 = fused D_i, 2 = merged 3*D QKV + skip32 dK/dV. */
	for (fused = 0; fused < 3; fused++) {
		double e[5];

		assert(gpu_fa2_selftest(nb, nt, nh, dh, in, in + n, in + 2 * n,
		    in + 3 * n, out, out + 4 * n, out + n, out + 2 * n,
		    out + 3 * n, fused, 0, NULL) == 0);
		e[0] = r1b_fa_err(out, ref, n);
		e[1] = 0.0;
		for (i = 0; i < nr; i++) {
			const double d = fabs((double)out[4 * n + i] - ref[4 * n + i]);

			if (d > e[1])
				e[1] = d;
		}
		e[2] = r1b_fa_err(out + n, ref + n, n);
		e[3] = r1b_fa_err(out + 2 * n, ref + 2 * n, n);
		e[4] = r1b_fa_err(out + 3 * n, ref + 3 * n, n);
		for (j = 0; j < 5; j++)
			if (e[j] > err[j])
				err[j] = e[j];
	}
	printf("  FA2 d=%d (B=%d T=%d H=%d): O %.2e lse %.2e dQ %.2e dK %.2e dV %.2e\n",
	    dh, nb, nt, nh, err[0], err[1], err[2], err[3], err[4]);
	free(in);
	free(out);
	free(ref);
}

/* Forward and backward ms per call of the FA2 kernels at one shape. */
static void r1b_fa_time(int nb, int nt, int nh, int dh, double *ms)
{
	const size_t n = (size_t)nb * nt * nh * dh;
	const size_t nr = (size_t)nb * nh * nt;
	float *in = (float *)malloc(4 * n * sizeof(float));
	float *out = (float *)malloc((4 * n + nr) * sizeof(float));
	unsigned seed = 77u;
	size_t i;

	assert(in && out);
	for (i = 0; i < 4 * n; i++)
		in[i] = r1b_fa_rand(&seed);
	assert(gpu_fa2_selftest(nb, nt, nh, dh, in, in + n, in + 2 * n,
	    in + 3 * n, out, out + 4 * n, out + n, out + 2 * n, out + 3 * n, 1,
	    20, ms) == 0);
	free(in);
	free(out);
}

/*
** Forward + backward of the TC (non-flash) attention path, ms per call:
** BF16 GemmEx with an explicit (B*H*T) x T score buffer; it takes T <= 256
** only. -1 when it refuses the shape.
*/
static double r1b_fa_time_tc(int nb, int nt, int nh, int dh)
{
	const int rows = nb * nt, d = nh * dh;
	mat *q = mat_create(rows, d), *k = mat_create(rows, d), *v = mat_create(rows, d);
	mat *c = mat_create(rows, d), *dc = mat_create(rows, d);
	mat *dq = mat_create(rows, d), *dk = mat_create(rows, d), *dv = mat_create(rows, d);
	mat *w = mat_create(nb * nh * nt, nt);
	unsigned seed = 99u;
	double ms = -1.0;
	struct timespec t0, t1;
	int i, it;

	assert(q && k && v && c && dc && dq && dk && dv && w);
	for (i = 0; i < rows * d; i++) {
		q->data[i] = r1b_fa_rand(&seed);
		k->data[i] = r1b_fa_rand(&seed);
		v->data[i] = r1b_fa_rand(&seed);
		dc->data[i] = r1b_fa_rand(&seed);
	}
	assert(mat_sync_device(q) == 0 && mat_sync_device(k) == 0
	    && mat_sync_device(v) == 0 && mat_sync_device(dc) == 0);
	gpu_set_compute_prec(GPU_PREC_BF16);
	gpu_set_sync_mode(GPU_SYNC_BATCH);
	for (it = 0; it <= 20; it++) {
		if (it == 1) {
			gpu_device_sync();
			clock_gettime(CLOCK_MONOTONIC, &t0);
		}
		if (gpu_attn_tc_fwd(c, w, q, k, v, nb, nt, nh, dh) != 0
		    || gpu_attn_tc_bwd(dq, dk, dv, dc, w, q, k, v, nb, nt, nh, dh) != 0)
			break;
	}
	if (it > 20) {
		gpu_device_sync();
		clock_gettime(CLOCK_MONOTONIC, &t1);
		ms = ((double)(t1.tv_sec - t0.tv_sec) * 1e3
		    + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6) / 20.0;
	}
	gpu_set_sync_mode(GPU_SYNC_EAGER);
	mat_free(&q);
	mat_free(&k);
	mat_free(&v);
	mat_free(&c);
	mat_free(&dc);
	mat_free(&dq);
	mat_free(&dk);
	mat_free(&dv);
	mat_free(&w);
	return ms;
}

static void test_r1b_fa_gpu(void)
{
	double e64[5], e128[5], ms[2], ms64[2], tc;
	int j;

	printf("FA2 attention at d_head 128 vs double host reference\n");
	/* The production gate: BF16 mode, T % 64 == 0. */
	gpu_set_compute_prec(GPU_PREC_BF16);
	assert(gpu_attn_fa_usable(256, 128) == 1);
	assert(gpu_attn_fa_usable(256, 96) == 0);
	r1b_fa_check(2, 256, 2, 64, e64);
	r1b_fa_check(2, 256, 2, 128, e128);
	/* lse: absolute (FP32 log-sum-exp of BF16 inputs). */
	assert(e64[1] < 1e-3 && e128[1] < 1e-3);
	/* O, dQ, dK, dV: BF16 operand error, relative to the largest value. */
	for (j = 0; j < 5; j++) {
		if (j == 1)
			continue;
		assert(e64[j] < 2e-2);
		assert(e128[j] < 2e-2);
		assert(e128[j] < 2.0 * e64[j] + 2e-3);
	}
	/* A causal tail across several key tiles: T = 192, odd number of query tiles of 64. */
	r1b_fa_check(1, 192, 3, 128, e128);
	for (j = 0; j < 5; j++)
		assert(e128[j] < 2e-2);
	/* Long context (T=512, 8 key tiles): exercises reversed kt schedule and separate dvec. */
	r1b_fa_check(1, 512, 2, 128, e128);
	assert(e128[1] < 1e-3);
	for (j = 0; j < 5; j++)
		if (j != 1)
			assert(e128[j] < 2e-2);
	/* Timings (informational): the 1B shape, and d 64 with the same D. */
	r1b_fa_time(1, 1024, 12, 128, ms);
	r1b_fa_time(1, 1024, 24, 64, ms64);
	printf("  FA2 B=1 T=1024 H=12 d=128: fwd %.3f ms, bwd %.3f ms; H=24 d=64: fwd %.3f ms, bwd %.3f ms\n",
	    ms[0], ms[1], ms64[0], ms64[1]);
	r1b_fa_time(1, 256, 12, 128, ms);
	tc = r1b_fa_time_tc(1, 256, 12, 128);
	printf("  B=1 T=256 H=12 d=128 fwd+bwd: FA2 %.3f ms, TC (non-flash) %.3f ms\n",
	    ms[0] + ms[1], tc);
}
