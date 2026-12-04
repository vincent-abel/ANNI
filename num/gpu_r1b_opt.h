/*
** run1b seam: BF16 master weights and Muon kernels (worker 05, R1B5/R1B6).
** Included at the end of gpu.h (C linkage). Declarations only.
*/
#ifndef GPU_R1B_OPT_H__
#define GPU_R1B_OPT_H__

#include <stddef.h>

/*
** Host and device share the rounding helpers below, so the CPU reference
** (lm_adam.c) and the kernels (gpu_r1b_opt.cuh) round the same way.
*/
#ifdef __CUDACC__
#define R1B_HD	__host__ __device__
#else
#define R1B_HD
#endif

/*
** Counter-based hash of (seed, step, flat index): the random bits of one
** stochastic rounding. No RNG state, so a step is reproducible from its
** step number and the graph-free kernels need nothing but these three.
*/
static R1B_HD inline unsigned r1b_sr_hash(unsigned seed, unsigned t,
	unsigned idx)
{
	unsigned x;

	x = idx * 0x9E3779B1u ^ t * 0x85EBCA77u ^ seed * 0xC2B2AE3Du;
	x ^= x >> 16;
	x *= 0x7FEB352Du;
	x ^= x >> 15;
	x *= 0x846CA68Bu;
	x ^= x >> 16;
	return x;
}

/*
** x rounded to BF16 stochastically: add 16 random bits below the BF16
** mantissa, then truncate. A value a fraction f of the way to the next BF16
** rounds up with probability f, so the rounded update is unbiased and small
** updates (lr * step << ulp) still move the weight on average.
** Inf/NaN pass through. The result is an FP32 holding a BF16 value.
*/
static R1B_HD inline float r1b_bf16_sr(float x, unsigned r)
{
	union { float f; unsigned u; } b;

	b.f = x;
	if ((b.u & 0x7F800000u) == 0x7F800000u)
		return x;
	b.u += r & 0xFFFFu;
	b.u &= 0xFFFF0000u;
	return b.f;
}

/* x rounded to BF16 to nearest even (what __float2bfloat16 does). */
static R1B_HD inline float r1b_bf16_rne(float x)
{
	union { float f; unsigned u; } b;

	b.f = x;
	if ((b.u & 0x7F800000u) == 0x7F800000u)
		return x;
	b.u += 0x7FFFu + ((b.u >> 16) & 1u);
	b.u &= 0xFFFF0000u;
	return b.f;
}

/* Muon: quintic Newton-Schulz coefficients and iteration count. */
#define R1B_NS_A	3.4445f
#define R1B_NS_B	(-4.7750f)
#define R1B_NS_C	2.0315f
#define R1B_NS_STEPS	5
#define R1B_NS_EPS	1e-7f

/*
** AdamW over d_p[0..n) with stochastic rounding of the new weight to BF16
** (BF16 master weights): the update is computed in FP32, rounded with
** r1b_sr_hash(seed, t, base + i), and written to d_p_bf16 and to d_p (an
** FP32 mirror holding the same BF16 value, for FP32 consumers). Same moment
** math and decay as gpu_adam_step_dev_bf16; zeroes d_g. -1 on failure.
*/
int	gpu_r1b_adam_step_sr(ann_real *d_p, void *d_p_bf16, ann_real *d_g,
	    ann_real *d_m, ann_real *d_v, int n, double lr, double beta1,
	    double beta2, double eps, int t, double grad_scale, unsigned seed,
	    int base);
/* Device workspace bytes for gpu_r1b_muon_step on matrices of at most
** max_rc elements whose smaller side is at most max_s. */
size_t	gpu_r1b_muon_ws_bytes(int max_rc, int max_s);
/*
** One Muon step on a rows x cols weight (row-major): M = mu M + g,
** U = g + mu M (Nesterov), O = NewtonSchulz5(U / |U|_F) in BF16 GEMMs,
** W -= lr (0.2 sqrt(max(rows, cols)) O + wd W) with wd from
** gpu_adam_set_weight_decay. g = grad_scale * d_g; d_g is zeroed. With
** bf16_master the new weight is stochastically rounded (index base + k).
** Writes the BF16 twin d_w_bf16. No host sync. -1 on failure.
*/
int	gpu_r1b_muon_step(ann_real *d_w, void *d_w_bf16, ann_real *d_g,
	    ann_real *d_m, int rows, int cols, double lr, double mu,
	    double grad_scale, int bf16_master, unsigned seed, int t, int base,
	    void *ws, int max_rc, int max_s);

#endif
