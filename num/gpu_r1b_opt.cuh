/*
** run1b seam: BF16 master weights and Muon kernels (worker 05, R1B5/R1B6), CUDA side.
** Included at the end of gpu_cuda.cu. gpu.h (and so gpu_r1b_opt.h) is included
** there inside extern "C"; define the functions it declares with extern "C".
**
** The CPU reference of every kernel here is in lang/lm_adam.c; the step
** order (momentum, Frobenius scale, five quintic iterations, update) is the
** same on both sides so tests/r1b_opt_gpu.inc can compare them.
*/

/*
** AdamW with the new weight stochastically rounded to BF16. The moment math
** is adam_bf16_elem's (the legacy fused kernel's), so a BF16-master run only
** differs from the legacy one by the rounding of the stored weight.
*/
__global__ static void r1b_adam_sr_kernel(ann_real *param,
	unsigned short *param_bf16, ann_real *grad, ann_real *m, ann_real *v,
	int n, ann_real lr, ann_real beta1, ann_real beta2, ann_real eps,
	ann_real bc1, ann_real bc2, ann_real gscale, ann_real wd, unsigned seed,
	unsigned t, int base)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	ann_real g;
	ann_real mm;
	ann_real vv;
	ann_real p;

	if (i >= n)
		return;
	g = grad[i];
	mm = m[i];
	vv = v[i];
	p = param ? param[i] : __bfloat162float(((__nv_bfloat16 *)param_bf16)[i]);
	p = adam_bf16_elem(p, &g, &mm, &vv, lr, beta1, beta2, eps, bc1, bc2,
	    gscale, wd);
	p = r1b_bf16_sr(p, r1b_sr_hash(seed, t, (unsigned)(base + i)));
	m[i] = mm;
	v[i] = vv;
	if (param)
		param[i] = p;
	/*
	** p holds a BF16 value: its top half is the BF16 twin, exactly. A NaN
	** whose payload is only in the low half would truncate to Inf.
	*/
	param_bf16[i] = isnan(p) ? (unsigned short)0x7FC0
	    : (unsigned short)(__float_as_uint(p) >> 16);
	grad[i] = g;
}

extern "C" int gpu_r1b_adam_step_sr(ann_real *d_p, void *d_p_bf16,
	ann_real *d_g, ann_real *d_m, ann_real *d_v, int n, double lr,
	double beta1, double beta2, double eps, int t, double grad_scale,
	unsigned seed, int base)
{
	OpScope _op(OP_ADAM);
	double bc1;
	double bc2;

	if (!d_p_bf16 || !d_g || !d_m || !d_v || n <= 0 || lr <= 0.0
	    || t < 1 || !gpu_available())
		return -1;
	bc1 = 1.0 - pow(beta1, (double)t);
	bc2 = 1.0 - pow(beta2, (double)t);
	if (bc1 <= 0.0 || bc2 <= 0.0)
		return -1;
#if CUDART_VERSION >= 12000 && defined(ANN_CUBLAS)
	if (g_fp8_fwd || g_fp8_dgrad)
		fp8_wt_invalidate(NULL);
#endif
	r1b_adam_sr_kernel<<<(n + 255) / 256, 256, 0, g_st>>>(d_p,
	    (unsigned short *)d_p_bf16, d_g, d_m, d_v, n, lr, beta1, beta2, eps,
	    bc1, bc2, (ann_real)grad_scale, g_adam_wd, seed, (unsigned)t, base);
	return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

/* Blocks of the momentum kernel: also the number of Frobenius partials. */
#define R1B_MUON_NB	256

static size_t r1b_align256(size_t x)
{
	return (x + 255) & ~(size_t)255;
}

extern "C" size_t gpu_r1b_muon_ws_bytes(int max_rc, int max_s)
{
	size_t rc = max_rc > 0 ? (size_t)max_rc : 0;
	size_t ss = max_s > 0 ? (size_t)max_s * (size_t)max_s : 0;

	if (!rc || !ss)
		return 0;
	return r1b_align256(rc * 4) + r1b_align256(rc * 2)
	    + r1b_align256(ss * 4) + r1b_align256(ss * 2)
	    + r1b_align256(R1B_MUON_NB * sizeof(double)) + r1b_align256(4);
}

/*
** M = mu M + g, U = g + mu M, written to xf (transposed when tr, so the
** Newton-Schulz matrix always has rows <= cols), and per-block sums of U^2
** in fixed order: the Frobenius norm is the same bits every run.
*/
__global__ static void r1b_muon_mom_kernel(const ann_real *g, void *m_buf,
	int m_bf16, int rows, int cols, int tr, float mu, float gscale,
	float *xf, double *part)
{
	__shared__ double s[256];
	int n = rows * cols;
	int k;
	int h;
	double acc = 0.0;

	for (k = blockIdx.x * blockDim.x + threadIdx.x; k < n;
	    k += gridDim.x * blockDim.x) {
		float gg = g[k] * gscale;
		float m_old = m_bf16
		    ? __bfloat162float(((__nv_bfloat16 *)m_buf)[k])
		    : ((ann_real *)m_buf)[k];
		float mm = mu * m_old + gg;
		float u = gg + mu * mm;

		if (m_bf16)
			((__nv_bfloat16 *)m_buf)[k] = __float2bfloat16(mm);
		else
			((ann_real *)m_buf)[k] = mm;
		xf[tr ? (k % cols) * rows + k / cols : k] = u;
		acc += (double)u * (double)u;
	}
	s[threadIdx.x] = acc;
	__syncthreads();
	for (h = blockDim.x >> 1; h > 0; h >>= 1) {
		if ((int)threadIdx.x < h)
			s[threadIdx.x] += s[threadIdx.x + h];
		__syncthreads();
	}
	if (threadIdx.x == 0)
		part[blockIdx.x] = s[0];
}

/* scale = 1 / (|U|_F + eps) from the partials; stays on the device. */
__global__ static void r1b_muon_norm_kernel(const double *part, int np,
	float *scale)
{
	__shared__ double s[256];
	int k;
	int h;
	double acc = 0.0;

	for (k = threadIdx.x; k < np; k += blockDim.x)
		acc += part[k];
	s[threadIdx.x] = acc;
	__syncthreads();
	for (h = blockDim.x >> 1; h > 0; h >>= 1) {
		if ((int)threadIdx.x < h)
			s[threadIdx.x] += s[threadIdx.x + h];
		__syncthreads();
	}
	if (threadIdx.x == 0)
		*scale = 1.0f / ((float)sqrt(s[0]) + R1B_NS_EPS);
}

/* X = U * scale in FP32 (the a X term) and its BF16 copy (the GEMM input). */
__global__ static void r1b_muon_scale_kernel(float *xf, __nv_bfloat16 *xb,
	int n, const float *scale)
{
	int k = blockIdx.x * blockDim.x + threadIdx.x;
	float x;

	if (k >= n)
		return;
	x = xf[k] * *scale;
	xf[k] = x;
	xb[k] = __float2bfloat16(x);
}

__global__ static void r1b_bf16_cvt_kernel(__nv_bfloat16 *dst,
	const float *src, int n)
{
	int k = blockIdx.x * blockDim.x + threadIdx.x;

	if (k < n)
		dst[k] = __float2bfloat16(src[k]);
}

/*
** W = W - lrs O - lrwd W (decoupled decay on the old weight), O read back
** through the transpose when tr. The new weight is rounded to BF16
** stochastically (BF16 master) or kept FP32 with an RNE BF16 twin.
*/
__global__ static void r1b_muon_update_kernel(ann_real *w,
	__nv_bfloat16 *wb, ann_real *g, const float *xf, int rows, int cols,
	int tr, float lrs, float lrwd, int sr, unsigned seed, unsigned t,
	int base)
{
	int n = rows * cols;
	int k;

	for (k = blockIdx.x * blockDim.x + threadIdx.x; k < n;
	    k += gridDim.x * blockDim.x) {
		float o = xf[tr ? (k % cols) * rows + k / cols : k];
		float p = w ? w[k] : __bfloat162float(wb[k]);

		p = p - lrs * o - lrwd * p;
		if (sr)
			p = r1b_bf16_sr(p, r1b_sr_hash(seed, t,
			    (unsigned)(base + k)));
		if (w)
			w[k] = p;
		wb[k] = __float2bfloat16(p);
		g[k] = 0.0f;
	}
}

#ifdef ANN_CUBLAS
/*
** Five quintic Newton-Schulz iterations on X (s x l row-major, s <= l, FP32
** xf with its BF16 copy xb), in place. cuBLAS is column-major: the
** row-major X is the l x s matrix Xc, so
**   A = X X^T          = Xc^T Xc            (s x s)
**   B = b A + c A A                           (A symmetric: layout-free)
**   X = a X + B X     -> Xc = a Xc + Xc B
** GEMM inputs are BF16, accumulation and the a X / b A terms FP32.
*/
static int r1b_newton_schulz(float *xf, __nv_bfloat16 *xb, float *af,
	__nv_bfloat16 *ab, int s, int l)
{
	const float one = 1.0f;
	const float zero = 0.0f;
	const float ca = R1B_NS_A;
	const float cb = R1B_NS_B;
	const float cc = R1B_NS_C;
	int it;
	int nx = s * l;
	int na = s * s;
	int rc = 0;

	pthread_mutex_lock(&g_gemm_mu);
	for (it = 0; it < R1B_NS_STEPS && rc == 0; it++) {
		if (cublas_gemm_ex_bf16(CUBLAS_OP_T, CUBLAS_OP_N, s, s, l, &one,
		    xb, l, xb, l, &zero, af, s) != 0) {
			rc = -1;
			break;
		}
		r1b_bf16_cvt_kernel<<<(na + 255) / 256, 256, 0, g_st>>>(ab, af,
		    na);
		if (cublas_gemm_ex_bf16(CUBLAS_OP_N, CUBLAS_OP_N, s, s, s, &cc,
		    ab, s, ab, s, &cb, af, s) != 0) {
			rc = -1;
			break;
		}
		r1b_bf16_cvt_kernel<<<(na + 255) / 256, 256, 0, g_st>>>(ab, af,
		    na);
		if (cublas_gemm_ex_bf16(CUBLAS_OP_N, CUBLAS_OP_N, l, s, s, &one,
		    xb, l, ab, s, &ca, xf, l) != 0) {
			rc = -1;
			break;
		}
		r1b_bf16_cvt_kernel<<<(nx + 255) / 256, 256, 0, g_st>>>(xb, xf,
		    nx);
	}
	pthread_mutex_unlock(&g_gemm_mu);
	if (rc == 0 && cudaGetLastError() != cudaSuccess)
		rc = -1;
	return rc;
}
#endif

extern "C" int gpu_r1b_muon_step(ann_real *d_w, void *d_w_bf16,
	ann_real *d_g, void *d_m, int rows, int cols, double lr, double mu,
	double grad_scale, int bf16_master, unsigned seed, int t, int base,
	void *ws, int max_rc, int max_s)
{
#ifdef ANN_CUBLAS
	OpScope _op(OP_ADAM);
	char *p = (char *)ws;
	size_t rc_cap = (size_t)max_rc;
	size_t ss_cap = (size_t)max_s * (size_t)max_s;
	float *xf;
	__nv_bfloat16 *xb;
	float *af;
	__nv_bfloat16 *ab;
	double *part;
	float *scale;
	int n = rows * cols;
	int s = rows < cols ? rows : cols;
	int l = rows < cols ? cols : rows;
	int tr = rows > cols;
	int nb;
	float lrs;

	if ((!d_w && !bf16_master) || !d_w_bf16 || !d_g || !d_m || !ws || rows <= 0 || cols <= 0
	    || n > max_rc || s > max_s || lr <= 0.0 || !gpu_available()
	    || cublas_ensure() != 0)
		return -1;
	xf = (float *)p;
	p += r1b_align256(rc_cap * 4);
	xb = (__nv_bfloat16 *)p;
	p += r1b_align256(rc_cap * 2);
	af = (float *)p;
	p += r1b_align256(ss_cap * 4);
	ab = (__nv_bfloat16 *)p;
	p += r1b_align256(ss_cap * 2);
	part = (double *)p;
	p += r1b_align256(R1B_MUON_NB * sizeof(double));
	scale = (float *)p;
#if CUDART_VERSION >= 12000
	if (g_fp8_fwd || g_fp8_dgrad)
		fp8_wt_invalidate(NULL);
#endif
	nb = (n + 255) / 256;
	if (nb > R1B_MUON_NB)
		nb = R1B_MUON_NB;
	r1b_muon_mom_kernel<<<nb, 256, 0, g_st>>>(d_g, d_m,
	    bf16_master ? 1 : 0, rows, cols, tr, (float)mu, (float)grad_scale,
	    xf, part);
	r1b_muon_norm_kernel<<<1, 256, 0, g_st>>>(part, nb, scale);
	r1b_muon_scale_kernel<<<(n + 255) / 256, 256, 0, g_st>>>(xf, xb, n,
	    scale);
	if (cudaGetLastError() != cudaSuccess
	    || r1b_newton_schulz(xf, xb, af, ab, s, l) != 0)
		return -1;
	/* 0.2 sqrt(max(rows, cols)) gives O the RMS of an AdamW update. */
	lrs = (float)(lr * 0.2 * sqrt((double)l));
	r1b_muon_update_kernel<<<nb, 256, 0, g_st>>>(d_w,
	    (__nv_bfloat16 *)d_w_bf16, d_g, xf, rows, cols, tr, lrs,
	    (float)lr * g_adam_wd, bf16_master ? 1 : 0, seed, (unsigned)t,
	    base);
	return cudaGetLastError() == cudaSuccess ? 0 : -1;
#else
	(void)d_w;
	(void)d_w_bf16;
	(void)d_g;
	(void)d_m;
	(void)rows;
	(void)cols;
	(void)lr;
	(void)mu;
	(void)grad_scale;
	(void)bf16_master;
	(void)seed;
	(void)t;
	(void)base;
	(void)ws;
	(void)max_rc;
	(void)max_s;
	return -1;
#endif
}
