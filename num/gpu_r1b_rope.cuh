/*
** run1b seam: RoPE and QK-norm kernels (worker 03, R1B3), CUDA side.
** Included at the end of gpu_cuda.cu. gpu.h (and so gpu_r1b_rope.h) is included
** there inside extern "C"; define the functions it declares with extern "C".
**
** One warp per (row, head) vector of dh <= 256 values: each lane holds up
** to four RoPE pairs (i, i + dh/2) in registers, so the RMS, the rotation
** and the store need one read and one write of the head. The kernels read
** and write either the FP32 buffers or the BF16 qkv / gradient rows in
** place (math in FP32), so the attention kernels see Q and K unchanged.
*/

#define R1B_ROPE_MAX_DH	256
#define R1B_ROPE_WARPS	4	/* warps (head vectors) per block */
/* QK-norm epsilon: the value of ATTN_QK_EPS (lang/attn.h is not included here). */
#define R1B_QK_EPS	1e-6f

__device__ static __forceinline__ float r1b_ld(const float *p)
{
	return *p;
}

__device__ static __forceinline__ float r1b_ld(const __nv_bfloat16 *p)
{
	return __bfloat162float(*p);
}

__device__ static __forceinline__ void r1b_st(float *p, float v)
{
	*p = v;
}

__device__ static __forceinline__ void r1b_st(__nv_bfloat16 *p, float v)
{
	*p = __float2bfloat16_rn(v);
}

__device__ static __forceinline__ float r1b_warp_sum(float v)
{
	int o;

	for (o = 16; o > 0; o >>= 1)
		v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}

/*
** blockIdx.y 0: q, 1: k. r[y * N * H + row * H + h] = RMS of the head (the
** layout of the host attn_qk_forward).
*/
template <typename Tp>
__global__ static void r1b_qk_fwd_kernel(Tp *q, Tp *k, int ld, int N, int T,
	int H, int dh, const float *cs, const float *sn, float *r, int qk_norm,
	int rope, float eps)
{
	const int lane = threadIdx.x & 31;
	const long idx = (long)blockIdx.x * R1B_ROPE_WARPS + (threadIdx.x >> 5);
	const int half = dh >> 1;
	float a[4];
	float b[4];
	Tp *p;
	int row;
	int j;

	if (idx >= (long)N * H)
		return;	/* idx is warp-uniform: the whole warp leaves */
	row = (int)(idx / H);
	p = (blockIdx.y ? k : q) + (size_t)row * ld + (int)(idx % H) * dh;
#pragma unroll
	for (j = 0; j < 4; j++) {
		int i = lane + 32 * j;

		a[j] = 0.0f;
		b[j] = 0.0f;
		if (i < half) {
			a[j] = r1b_ld(p + i);
			b[j] = r1b_ld(p + i + half);
		}
	}
	if (qk_norm) {
		float ss = 0.0f;
		float rr;

#pragma unroll
		for (j = 0; j < 4; j++)
			ss += a[j] * a[j] + b[j] * b[j];
		ss = r1b_warp_sum(ss);
		rr = sqrtf(ss / (float)dh + eps);
		if (lane == 0)
			r[(size_t)blockIdx.y * N * H + idx] = rr;
#pragma unroll
		for (j = 0; j < 4; j++) {
			a[j] = a[j] / rr;
			b[j] = b[j] / rr;
		}
	}
#pragma unroll
	for (j = 0; j < 4; j++) {
		int i = lane + 32 * j;

		if (i >= half)
			continue;
		if (rope) {
			size_t t = (size_t)(row % T) * half + i;
			float c = cs[t];
			float s = sn[t];
			float x0 = a[j];

			a[j] = x0 * c - b[j] * s;
			b[j] = x0 * s + b[j] * c;
		}
		r1b_st(p + i, a[j]);
		r1b_st(p + i + half, b[j]);
	}
}

/*
** g <- R^T (g - z mean(g.z)) / r for one tensor (q or k): z is the rotated
** forward output, r its RMS. g2 (BF16, may be NULL) gets a copy of the
** result: the merged FA2 rows when g is the FP32 dQ.
*/
template <typename Tg, typename Tz>
__global__ static void r1b_qk_bwd_kernel(Tg *g, int ldg, __nv_bfloat16 *g2,
	int ldg2, const Tz *z, int ldz, const float *r, int N, int T, int H,
	int dh, const float *cs, const float *sn, int qk_norm, int rope)
{
	const int lane = threadIdx.x & 31;
	const long idx = (long)blockIdx.x * R1B_ROPE_WARPS + (threadIdx.x >> 5);
	const int half = dh >> 1;
	float a[4];
	float b[4];
	Tg *p;
	__nv_bfloat16 *p2;
	int row;
	int h;
	int j;

	if (idx >= (long)N * H)
		return;
	row = (int)(idx / H);
	h = (int)(idx % H);
	p = g + (size_t)row * ldg + h * dh;
	p2 = g2 ? g2 + (size_t)row * ldg2 + h * dh : NULL;
#pragma unroll
	for (j = 0; j < 4; j++) {
		int i = lane + 32 * j;

		a[j] = 0.0f;
		b[j] = 0.0f;
		if (i < half) {
			a[j] = r1b_ld(p + i);
			b[j] = r1b_ld(p + i + half);
		}
	}
	if (qk_norm) {
		const Tz *zp = z + (size_t)row * ldz + h * dh;
		float za[4];
		float zb[4];
		float sd = 0.0f;
		float m;

#pragma unroll
		for (j = 0; j < 4; j++) {
			int i = lane + 32 * j;

			za[j] = 0.0f;
			zb[j] = 0.0f;
			if (i < half) {
				za[j] = r1b_ld(zp + i);
				zb[j] = r1b_ld(zp + i + half);
			}
			sd += a[j] * za[j] + b[j] * zb[j];
		}
		m = r1b_warp_sum(sd) / (float)dh;
#pragma unroll
		for (j = 0; j < 4; j++) {
			a[j] -= za[j] * m;
			b[j] -= zb[j] * m;
		}
	}
#pragma unroll
	for (j = 0; j < 4; j++) {
		int i = lane + 32 * j;

		if (i >= half)
			continue;
		if (rope) {
			size_t t = (size_t)(row % T) * half + i;
			float c = cs[t];
			float s = sn[t];
			float g0 = a[j];

			a[j] = g0 * c + b[j] * s;
			b[j] = b[j] * c - g0 * s;
		}
		if (qk_norm) {
			float rr = r[idx];

			a[j] = a[j] / rr;
			b[j] = b[j] / rr;
		}
		r1b_st(p + i, a[j]);
		r1b_st(p + i + half, b[j]);
		if (p2) {
			r1b_st(p2 + i, a[j]);
			r1b_st(p2 + i + half, b[j]);
		}
	}
}

/*
** Device cos / sin tables, one per (dh, theta), grown with T: the host
** formula of attn_rope_table (double angles, float tables), so both sides
** rotate by the same numbers. Built by the first, uncaptured forward.
*/
#define R1B_ROPE_TABS	4
typedef struct {
	int	dh;
	float	theta;
	int	T;
	float	*cs;
	float	*sn;
} r1b_rope_tab;
static r1b_rope_tab g_r1b_rope_tab[R1B_ROPE_TABS];
static int g_r1b_rope_tab_rr;

static int r1b_rope_dev_get(int T, int dh, float theta, const float **cs,
	const float **sn)
{
	r1b_rope_tab *e = NULL;
	float *h;
	float *d = NULL;
	int half = dh / 2;
	size_t n;
	int i;
	int p;

	for (i = 0; i < R1B_ROPE_TABS && !e; i++)
		if (g_r1b_rope_tab[i].cs && g_r1b_rope_tab[i].dh == dh
		    && g_r1b_rope_tab[i].theta == theta)
			e = &g_r1b_rope_tab[i];
	if (e && e->T >= T) {
		*cs = e->cs;
		*sn = e->sn;
		return 0;
	}
	if (stream_is_capturing()) {
		capture_refuse("RoPE table", __LINE__);
		return -1;
	}
	if (!e) {
		for (i = 0; i < R1B_ROPE_TABS && !e; i++)
			if (!g_r1b_rope_tab[i].cs)
				e = &g_r1b_rope_tab[i];
		if (!e)
			e = &g_r1b_rope_tab[(g_r1b_rope_tab_rr++) % R1B_ROPE_TABS];
	}
	n = (size_t)T * (size_t)half;
	h = (float *)malloc(2 * n * sizeof(float));
	if (!h)
		return -1;
	for (p = 0; p < T; p++)
		for (i = 0; i < half; i++) {
			double ang = (double)p
			    * pow((double)theta, -2.0 * (double)i / (double)dh);

			h[(size_t)p * half + i] = (float)cos(ang);
			h[n + (size_t)p * half + i] = (float)sin(ang);
		}
	if (cudaMalloc((void **)&d, 2 * n * sizeof(float)) != cudaSuccess
	    || cudaMemcpy(d, h, 2 * n * sizeof(float), cudaMemcpyHostToDevice)
	    != cudaSuccess) {
		if (d)
			cudaFree(d);
		(void)cudaGetLastError();
		free(h);
		return -1;
	}
	free(h);
	if (e->cs)
		cudaFree(e->cs);	/* cos and sin share one allocation */
	e->cs = d;
	e->sn = d + n;
	e->dh = dh;
	e->theta = theta;
	e->T = T;
	*cs = e->cs;
	*sn = e->sn;
	return 0;
}

static int r1b_dev_valid(const mat *m)
{
	return m && m->d_data && (m->on_device == MAT_DEV_DEVICE
	    || m->on_device == MAT_DEV_SYNCED);
}

/* The FP32 buffer changed under its activation twin: nothing may serve it. */
static void r1b_act_twin_drop(const ann_real *p)
{
	int i;

	for (i = 0; i < ACT_BF16_SLOTS; i++)
		if (g_act_bf16[i].fp32 == p)
			g_act_bf16[i].live = 0;
}

extern "C" void gpu_r1b_qk_slot_reset(const mat *q)
{
	int i;

	if (!q || !q->d_data)
		return;
	for (i = 0; i < QKV_BF16_SLOTS; i++)
		if (g_qkv_bf16[i].key == q->d_data)
			g_qkv_bf16[i].live = 0;
}

extern "C" int gpu_r1b_qk_fwd(mat *q, mat *k, mat *qk_r, int B, int T, int H,
	int dh, int qk_norm, int rope, float theta)
{
	qkv_bf16_slot *qs;
	const float *cs = NULL;
	const float *sn = NULL;
	int N;
	int D;
	int fail;
	dim3 grid;

	if (!gpu_available() || !q || !k || !qk_r || B <= 0 || T <= 0
	    || H <= 0 || dh <= 0 || (dh & 1) || dh > R1B_ROPE_MAX_DH)
		return -1;
	N = B * T;
	D = H * dh;
	if (q->rows != N || q->cols != D || k->rows != N || k->cols != D
	    || !qk_r->d_data || qk_r->rows * qk_r->cols != 2 * N * H)
		return -1;
	qs = q->d_data ? qkv_bf16_get(q->d_data, N, D, 0) : NULL;
	if (qs && !qs->live)
		qs = NULL;
	/* With live BF16 rows, they are the only Q and K: failing is an error. */
	fail = qs ? -2 : -1;
	if (rope && r1b_rope_dev_get(T, dh, theta, &cs, &sn) != 0)
		return fail;
	grid = dim3((unsigned)(((long)N * H + R1B_ROPE_WARPS - 1) / R1B_ROPE_WARPS), 2);
	if (qs) {
		__nv_bfloat16 *b16 = (__nv_bfloat16 *)qs->buf;

		r1b_qk_fwd_kernel<__nv_bfloat16><<<grid, 32 * R1B_ROPE_WARPS, 0, g_st>>>(
		    b16, b16 + D, 3 * D, N, T, H, dh, cs, sn, qk_r->d_data,
		    qk_norm, rope, R1B_QK_EPS);
	} else {
		if (!r1b_dev_valid(q) || !r1b_dev_valid(k))
			return -1;
		r1b_qk_fwd_kernel<float><<<grid, 32 * R1B_ROPE_WARPS, 0, g_st>>>(
		    q->d_data, k->d_data, D, N, T, H, dh, cs, sn, qk_r->d_data,
		    qk_norm, rope, R1B_QK_EPS);
		r1b_act_twin_drop(q->d_data);
		r1b_act_twin_drop(k->d_data);
		q->on_device = MAT_DEV_DEVICE;
		k->on_device = MAT_DEV_DEVICE;
	}
	if (launch_done() != 0)
		return fail;
	qk_r->on_device = MAT_DEV_DEVICE;
	return 0;
}

template <typename Tg, typename Tz>
static void r1b_qk_bwd_launch(Tg *g, int ldg, __nv_bfloat16 *g2, int ldg2,
	const Tz *z, int ldz, const float *r, int N, int T, int H, int dh,
	const float *cs, const float *sn, int qk_norm, int rope)
{
	unsigned blocks = (unsigned)(((long)N * H + R1B_ROPE_WARPS - 1)
	    / R1B_ROPE_WARPS);

	r1b_qk_bwd_kernel<Tg, Tz><<<blocks, 32 * R1B_ROPE_WARPS, 0, g_st>>>(
	    g, ldg, g2, ldg2, z, ldz, r, N, T, H, dh, cs, sn, qk_norm, rope);
}

/*
** Every copy of dq and dk the projection backward may read: the FP32
** buffer and a pending BF16 gradient twin (the FA2 backward writes dK only
** there under ANN_QKV_BWD=0). A copy not written by the attention backward
** holds stale values nobody reads; transforming it is harmless.
*/
template <typename Tz>
static int r1b_qk_bwd_grads(mat *dq, mat *dk, const Tz *zq, const Tz *zk,
	int ldz, const float *r, int N, int T, int H, int dh, const float *cs,
	const float *sn, int qk_norm, int rope)
{
	const int D = H * dh;
	mat *g[2];
	const Tz *z[2];
	int i;

	g[0] = dq;
	g[1] = dk;
	z[0] = zq;
	z[1] = zk;
	if (g_qkv_d16.live && g_qkv_d16.key == dq->d_data) {
		/* B3 merged [dQ|dK|dV] rows: dQ from its FP32 (one rounding), dK in place. */
		__nv_bfloat16 *m16 = (__nv_bfloat16 *)g_qkv_d16.buf;

		r1b_qk_bwd_launch<float, Tz>(dq->d_data, D, m16, 3 * D, zq, ldz,
		    r, N, T, H, dh, cs, sn, qk_norm, rope);
		r1b_qk_bwd_launch<__nv_bfloat16, Tz>(m16 + D, 3 * D, NULL, 0, zk,
		    ldz, r ? r + (size_t)N * H : NULL, N, T, H, dh, cs, sn,
		    qk_norm, rope);
		return 0;
	}
	for (i = 0; i < 2; i++) {
		const float *ri = r ? r + (size_t)i * N * H : NULL;
		void *tw;
		int ld = D;

		r1b_qk_bwd_launch<float, Tz>(g[i]->d_data, D, NULL, 0, z[i], ldz,
		    ri, N, T, H, dh, cs, sn, qk_norm, rope);
		pthread_mutex_lock(&g_gemm_mu);
		tw = grad_twin_peek(g[i]->d_data, (size_t)N * D, D, &ld);
		pthread_mutex_unlock(&g_gemm_mu);
		if (tw)
			r1b_qk_bwd_launch<__nv_bfloat16, Tz>((__nv_bfloat16 *)tw, ld,
			    NULL, 0, z[i], ldz, ri, N, T, H, dh, cs, sn, qk_norm,
			    rope);
	}
	return 0;
}

extern "C" int gpu_r1b_qk_bwd(mat *dq, mat *dk, const mat *q, const mat *k,
	const mat *qk_r, int B, int T, int H, int dh, int qk_norm, int rope,
	float theta, int fa2)
{
	const float *cs = NULL;
	const float *sn = NULL;
	ann_real *r = NULL;
	int N;
	int D;
	int own;

	if (!gpu_available() || !dq || !dk || !q || !k || !qk_r || B <= 0
	    || T <= 0 || H <= 0 || dh <= 0 || (dh & 1) || dh > R1B_ROPE_MAX_DH)
		return -1;
	N = B * T;
	D = H * dh;
	if (dq->rows != N || dq->cols != D || dk->rows != N || dk->cols != D
	    || !r1b_dev_valid(dq) || !r1b_dev_valid(dk) || !q->d_data)
		return -1;
	if (qk_norm) {
		if (!qk_r->d_data || ensure_dev(qk_r, &r, &own) != 0)
			return -1;
	}
	if (rope && r1b_rope_dev_get(T, dh, theta, &cs, &sn) != 0)
		return -1;
	if (fa2) {
		/* The FA2 backward just read these rows: still intact. */
		qkv_bf16_slot *qs = qkv_bf16_get(q->d_data, N, D, 0);
		const __nv_bfloat16 *z16;

		if (!qs)
			return -1;
		z16 = (const __nv_bfloat16 *)qs->buf;
		r1b_qk_bwd_grads<__nv_bfloat16>(dq, dk, z16, z16 + D, 3 * D, r,
		    N, T, H, dh, cs, sn, qk_norm, rope);
	} else {
		ann_real *zq;
		ann_real *zk;
		int oq;
		int ok;

		if (ensure_dev(q, &zq, &oq) != 0)
			return -1;
		if (oq || ensure_dev(k, &zk, &ok) != 0 || ok) {
			if (oq)
				gpu_free(zq);
			return -1;	/* pinned cache mats: never a temporary */
		}
		r1b_qk_bwd_grads<ann_real>(dq, dk, zq, zk, D, r, N, T, H, dh, cs,
		    sn, qk_norm, rope);
	}
	return launch_done();
}
