/*
** run1b seam: RMSNorm kernels (worker 01, R1B3), CUDA side.
** Included at the end of gpu_cuda.cu. gpu.h (and so gpu_r1b_rms.h) is included
** there inside extern "C"; define the functions it declares with extern "C".
**
** Each kernel and host wrapper mirrors its LayerNorm twin in gpu_cuda.cu
** (ln_fwd_kernel, ln_fwd_warp_kernel, ln_bwd_kernel, ln_bwd_warp_kernel,
** ln_xhat_kernel and the gpu_layernorm_* wrappers) with the mean taken as 0
** and no beta: same staging (ew_acquire), same BF16 output twin, same FP8
** hot path, same device accumulators for dgamma, same deterministic column
** sums. With x_hat = x * inv_rms and g = dy * gamma the backward is
**   dx = (g - x_hat * sum(g * x_hat) / d) * inv_rms,  dgamma += dy * x_hat.
*/

/*
** One block per row (any d): the row is staged in shared memory, then
** y / x_hat (and optional E4M3 y) are written once. Dynamic smem is d floats.
*/
__global__ static void rms_fwd_kernel(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv_out, int d,
	ann_real eps, __nv_fp8_storage_t *y8, const float *scale8, float *amax8,
	__nv_bfloat16 *y16)
{
	extern __shared__ ann_real sx[];
	__shared__ ann_real sh[EW_BLOCK];
	size_t off = (size_t)blockIdx.x * (size_t)d;
	ann_real ss = 0.0f;
	ann_real inv;
	ann_real amax = 0.0f;
	ann_real inv_s = 1.0f;
	int j;

	for (j = threadIdx.x; j < d; j += blockDim.x)
		sx[j] = x[off + j];
	__syncthreads();
	for (j = threadIdx.x; j < d; j += blockDim.x)
		ss += sx[j] * sx[j];
	ss = ew_block_sum(ss, sh) / (ann_real)d;
	inv = 1.0f / sqrtf(ss + eps);
	if (y8 && scale8) {
		ann_real s = scale8[0];

		inv_s = (s > 0.f) ? (1.f / s) : 0.f;
	}
	for (j = threadIdx.x; j < d; j += blockDim.x) {
		ann_real xh = sx[j] * inv;
		ann_real yv = xh * gamma[j];

		if (x_hat)
			x_hat[off + j] = xh;
		if (y16)	/* BF16-only output: the twin the GEMMs read */
			y16[off + j] = __float2bfloat16(yv);
		else
			y[off + j] = yv;
		if (y8) {
			amax = fmaxf(amax, fabsf(yv));
			y8[off + j] = __nv_cvt_float_to_fp8(yv * inv_s, __NV_SATFINITE,
			    __NV_E4M3);
		}
	}
	if (y8 && amax8) {
		amax = ew_block_max(amax, sh);
		if (threadIdx.x == 0 && amax > 0.f)
			atomicMax((int *)amax8, __float_as_int(amax));
	}
	if (threadIdx.x == 0 && inv_out)
		inv_out[blockIdx.x] = inv;
}

/* One warp per row, float4 accesses, the row in registers (ln_fwd_warp_kernel). */
template <int NV>
__global__ static void rms_fwd_warp_kernel(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv_out, int d,
	ann_real eps, __nv_bfloat16 *y16, __nv_fp8_storage_t *y8,
	const float *scale8, float *amax8, int rows)
{
	int lane = threadIdx.x & 31;
	int row = blockIdx.x * LNF_WARPS + (threadIdx.x >> 5);
	int d4 = d >> 2;
	size_t off;
	float4 v[NV];
	float ss = 0.0f;
	float inv;
	float amax = 0.0f;
	float inv_s = 1.0f;
	int i;

	if (row >= rows)
		return;
	off = (size_t)row * (size_t)d4;
	for (i = 0; i < NV; i++) {
		int j = lane + 32 * i;

		if (j < d4) {
			v[i] = ((const float4 *)x)[off + j];
			ss += (v[i].x * v[i].x + v[i].y * v[i].y)
			    + (v[i].z * v[i].z + v[i].w * v[i].w);
		}
	}
	ss = lnf_warp_sum(ss) / (float)d;
	inv = 1.0f / sqrtf(ss + eps);
	if (y8 && scale8) {
		float s = scale8[0];
		inv_s = (s > 0.f) ? (1.f / s) : 0.f;
	}
	for (i = 0; i < NV; i++) {
		int j = lane + 32 * i;

		if (j < d4) {
			float4 g = ((const float4 *)gamma)[j];
			float4 h;
			float4 o;

			h.x = v[i].x * inv;
			h.y = v[i].y * inv;
			h.z = v[i].z * inv;
			h.w = v[i].w * inv;
			o.x = h.x * g.x;
			o.y = h.y * g.y;
			o.z = h.z * g.z;
			o.w = h.w * g.w;
			if (x_hat)
				((float4 *)x_hat)[off + j] = h;
			if (y16) {
				__nv_bfloat162 p0 = __floats2bfloat162_rn(o.x, o.y);
				__nv_bfloat162 p1 = __floats2bfloat162_rn(o.z, o.w);
				uint2 u;

				u.x = *(unsigned *)&p0;
				u.y = *(unsigned *)&p1;
				((uint2 *)y16)[off + j] = u;
			} else {
				((float4 *)y)[off + j] = o;
			}
			if (y8) {
				float2 lo = make_float2(o.x * inv_s, o.y * inv_s);
				float2 hi = make_float2(o.z * inv_s, o.w * inv_s);
				uint16_t p0 = __nv_cvt_float2_to_fp8x2(lo,
				    __NV_SATFINITE, __NV_E4M3);
				uint16_t p1 = __nv_cvt_float2_to_fp8x2(hi,
				    __NV_SATFINITE, __NV_E4M3);

				amax = fmaxf(amax, fmaxf(fmaxf(fabsf(o.x),
				    fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
				((uint32_t *)y8)[off + j] = (uint32_t)p0
				    | ((uint32_t)p1 << 16);
			}
		}
	}
	if (y8 && amax8) {
		for (int mask = 16; mask > 0; mask >>= 1)
			amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
		if (lane == 0 && amax > 0.f)
			atomicMax((int *)amax8, __float_as_int(amax));
	}
	if (lane == 0 && inv_out)
		inv_out[row] = inv;
}

/*
** x_hat for the backward: loaded, or recomputed from the RMSNorm input as
** the forward computes it (one rounded multiply), so it is bit-identical
** and never stored.
*/
__device__ __forceinline__ static float4 rmsf_xhat(const ann_real *x_hat,
	const ann_real *x_in, size_t i, float inv)
{
	float4 h;

	if (!x_in)
		return ((const float4 *)x_hat)[i];
	h = ((const float4 *)x_in)[i];
	h.x = __fmul_rn(h.x, inv);
	h.y = __fmul_rn(h.y, inv);
	h.z = __fmul_rn(h.z, inv);
	h.w = __fmul_rn(h.w, inv);
	return h;
}

/* One block per row; dgamma is a column sum done by col_sum_tiled_run. */
__global__ static void rms_bwd_kernel(ann_real *dx, const ann_real *dy,
	const ann_real *gamma, const ann_real *x_hat, const ann_real *inv_rms,
	int d, int accumulate, __nv_bfloat16 *dx16)
{
	__shared__ ann_real sh[EW_BLOCK];
	size_t off = (size_t)blockIdx.x * (size_t)d;
	ann_real sum_dyx = 0.0f;
	ann_real inv = inv_rms[blockIdx.x];
	int j;

	for (j = threadIdx.x; j < d; j += blockDim.x)
		sum_dyx += dy[off + j] * gamma[j] * x_hat[off + j];
	sum_dyx = ew_block_sum(sum_dyx, sh);
	for (j = threadIdx.x; j < d; j += blockDim.x) {
		ann_real v;

		v = (dy[off + j] * gamma[j] - x_hat[off + j] * sum_dyx
		    / (ann_real)d) * inv;
		if (accumulate)
			v += dx[off + j];
		dx[off + j] = v;
		if (dx16)	/* twin for the GEMMs that read this gradient next */
			dx16[off + j] = __float2bfloat16(v);
	}
}

/*
** Warp backward (ln_bwd_warp_kernel): each warp owns rpw rows, keeps its
** dgamma partials in registers and adds them once at the end, or writes
** them to part[warp][d] (ANN_DET_SUM) for colsum_reduce_kernel.
*/
template <int NV>
__global__ static void __launch_bounds__(LNF_WARPS * 32, LNF_BWD_MINB) rms_bwd_warp_kernel(
	ann_real *dx, const ann_real *dy, const ann_real *gamma,
	const ann_real *x_hat, const ann_real *inv_rms, ann_real *dgamma, int d,
	int accumulate, __nv_bfloat16 *dx16, int rows, int rpw,
	const ann_real *x_in, ann_real *part)
{
	int lane = threadIdx.x & 31;
	int warp = blockIdx.x * LNF_WARPS + (threadIdx.x >> 5);
	int d4 = d >> 2;
	int r0 = warp * rpw;
	int r1 = r0 + rpw;
	float4 ag[NV];
	float invd = 1.0f / (float)d;
	int i;
	int r;

	if (r1 > rows)
		r1 = rows;
	if (r0 >= r1)
		return;
#pragma unroll
	for (i = 0; i < NV; i++)
		ag[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	for (r = r0; r < r1; r++) {
		size_t off = (size_t)r * (size_t)d4;
		float inv = inv_rms[r];
		float sdx = 0.0f;
		float b;

#pragma unroll
		for (i = 0; i < NV; i++) {
			int j = lane + 32 * i;

			if (j < d4) {
				float4 q = ((const float4 *)dy)[off + j];
				float4 h = rmsf_xhat(x_hat, x_in, off + j, inv);
				float4 g = ((const float4 *)gamma)[j];

				ag[i].x += q.x * h.x; ag[i].y += q.y * h.y;
				ag[i].z += q.z * h.z; ag[i].w += q.w * h.w;
				sdx += (q.x * g.x * h.x + q.y * g.y * h.y)
				    + (q.z * g.z * h.z + q.w * g.w * h.w);
			}
		}
		b = lnf_warp_sum(sdx) * invd;
#pragma unroll
		for (i = 0; i < NV; i++) {
			int j = lane + 32 * i;

			if (j < d4) {
				float4 q = ((const float4 *)dy)[off + j];
				float4 h = rmsf_xhat(x_hat, x_in, off + j, inv);
				float4 g = ((const float4 *)gamma)[j];
				float4 o;

				o.x = (q.x * g.x - h.x * b) * inv;
				o.y = (q.y * g.y - h.y * b) * inv;
				o.z = (q.z * g.z - h.z * b) * inv;
				o.w = (q.w * g.w - h.w * b) * inv;
				if (accumulate) {
					float4 p = ((const float4 *)dx)[off + j];

					o.x += p.x; o.y += p.y; o.z += p.z; o.w += p.w;
				}
				((float4 *)dx)[off + j] = o;
				if (dx16) {
					__nv_bfloat162 p0 = __floats2bfloat162_rn(o.x, o.y);
					__nv_bfloat162 p1 = __floats2bfloat162_rn(o.z, o.w);
					uint2 u;

					u.x = *(unsigned *)&p0;
					u.y = *(unsigned *)&p1;
					((uint2 *)dx16)[off + j] = u;
				}
			}
		}
	}
#pragma unroll
	for (i = 0; i < NV; i++) {
		int j = lane + 32 * i;

		if (j < d4 && part) {
			((float4 *)(part + (size_t)warp * (size_t)d))[j] = ag[i];
		} else if (j < d4) {
			float *pg = dgamma + 4 * j;

			atomicAdd(pg, ag[i].x); atomicAdd(pg + 1, ag[i].y);
			atomicAdd(pg + 2, ag[i].z); atomicAdd(pg + 3, ag[i].w);
		}
	}
}

static void rms_fwd_fast_launch(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv, int T, int d,
	ann_real eps, __nv_bfloat16 *y16, __nv_fp8_storage_t *y8,
	const float *scale8, float *amax8)
{
	int nv = (d / 4 + 31) / 32;
	int grid = (T + LNF_WARPS - 1) / LNF_WARPS;

	LNF_DISPATCH(nv, rms_fwd_warp_kernel, grid, y, x, gamma, x_hat, inv, d,
	    eps, y16, y8, scale8, amax8, T);
}

static void rms_bwd_fast_launch(ann_real *dx, const ann_real *dy,
	const ann_real *gamma, const ann_real *x_hat, const ann_real *inv_rms,
	ann_real *dgamma, int T, int d, int accumulate, __nv_bfloat16 *dx16,
	const ann_real *x_in)
{
	int nv = (d / 4 + 31) / 32;
	int rpw = ln_bwd_rpw();
	int warps = (T + rpw - 1) / rpw;
	int grid = (warps + LNF_WARPS - 1) / LNF_WARPS;
	ann_real *part = warps > 1 ? cs_part((size_t)warps * (size_t)d) : NULL;

	LNF_DISPATCH(nv, rms_bwd_warp_kernel, grid, dx, dy, gamma, x_hat,
	    inv_rms, dgamma, d, accumulate, dx16, T, rpw, x_in, part);
	if (part)
		colsum_reduce_launch(dgamma, part, warps, d, d);
}

static int gpu_rms_forward_locked(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv_rms, int T, int d,
	double eps, __nv_bfloat16 *y16)
{
	ew_ref rx;
	ew_ref ry;
	ew_ref rg;
	ew_ref rh;
	ew_ref ri;
	size_t mb;
	size_t vb;
	size_t gb;
	int did;
	int rc;

	if (!y || !x || !gamma || T <= 0 || d <= 0 || !gpu_available())
		return -1;
	mb = (size_t)T * (size_t)d * sizeof(ann_real);
	vb = (size_t)T * sizeof(ann_real);
	gb = (size_t)d * sizeof(ann_real);
	if (ew_acquire(&rx, 0, x, mb, 1, 0) != 0)
		return -1;
	if (y == x) {
		ry = rx;
		ew_mark_down(&ry);
	} else if (ew_acquire(&ry, 1, y, mb, 0, 1) != 0) {
		return -1;
	}
	if (ew_acquire_param(&rg, 2, gamma, gb) != 0)
		return -1;
	memset(&rh, 0, sizeof(rh));
	memset(&ri, 0, sizeof(ri));
	if (x_hat && ew_acquire(&rh, 4, x_hat, mb, 0, 1) != 0)
		return -1;
	/* inv_rms: device resident (only kernels use it). */
	if (inv_rms) {
		ri.dev = (ann_real *)(ew_is_dev(inv_rms) ? (void *)inv_rms
		    : devvec_get(inv_rms, vb));
		if (!ri.dev)
			return -1;
	}
	{
		__nv_fp8_storage_t *y8 = NULL;
		float *sc8 = NULL;
		float *am8 = NULL;
		int hot = 0;
		int bs = ew_block_for(d);

#if defined(ANN_CUBLAS) && CUDART_VERSION >= 12000
		if (d <= 4096
		    && fp8_hot_prepare(T * d, ry.dev, &y8, &sc8, &am8) == 0)
			hot = 1;
#endif
		if (ln_fast_ok(d, ry.dev, rx.dev, rg.dev, NULL,
		    x_hat ? (void *)rh.dev : (void *)y16)
		    && (!x_hat || !y16 || ((size_t)y16 & 15) == 0))
			rms_fwd_fast_launch(ry.dev, rx.dev, rg.dev,
			    x_hat ? rh.dev : NULL, inv_rms ? ri.dev : NULL, T, d,
			    (ann_real)eps, y16, y8, sc8, am8);
		else
			rms_fwd_kernel<<<T, bs, (size_t)d * sizeof(ann_real), g_st>>>(
			    ry.dev, rx.dev, rg.dev, x_hat ? rh.dev : NULL,
			    inv_rms ? ri.dev : NULL, d, (ann_real)eps, y8, sc8, am8,
			    y16);
		if (ew_launch_ok() != 0)
			return -1;
#if defined(ANN_CUBLAS) && CUDART_VERSION >= 12000
		if (hot)
			fp8_hot_commit(ry.dev, T * d);
#endif
		(void)hot;
	}
	/* Download y last: with y == x a late failure must not lose the input. */
	did = 0;
	if (x_hat) {
		if ((rc = ew_release(&rh)) < 0)
			return -1;
		did |= rc;
	}
	/* Eager mode keeps the host stats valid for CPU fallbacks / tests. */
	if (g_sync_mode == GPU_SYNC_EAGER && !stream_is_capturing()) {
		if (inv_rms && (void *)ri.dev != (void *)inv_rms
		    && cudaMemcpy(inv_rms, ri.dev, vb, cudaMemcpyDeviceToHost)
		    != cudaSuccess)
			return -1;
		did = 1;
	}
	if ((rc = ew_release(&ry)) < 0)
		return -1;
	did |= rc;
	return ew_finish_sync(did) == 0 ? 0 : -1;
}

extern "C" int gpu_rms_forward(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv_rms, int T, int d,
	double eps)
{
	OpScope _op(OP_LN_FWD);
	int rc;
	act_bf16_slot *as = NULL;

	/* BF16 training: y goes straight into its BF16 twin (GEMM readers only). */
	if (y && T > 0 && d > 0 && g_compute_prec == GPU_PREC_BF16
	    && g_sync_mode != GPU_SYNC_EAGER
	    && ln_bf16_on() && ew_is_dev(y))
		as = act_bf16_reserve(y, T * d);
	pthread_mutex_lock(&g_ew_mu);
	rc = gpu_rms_forward_locked(y, x, gamma, x_hat, inv_rms, T, d, eps,
	    as ? (__nv_bfloat16 *)as->half : NULL);
	pthread_mutex_unlock(&g_ew_mu);
	if (as) {
		if (rc == 0) {
			static int reported;

			as->live = 1;
			if (!reported++)
				fprintf(stderr, "[rms] forward output written as its BF16 twin only\n");
			return 0;
		}
		as->live = 0;
		as->bf16_only = 0;
		(void)cudaGetLastError();
		pthread_mutex_lock(&g_ew_mu);
		rc = gpu_rms_forward_locked(y, x, gamma, x_hat, inv_rms, T, d, eps,
		    NULL);
		pthread_mutex_unlock(&g_ew_mu);
	}
	if (rc == 0 && y && T > 0 && d > 0
	    && g_compute_prec == GPU_PREC_BF16)
		act_bf16_publish(y, T * d);
	return rc;
}

/*
** x_in non-NULL: x_hat is NULL and recomputed in the kernel from the
** RMSNorm input; only the warp kernel does that, so any other shape
** returns -1 before launching anything.
*/
static int gpu_rms_backward_locked(mat *dx, const mat *dy,
	const ann_real *gamma, const ann_real *x_hat, const ann_real *inv_rms,
	int T, int d, ann_real *dgamma, int accumulate, const ann_real *x_in)
{
	ew_ref rdx;
	ew_ref rdy;
	ew_ref rg;
	ew_ref rh;
	ew_ref ri;
	colsum_acc *acc_g;
	const ann_real *dyp;
	size_t mb;
	size_t vb;
	size_t gb;
	int fast_bwd = 0;
	int did;
	int rc;

	if (!dx || !dy || !gamma || !inv_rms || !dgamma)
		return -1;
	if (x_in ? x_hat != NULL : !x_hat)
		return -1;
	if (!gpu_available() || T <= 0 || d <= 0)
		return -1;
	mb = (size_t)T * (size_t)d * sizeof(ann_real);
	vb = (size_t)T * sizeof(ann_real);
	gb = (size_t)d * sizeof(ann_real);
	dyp = (dy->d_data && dy->on_device != MAT_DEV_HOST) ? dy->d_data : dy->data;
	if (accumulate && (!dx->d_data || dx->on_device == MAT_DEV_HOST))
		return -1;
	if (dx->d_data) {
		if (ew_acquire(&rdx, 0, dx->d_data, mb, 0, 0) != 0)
			return -1;
	} else if (ew_acquire(&rdx, 0, dx->data, mb, 0, 1) != 0)
		return -1;
	if (ew_acquire(&rdy, 1, dyp, mb, 1, 0) != 0
	    || ew_acquire_param(&rg, 2, gamma, gb) != 0
	    || ew_acquire(&rh, 3, x_in ? x_in : x_hat, mb, 1, 0) != 0)
		return -1;
	ri.dev = (ann_real *)(ew_is_dev(inv_rms) ? (void *)inv_rms
	    : devvec_get(inv_rms, vb));
	if (!ri.dev)
		return -1;
	if (x_in && (!ln_fast_ok(d, rdx.dev, rdy.dev, rg.dev, rh.dev, NULL)
	    || ((size_t)ri.dev & 3) != 0))
		return -1;
	/* dgamma accumulates on the device and reaches the host at sync. */
	acc_g = colsum_acc_get(dgamma, d);
	if (!acc_g)
		return -1;
	{
		void *dx16 = NULL;

		/* Accumulate mode (training): hand the next GEMMs a BF16 twin. */
		if (accumulate && dx->d_data && g_compute_prec == GPU_PREC_BF16
		    && twin_emit_on()) {
			pthread_mutex_lock(&g_gemm_mu);
			dx16 = grad_twin_reserve(dx->d_data, (size_t)T * (size_t)d);
			pthread_mutex_unlock(&g_gemm_mu);
		}
		if (ln_fast_ok(d, rdx.dev, rdy.dev, rg.dev, rh.dev, dx16)
		    && ((size_t)ri.dev & 3) == 0 && ((size_t)acc_g->dev & 3) == 0) {
			fast_bwd = 1;
			rms_bwd_fast_launch(rdx.dev, rdy.dev, rg.dev,
			    x_in ? NULL : rh.dev, ri.dev, acc_g->dev, T, d,
			    accumulate, (__nv_bfloat16 *)dx16,
			    x_in ? rh.dev : NULL);
		} else if (x_in) {
			if (dx16) {
				pthread_mutex_lock(&g_gemm_mu);
				grad_twin_forget(dx->d_data);
				pthread_mutex_unlock(&g_gemm_mu);
			}
			return -1;
		} else {
			rms_bwd_kernel<<<T, ew_block_for(d), 0, g_st>>>(rdx.dev,
			    rdy.dev, rg.dev, rh.dev, ri.dev, d, accumulate,
			    (__nv_bfloat16 *)dx16);
		}
		if (dx16 && ew_launch_ok() != 0) {
			pthread_mutex_lock(&g_gemm_mu);
			grad_twin_forget(dx->d_data);
			pthread_mutex_unlock(&g_gemm_mu);
			return -1;
		}
	}
	if (ew_launch_ok() != 0)
		return -1;
	if (!fast_bwd)
		col_sum_tiled_run(acc_g->dev, rdy.dev, rh.dev, T, d);
	if (ew_launch_ok() != 0)
		return -1;
	acc_g->dirty = 1;
	did = 0;
	if ((rc = ew_release(&rdx)) < 0)
		return -1;
	did |= rc;
	if (dx->d_data)
		dx->on_device = MAT_DEV_DEVICE;
	if (ew_finish_sync(did) != 0)
		return -1;
	/* Eager mode: callers read host dgamma right away. */
	if (g_sync_mode == GPU_SYNC_EAGER && !stream_is_capturing())
		colsum_flush_all();
	return 0;
}

extern "C" int gpu_rms_backward(mat *dx, const mat *dy, const ann_real *gamma,
	const ann_real *x_hat, const ann_real *inv_rms, int T, int d,
	ann_real *dgamma)
{
	OpScope _op(OP_LN_BWD);
	int rc;

	pthread_mutex_lock(&g_ew_mu);
	rc = gpu_rms_backward_locked(dx, dy, gamma, x_hat, inv_rms, T, d, dgamma,
	    0, NULL);
	pthread_mutex_unlock(&g_ew_mu);
	return rc;
}

extern "C" int gpu_rms_backward_acc(mat *dx, const mat *dy,
	const ann_real *gamma, const ann_real *x_hat, const ann_real *inv_rms,
	int T, int d, ann_real *dgamma)
{
	OpScope _op(OP_LN_BWD);
	int rc;

	pthread_mutex_lock(&g_ew_mu);
	rc = gpu_rms_backward_locked(dx, dy, gamma, x_hat, inv_rms, T, d, dgamma,
	    1, NULL);
	pthread_mutex_unlock(&g_ew_mu);
	return rc;
}

extern "C" int gpu_rms_backward_x(mat *dx, const mat *dy,
	const ann_real *gamma, const ann_real *x, const ann_real *inv_rms,
	int T, int d, ann_real *dgamma, int accumulate)
{
	OpScope _op(OP_LN_BWD);
	int rc;

	if (!x)
		return -1;
	pthread_mutex_lock(&g_ew_mu);
	rc = gpu_rms_backward_locked(dx, dy, gamma, NULL, inv_rms, T, d, dgamma,
	    accumulate ? 1 : 0, x);
	pthread_mutex_unlock(&g_ew_mu);
	return rc;
}

__global__ static void rms_xhat_kernel(ann_real *x_hat, const ann_real *x,
	const ann_real *inv_rms, int T, int d)
{
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (i >= (size_t)T * (size_t)d)
		return;
	x_hat[i] = __fmul_rn(x[i], inv_rms[i / (size_t)d]);
}

extern "C" int gpu_rms_xhat(ann_real *x_hat, const ann_real *x,
	const ann_real *inv_rms, int T, int d)
{
	ew_ref rx;
	ew_ref rh;
	ann_real *ri;
	size_t mb;
	size_t vb;
	size_t n;
	int rc;

	if (!x_hat || !x || !inv_rms || T <= 0 || d <= 0 || !gpu_available())
		return -1;
	mb = (size_t)T * (size_t)d * sizeof(ann_real);
	vb = (size_t)T * sizeof(ann_real);
	n = (size_t)T * (size_t)d;
	pthread_mutex_lock(&g_ew_mu);
	rc = -1;
	if (ew_acquire(&rx, 0, x, mb, 1, 0) == 0
	    && ew_acquire(&rh, 1, x_hat, mb, 0, 1) == 0) {
		ri = (ann_real *)(ew_is_dev(inv_rms) ? (void *)inv_rms
		    : devvec_get(inv_rms, vb));
		if (ri) {
			rms_xhat_kernel<<<(unsigned)((n + 255) / 256), 256, 0, g_st>>>(
			    rh.dev, rx.dev, ri, T, d);
			if (ew_launch_ok() == 0) {
				int did = ew_release(&rh);

				if (did >= 0 && ew_finish_sync(did) == 0)
					rc = 0;
			}
		}
	}
	pthread_mutex_unlock(&g_ew_mu);
	return rc;
}
