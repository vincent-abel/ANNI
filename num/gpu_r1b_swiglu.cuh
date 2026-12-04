/*
** run1b seam: SwiGLU kernels (worker 02, R1B3), CUDA side.
** Included at the end of gpu_cuda.cu. gpu.h (and so gpu_r1b_swiglu.h) is included
** there inside extern "C"; define the functions it declares with extern "C".
*/

static long g_swiglu_launches;

/*
** hidden = SiLU(g) * u per element; pre += bias first when bias != NULL
** (the bias-free GEMM fallback). hid16, when set, gets the BF16 twin the
** W2 GEMM reads, written here so no separate conversion pass reads hidden.
*/
__global__ static void swiglu_fwd_kernel(ann_real *hidden,
	__nv_bfloat16 *hid16, ann_real *pre, const ann_real *bias, int rows,
	int ff)
{
	const size_t n = (size_t)rows * (size_t)ff;
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	const size_t stride = (size_t)gridDim.x * blockDim.x;

	for (; i < n; i += stride) {
		const size_t r = i / (size_t)ff;
		const int j = (int)(i - r * (size_t)ff);
		ann_real *pg = pre + r * 2 * (size_t)ff + j;
		float g = *pg;
		float u = pg[ff];
		float h;

		if (bias) {
			g += bias[j];
			u += bias[ff + j];
			pg[0] = g;
			pg[ff] = u;
		}
		h = g / (1.0f + expf(-g)) * u;
		if (hidden)
			hidden[i] = h;
		if (hid16)
			hid16[i] = __float2bfloat16(h);
	}
}

/* Vectorized float4 SwiGLU forward (ff % 4 == 0, 16-byte aligned). */
__global__ static void swiglu_fwd_vec4_kernel(ann_real *hidden,
	__nv_bfloat16 *hid16, ann_real *pre, const ann_real *bias, int rows,
	int ff)
{
	const int ff4 = ff >> 2;
	const size_t n4 = (size_t)rows * (size_t)ff4;
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	const size_t stride = (size_t)gridDim.x * blockDim.x;

	for (; i < n4; i += stride) {
		const size_t r = i / (size_t)ff4;
		const int j4 = (int)(i - r * (size_t)ff4);
		float4 *pg = (float4 *)(pre + r * 2 * (size_t)ff) + j4;
		float4 *pu = pg + ff4;
		float4 g = *pg;
		float4 u = *pu;
		float4 h;

		if (bias) {
			float4 bg = ((const float4 *)bias)[j4];
			float4 bu = ((const float4 *)(bias + ff))[j4];

			g.x += bg.x; g.y += bg.y; g.z += bg.z; g.w += bg.w;
			u.x += bu.x; u.y += bu.y; u.z += bu.z; u.w += bu.w;
			*pg = g;
			*pu = u;
		}
		h.x = g.x / (1.0f + expf(-g.x)) * u.x;
		h.y = g.y / (1.0f + expf(-g.y)) * u.y;
		h.z = g.z / (1.0f + expf(-g.z)) * u.z;
		h.w = g.w / (1.0f + expf(-g.w)) * u.w;
		if (hidden)
			((float4 *)hidden)[i] = h;
		if (hid16) {
			__nv_bfloat162 p0 = __floats2bfloat162_rn(h.x, h.y);
			__nv_bfloat162 p1 = __floats2bfloat162_rn(h.z, h.w);
			uint2 out2;

			out2.x = *(unsigned *)&p0;
			out2.y = *(unsigned *)&p1;
			((uint2 *)hid16)[i] = out2;
		}
	}
}

/*
** dg = dh u s (1 + g (1 - s)), du = dh g s, with s = sigmoid(g): the two
** halves of dpre, plus their BF16 twin when dp16 is set.
*/
__global__ static void swiglu_bwd_kernel(ann_real *dpre, __nv_bfloat16 *dp16,
	const ann_real *dh, const ann_real *pre, int rows, int ff)
{
	const size_t n = (size_t)rows * (size_t)ff;
	size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	const size_t stride = (size_t)gridDim.x * blockDim.x;

	for (; i < n; i += stride) {
		const size_t r = i / (size_t)ff;
		const int j = (int)(i - r * (size_t)ff);
		const size_t o = r * 2 * (size_t)ff + j;
		const float g = pre[o];
		const float u = pre[o + ff];
		const float d = dh[i];
		const float s = 1.0f / (1.0f + expf(-g));
		const float dg = d * u * s * (1.0f + g * (1.0f - s));
		const float du = d * g * s;

		dpre[o] = dg;
		dpre[o + ff] = du;
		if (dp16) {
			dp16[o] = __float2bfloat16(dg);
			dp16[o + ff] = __float2bfloat16(du);
		}
	}
}

/*
** Vectorized float4 SwiGLU backward with fused deterministic db1 column sum.
** Block (8, 32): 8 threads x 4 cols = 32 cols (128B cache line) per block,
** 32 threads striding rows and reducing in shared memory (zero atomics).
*/
__global__ static void swiglu_bwd_vec4_db1_kernel(ann_real *dpre,
	__nv_bfloat16 *dp16, const ann_real *dh, const ann_real *pre,
	ann_real *db1, int rows, int ff)
{
	__shared__ float4 sh_g[32][8];
	__shared__ float4 sh_u[32][8];
	const int ff4 = ff >> 2;
	const int tx = threadIdx.x;
	const int ty = threadIdx.y;
	const int j4 = blockIdx.x * 8 + tx;
	float4 sg = make_float4(0.f, 0.f, 0.f, 0.f);
	float4 su = make_float4(0.f, 0.f, 0.f, 0.f);
	int r;

	if (j4 < ff4) {
		for (r = ty; r < rows; r += 32) {
			const size_t o4 = (size_t)r * 2 * (size_t)ff4 + (size_t)j4;
			const size_t h4 = (size_t)r * (size_t)ff4 + (size_t)j4;
			float4 g = ((const float4 *)pre)[o4];
			float4 u = ((const float4 *)pre)[o4 + ff4];
			float4 d = ((const float4 *)dh)[h4];
			float4 dg, du;
			float sx = 1.0f / (1.0f + expf(-g.x));
			float sy = 1.0f / (1.0f + expf(-g.y));
			float sz = 1.0f / (1.0f + expf(-g.z));
			float sw = 1.0f / (1.0f + expf(-g.w));

			dg.x = d.x * u.x * sx * (1.0f + g.x * (1.0f - sx));
			dg.y = d.y * u.y * sy * (1.0f + g.y * (1.0f - sy));
			dg.z = d.z * u.z * sz * (1.0f + g.z * (1.0f - sz));
			dg.w = d.w * u.w * sw * (1.0f + g.w * (1.0f - sw));
			du.x = d.x * g.x * sx;
			du.y = d.y * g.y * sy;
			du.z = d.z * g.z * sz;
			du.w = d.w * g.w * sw;
			((float4 *)dpre)[o4] = dg;
			((float4 *)dpre)[o4 + ff4] = du;
			if (dp16) {
				__nv_bfloat162 g0 = __floats2bfloat162_rn(dg.x, dg.y);
				__nv_bfloat162 g1 = __floats2bfloat162_rn(dg.z, dg.w);
				__nv_bfloat162 u0 = __floats2bfloat162_rn(du.x, du.y);
				__nv_bfloat162 u1 = __floats2bfloat162_rn(du.z, du.w);
				uint2 ug, uu;

				ug.x = *(unsigned *)&g0; ug.y = *(unsigned *)&g1;
				uu.x = *(unsigned *)&u0; uu.y = *(unsigned *)&u1;
				((uint2 *)dp16)[o4] = ug;
				((uint2 *)dp16)[o4 + ff4] = uu;
			}
			if (db1) {
				sg.x += dg.x; sg.y += dg.y; sg.z += dg.z; sg.w += dg.w;
				su.x += du.x; su.y += du.y; su.z += du.z; su.w += du.w;
			}
		}
	}
	if (!db1)
		return;
	sh_g[ty][tx] = sg;
	sh_u[ty][tx] = su;
	__syncthreads();
	for (int h = 16; h > 0; h >>= 1) {
		if (ty < h) {
			float4 bg = sh_g[ty + h][tx];
			float4 bu = sh_u[ty + h][tx];

			sh_g[ty][tx].x += bg.x; sh_g[ty][tx].y += bg.y;
			sh_g[ty][tx].z += bg.z; sh_g[ty][tx].w += bg.w;
			sh_u[ty][tx].x += bu.x; sh_u[ty][tx].y += bu.y;
			sh_u[ty][tx].z += bu.z; sh_u[ty][tx].w += bu.w;
		}
		__syncthreads();
	}
	if (ty == 0 && j4 < ff4) {
		float4 og = ((float4 *)db1)[j4];
		float4 ou = ((float4 *)(db1 + ff))[j4];
		float4 ag = sh_g[0][tx];
		float4 au = sh_u[0][tx];

		og.x += ag.x; og.y += ag.y; og.z += ag.z; og.w += ag.w;
		ou.x += au.x; ou.y += au.y; ou.z += au.z; ou.w += au.w;
		((float4 *)db1)[j4] = og;
		((float4 *)(db1 + ff))[j4] = ou;
	}
}

/* Grid for a grid-stride elementwise kernel over n items. */
static int swiglu_grid(size_t n)
{
	size_t b = (n + EW_BLOCK - 1) / EW_BLOCK;

	return b > 65535 ? 65535 : (int)b;
}

extern "C" int gpu_swiglu_fwd(ann_real *hidden, ann_real *pre,
	const ann_real *bias, int rows, int ff)
{
	OpScope _op(OP_ELEMWISE);
	ew_ref rh;
	ew_ref rp;
	ew_ref rb;
	act_bf16_slot *tw;
	size_t n;
	int bf16_only = 0;
	int vec4;
	int rc;
	int dn;

	if (!hidden || !pre || rows <= 0 || ff <= 0 || !gpu_available())
		return -1;
	n = (size_t)rows * (size_t)ff;
	/* BF16 batch training: W2 fwd + wgrad read only the BF16 twin of hidden. */
	tw = NULL;
	if (g_compute_prec == GPU_PREC_BF16 && g_sync_mode != GPU_SYNC_EAGER
	    && ln_bf16_on() && ew_is_dev(hidden)) {
		tw = act_bf16_reserve(hidden, (int)n);
		bf16_only = (tw != NULL);
	}
	pthread_mutex_lock(&g_ew_mu);
	if (ew_acquire(&rp, 0, pre, n * 2 * sizeof(ann_real), 1, bias != NULL)
	    != 0
	    || ew_acquire(&rh, 1, hidden, n * sizeof(ann_real), 0, 1) != 0
	    || (bias && ew_acquire_param(&rb, 2, bias,
	    (size_t)ff * 2 * sizeof(ann_real)) != 0)) {
		pthread_mutex_unlock(&g_ew_mu);
		if (bf16_only) {
			tw->live = 0;
			tw->bf16_only = 0;
		}
		return -1;
	}
	if (!tw && (void *)rh.dev == (void *)hidden)
		tw = act_bf16_slot_for(hidden, (int)n);
	if (tw && !bf16_only)
		tw->live = 0;
	vec4 = (ff & 3) == 0 && ((uintptr_t)rp.dev & 15) == 0
	    && (bf16_only || ((uintptr_t)rh.dev & 15) == 0)
	    && (!bias || ((uintptr_t)rb.dev & 15) == 0)
	    && (!tw || ((uintptr_t)tw->half & 7) == 0);
	if (vec4)
		swiglu_fwd_vec4_kernel<<<swiglu_grid(n >> 2), EW_BLOCK, 0, g_st>>>(
		    bf16_only ? NULL : rh.dev,
		    tw ? (__nv_bfloat16 *)tw->half : NULL, rp.dev,
		    bias ? rb.dev : NULL, rows, ff);
	else
		swiglu_fwd_kernel<<<swiglu_grid(n), EW_BLOCK, 0, g_st>>>(
		    bf16_only ? NULL : rh.dev,
		    tw ? (__nv_bfloat16 *)tw->half : NULL, rp.dev,
		    bias ? rb.dev : NULL, rows, ff);
	if (ew_launch_ok() != 0) {
		pthread_mutex_unlock(&g_ew_mu);
		if (bf16_only) {
			tw->live = 0;
			tw->bf16_only = 0;
		}
		return -1;
	}
	g_swiglu_launches++;
	if (tw)
		tw->live = 1;
	dn = 0;
	if ((rc = ew_release(&rh)) < 0 || (dn |= rc, rc = ew_release(&rp)) < 0) {
		pthread_mutex_unlock(&g_ew_mu);
		return -1;
	}
	dn |= rc;
	rc = ew_finish_sync(dn) == 0 ? 0 : -1;
	pthread_mutex_unlock(&g_ew_mu);
	return rc;
}

extern "C" int gpu_swiglu_bwd_db1(ann_real *dpre, const ann_real *dh,
	const ann_real *pre, ann_real *db1, int rows, int ff)
{
	OpScope _op(OP_ELEMWISE);
	ew_ref rd;
	ew_ref rh;
	ew_ref rp;
	colsum_acc *acc = NULL;
	void *twin;
	size_t n;
	int vec4;
	int rc;

	if (!dpre || !dh || !pre || rows <= 0 || ff <= 0 || !gpu_available())
		return -1;
	n = (size_t)rows * (size_t)ff;
	if (db1 && (ff & 3) != 0)
		return -1;	/* fused db1 requires the vec4 kernel */
	/*
	** BF16 mode, device dpre: reserve its gradient twin, keyed on dpre
	** like gpu_ffn_relu_bwd_fused keys dh, so the W1 wgrad peeks it and
	** the dgrad takes it instead of converting 2 ff columns twice. Not
	** under --fp8, like the fused ReLU backward: those GEMMs quantise G
	** themselves.
	*/
	twin = NULL;
	if (g_compute_prec == GPU_PREC_BF16 && !g_fp8_fwd && ew_is_dev(dpre)
	    && twin_emit_on()) {
		pthread_mutex_lock(&g_gemm_mu);
		twin = grad_twin_reserve(dpre, n * 2);
		pthread_mutex_unlock(&g_gemm_mu);
	}
	pthread_mutex_lock(&g_ew_mu);
	if (ew_acquire(&rd, 0, dpre, n * 2 * sizeof(ann_real), 0, 1) != 0
	    || ew_acquire(&rh, 1, dh, n * sizeof(ann_real), 1, 0) != 0
	    || ew_acquire(&rp, 2, pre, n * 2 * sizeof(ann_real), 1, 0) != 0
	    || (db1 && !(acc = colsum_acc_get(db1, 2 * ff)))) {
		pthread_mutex_unlock(&g_ew_mu);
		if (twin) {
			pthread_mutex_lock(&g_gemm_mu);
			grad_twin_forget(dpre);
			pthread_mutex_unlock(&g_gemm_mu);
		}
		return -1;
	}
	vec4 = (ff & 3) == 0 && ((uintptr_t)rd.dev & 15) == 0
	    && ((uintptr_t)rh.dev & 15) == 0 && ((uintptr_t)rp.dev & 15) == 0
	    && (!twin || ((uintptr_t)twin & 7) == 0)
	    && (!acc || ((uintptr_t)acc->dev & 15) == 0);
	if (db1 && !vec4) {
		pthread_mutex_unlock(&g_ew_mu);
		if (twin) {
			pthread_mutex_lock(&g_gemm_mu);
			grad_twin_forget(dpre);
			pthread_mutex_unlock(&g_gemm_mu);
		}
		return -1;
	}
	if (vec4) {
		dim3 blk(8, 32, 1);
		int gx = ((ff >> 2) + 7) / 8;

		swiglu_bwd_vec4_db1_kernel<<<gx, blk, 0, g_st>>>(rd.dev,
		    (__nv_bfloat16 *)twin, rh.dev, rp.dev,
		    acc ? acc->dev : NULL, rows, ff);
	} else
		swiglu_bwd_kernel<<<swiglu_grid(n), EW_BLOCK, 0, g_st>>>(rd.dev,
		    (__nv_bfloat16 *)twin, rh.dev, rp.dev, rows, ff);
	if (ew_launch_ok() != 0) {
		pthread_mutex_unlock(&g_ew_mu);
		if (twin) {
			pthread_mutex_lock(&g_gemm_mu);
			grad_twin_forget(dpre);
			pthread_mutex_unlock(&g_gemm_mu);
		}
		return -1;
	}
	if (acc)
		acc->dirty = 1;
	g_swiglu_launches++;
	if ((rc = ew_release(&rd)) < 0) {
		pthread_mutex_unlock(&g_ew_mu);
		if (twin) {
			pthread_mutex_lock(&g_gemm_mu);
			grad_twin_forget(dpre);
			pthread_mutex_unlock(&g_gemm_mu);
		}
		return -1;
	}
	rc = ew_finish_sync(rc) == 0 ? 0 : -1;
	pthread_mutex_unlock(&g_ew_mu);
	return rc;
}

extern "C" int gpu_swiglu_bwd(ann_real *dpre, const ann_real *dh,
	const ann_real *pre, int rows, int ff)
{
	return gpu_swiglu_bwd_db1(dpre, dh, pre, NULL, rows, ff);
}

extern "C" long gpu_swiglu_launches(void)
{
	return g_swiglu_launches;
}
