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
		hidden[i] = h;
		if (hid16)
			hid16[i] = __float2bfloat16(h);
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
	int rc;
	int dn;

	if (!hidden || !pre || rows <= 0 || ff <= 0 || !gpu_available())
		return -1;
	n = (size_t)rows * (size_t)ff;
	pthread_mutex_lock(&g_ew_mu);
	if (ew_acquire(&rp, 0, pre, n * 2 * sizeof(ann_real), 1, bias != NULL)
	    != 0
	    || ew_acquire(&rh, 1, hidden, n * sizeof(ann_real), 0, 1) != 0
	    || (bias && ew_acquire_param(&rb, 2, bias,
	    (size_t)ff * 2 * sizeof(ann_real)) != 0)) {
		pthread_mutex_unlock(&g_ew_mu);
		return -1;
	}
	/* Twin only for a device hidden: the key must be what the GEMM sees. */
	tw = (void *)rh.dev == (void *)hidden
	    ? act_bf16_slot_for(hidden, (int)n) : NULL;
	if (tw)
		tw->live = 0;
	swiglu_fwd_kernel<<<swiglu_grid(n), EW_BLOCK, 0, g_st>>>(rh.dev,
	    tw ? (__nv_bfloat16 *)tw->half : NULL, rp.dev,
	    bias ? rb.dev : NULL, rows, ff);
	if (ew_launch_ok() != 0) {
		pthread_mutex_unlock(&g_ew_mu);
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

extern "C" int gpu_swiglu_bwd(ann_real *dpre, const ann_real *dh,
	const ann_real *pre, int rows, int ff)
{
	OpScope _op(OP_ELEMWISE);
	ew_ref rd;
	ew_ref rh;
	ew_ref rp;
	void *twin;
	size_t n;
	int rc;

	if (!dpre || !dh || !pre || rows <= 0 || ff <= 0 || !gpu_available())
		return -1;
	n = (size_t)rows * (size_t)ff;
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
	    || ew_acquire(&rp, 2, pre, n * 2 * sizeof(ann_real), 1, 0) != 0) {
		pthread_mutex_unlock(&g_ew_mu);
		if (twin) {
			pthread_mutex_lock(&g_gemm_mu);
			grad_twin_forget(dpre);
			pthread_mutex_unlock(&g_gemm_mu);
		}
		return -1;
	}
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

extern "C" long gpu_swiglu_launches(void)
{
	return g_swiglu_launches;
}
