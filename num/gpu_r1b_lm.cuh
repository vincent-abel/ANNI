/*
** run1b seam: final norm and z-loss kernels (worker 06, R1B3/R1B7), CUDA side.
** Included at the end of gpu_cuda.cu. gpu.h (and so gpu_r1b_lm.h) is included
** there inside extern "C"; define the functions it declares with extern "C".
*/

/*
** Final norm forward with an FP32 output. gpu_layernorm_forward_ex writes
** only the BF16 twin of its output in BF16 batch training (its readers are
** GEMMs), but the final norm's output is read in FP32 (the packed head
** gathers its rows; host code reads lm_cache.hidden). Same kernel, no
** BF16-only output; in BF16 mode the twin is then republished so a GEMM
** that reads the buffer directly (the B = 1 head) never sees a stale one.
*/
extern "C" int gpu_r1b_ln_forward_fp32(ann_real *y, const ann_real *x,
	const ann_real *gamma, const ann_real *beta, ann_real *x_hat,
	ann_real *mean, ann_real *inv_std, int T, int d, double eps)
{
	OpScope _op(OP_LN_FWD);
	int rc;

	if (!y || !x || T <= 0 || d <= 0 || !gpu_available() || !ew_is_dev(y))
		return -1;
	pthread_mutex_lock(&g_ew_mu);
	rc = gpu_layernorm_forward_ex_locked(y, x, gamma, beta, x_hat, mean,
	    inv_std, T, d, eps, NULL);
	pthread_mutex_unlock(&g_ew_mu);
	if (rc == 0 && g_compute_prec == GPU_PREC_BF16)
		act_bf16_publish(y, T * d);
	return rc;
}

/*
** Same for an RMSNorm final norm (lm_arch_cur.rmsnorm): gpu_rms_forward
** also writes only the BF16 twin in BF16 batch training. inv_rms is stored
** where the RMSNorm path of layernorm.c keeps it (ln_cache.inv_std).
*/
extern "C" int gpu_r1b_rms_forward_fp32(ann_real *y, const ann_real *x,
	const ann_real *gamma, ann_real *x_hat, ann_real *inv_rms, int T, int d,
	double eps)
{
	OpScope _op(OP_LN_FWD);
	int rc;

	if (!y || !x || T <= 0 || d <= 0 || !gpu_available() || !ew_is_dev(y))
		return -1;
	pthread_mutex_lock(&g_ew_mu);
	rc = gpu_rms_forward_locked(y, x, gamma, x_hat, inv_rms, T, d, eps,
	    NULL);
	pthread_mutex_unlock(&g_ew_mu);
	if (rc == 0 && g_compute_prec == GPU_PREC_BF16)
		act_bf16_publish(y, T * d);
	return rc;
}

/*
** z-loss head pass, one block per row: the max / sum reductions of
** softmax_rows_kernel give lse = m + log s, then each thread rewrites its own
** columns as p (1 + 2 coef lse) - onehot. The CE of the target is the one of
** ce_onehot_ce_kernel (-log of the clamped probability); thread 0 adds lse^2
** for the z sum. Masked rows (tgt out of range) are zeroed: no loss, no
** gradient.
*/
__global__ static void r1b_ce_zloss_kernel(ann_real *x, const int *tgt, int V,
	float two_coef, float *ce_sum, float *z_sum)
{
	__shared__ ann_real sh[EW_BLOCK];
	ann_real *row = x + (size_t)blockIdx.x * (size_t)V;
	const int t = tgt[blockIdx.x];
	ann_real m = -INFINITY;
	ann_real s = 0.0f;
	float lse;
	float g;
	float inv;
	int j;

	if (t < 0 || t >= V) {
		for (j = threadIdx.x; j < V; j += blockDim.x)
			row[j] = 0.0f;
		return;
	}
	for (j = threadIdx.x; j < V; j += blockDim.x)
		if (row[j] > m)
			m = row[j];
	m = ew_block_max(m, sh);
	for (j = threadIdx.x; j < V; j += blockDim.x)
		s += expf(row[j] - m);
	s = ew_block_sum(s, sh);
	lse = m + logf(s);
	inv = 1.0f / s;
	g = 1.0f + two_coef * lse;
	for (j = threadIdx.x; j < V; j += blockDim.x) {
		float p = expf(row[j] - m) * inv;
		float d = p * g;

		if (j == t) {
			float pc = p < 1e-12f ? 1e-12f : p;

			atomicAdd(ce_sum, -logf(pc));
			d -= 1.0f;
		}
		row[j] = d;
	}
	if (threadIdx.x == 0)
		atomicAdd(z_sum, lse * lse);
}

/*
** Fused BF16 z-loss head (any V, including V = 100k): 2-pass online softmax
** with optional bias add, CE + z-loss sums, and lockstep in-place BF16 delta
** write over the row's first half (stride 2*V BF16 elems). Because
** 2*(base + blockDim.x) <= 4*base for every base >= blockDim.x, a
** __syncthreads() between load and store in each chunk is race-free without
** holding the row in registers. db_head is summed afterwards without atomics.
*/
__global__ static void r1b_ce_zloss_bf16_kernel(ann_real *x, const int *tgt,
	int V, float two_coef, const ann_real *bias, float *ce_sum,
	float *z_sum)
{
	__shared__ ann_real sh[EW_BLOCK];
	ann_real *row = x + (size_t)blockIdx.x * (size_t)V;
	__nv_bfloat16 *drow = (__nv_bfloat16 *)row;
	const int t = tgt[blockIdx.x];
	float m = -INFINITY;
	float s = 0.0f;
	float m_blk;
	float lse;
	float inv;
	float g;
	int base;

	if (t < 0 || t >= V) {
		for (base = 0; base < V; base += blockDim.x) {
			int j = base + threadIdx.x;

			if (j < V)
				drow[j] = __float2bfloat16_rn(0.0f);
		}
		return;
	}
	/* Pass 1: online max + sum of exp in one read of the row. */
	for (base = 0; base < V; base += blockDim.x) {
		int j = base + threadIdx.x;

		if (j < V) {
			float v = bias ? row[j] + bias[j] : row[j];

			if (v > m) {
				s = s * expf(m - v) + 1.0f;
				m = v;
			} else {
				s += expf(v - m);
			}
		}
	}
	m_blk = ew_block_max(m, sh);
	s = s * expf(m - m_blk);
	s = ew_block_sum(s, sh);
	lse = m_blk + logf(s);
	inv = 1.0f / s;
	g = 1.0f + two_coef * lse;
	/* Pass 2: compute delta and write BF16 delta in lockstep. */
	for (base = 0; base < V; base += blockDim.x) {
		int j = base + threadIdx.x;
		float d = 0.0f;

		if (j < V) {
			float v = bias ? row[j] + bias[j] : row[j];
			float p = expf(v - m_blk) * inv;

			d = p * g;
			if (j == t) {
				float pc = p < 1e-12f ? 1e-12f : p;

				atomicAdd(ce_sum, -logf(pc));
				d -= 1.0f;
			}
		}
		__syncthreads();
		if (j < V)
			drow[j] = __float2bfloat16_rn(d);
	}
	if (threadIdx.x == 0)
		atomicAdd(z_sum, lse * lse);
}

/*
** Coalesced, atomic-free column sum of the in-place BF16 delta (stride 2*V
** BF16 elems) into db[0..V). Replaces rows*V contended atomicAdds on db_head.
*/
__global__ static void r1b_col_sum_bf16_add_kernel(ann_real *db,
	const __nv_bfloat16 *d_bf16, int rows, int V)
{
	int j = blockIdx.x * blockDim.x + threadIdx.x;
	size_t stride = (size_t)V * 2u;
	float acc = 0.0f;
	int r;

	if (j >= V)
		return;
	for (r = 0; r < rows; r++)
		acc += __bfloat162float(d_bf16[(size_t)r * stride + (size_t)j]);
	db[j] += acc;
}

static float *g_r1b_z_dev;
static float *g_r1b_z_pin;
static int g_r1b_z_ok;	/* a z sum was mirrored to g_r1b_z_pin */

extern "C" int gpu_r1b_ce_zloss(ann_real *logits, const int *tgt, int rows,
	int V, double coef, ann_real *db_host, double *mean_ce)
{
	OpScope _op(OP_CE);
	static ann_real *s_db_dev;
	static ann_real *s_db_host;
	static size_t s_db_cap;
	static h2d_stage s_tgt;
	ew_ref rt;
	size_t need_db;
	int capturing;
	int j;

	if (!logits || !tgt || !db_host || rows <= 0 || V <= 0 || coef <= 0.0
	    || !gpu_available() || !ew_is_dev(logits))
		return -1;
	need_db = (size_t)V * sizeof(ann_real);
	capturing = stream_is_capturing();
	pthread_mutex_lock(&g_ew_mu);
	/* Buffers come from the first (uncaptured) call: none is made in a capture. */
	if (!g_ce_dev || !g_ce_host_pinned || !g_r1b_z_dev || !g_r1b_z_pin
	    || s_db_cap < need_db) {
		if (capturing)
			goto early;
		if (!g_ce_dev && cudaMalloc((void **)&g_ce_dev, sizeof(float))
		    != cudaSuccess) {
			g_ce_dev = NULL;
			goto early;
		}
		if (!g_ce_host_pinned
		    && cudaHostAlloc((void **)&g_ce_host_pinned, sizeof(float),
		    cudaHostAllocDefault) != cudaSuccess) {
			g_ce_host_pinned = NULL;
			goto early;
		}
		if (!g_r1b_z_dev && cudaMalloc((void **)&g_r1b_z_dev,
		    sizeof(float)) != cudaSuccess) {
			g_r1b_z_dev = NULL;
			goto early;
		}
		if (!g_r1b_z_pin
		    && cudaHostAlloc((void **)&g_r1b_z_pin, sizeof(float),
		    cudaHostAllocDefault) != cudaSuccess) {
			g_r1b_z_pin = NULL;
			goto early;
		}
		if (s_db_cap < need_db) {
			if (s_db_dev)
				cudaFree(s_db_dev);
			free(s_db_host);
			s_db_dev = NULL;
			s_db_host = NULL;
			s_db_cap = 0;
			if (cudaMalloc((void **)&s_db_dev, need_db) != cudaSuccess) {
				s_db_dev = NULL;
				goto early;
			}
			s_db_host = (ann_real *)malloc(need_db);
			if (!s_db_host)
				goto early;
			s_db_cap = need_db;
		}
	}
	/* Device targets (staged ids) as they are; host ones go up pinned. */
	if (ew_is_dev(tgt))
		rt.dev = (ann_real *)tgt;
	else if (capturing)
		goto early;
	else {
		size_t nbt = (size_t)rows * sizeof(int);

		rt.dev = (ann_real *)h2d_stage_put(&s_tgt, tgt, nbt);
		if (!rt.dev && ew_acquire(&rt, 1, tgt, nbt, 1, 0) != 0)
			goto early;
	}
	cudaMemsetAsync(g_ce_dev, 0, sizeof(float), g_st);
	cudaMemsetAsync(g_r1b_z_dev, 0, sizeof(float), g_st);
	cudaMemsetAsync(s_db_dev, 0, need_db, g_st);
	r1b_ce_zloss_kernel<<<rows, ew_block_for(V), 0, g_st>>>(logits,
	    (const int *)rt.dev, V, (float)(2.0 * coef), g_ce_dev, g_r1b_z_dev);
	if (ew_launch_ok() != 0)
		goto late;
	/* db column sums of the final delta, in the fixed order of col_sum_tiled_run. */
	col_sum_tiled_run(s_db_dev, logits, NULL, rows, V);
	if (ew_launch_ok() != 0)
		goto late;
	/* Mirror both sums to pinned host: a graph replay updates them too. */
	if (cudaMemcpyAsync(g_ce_host_pinned, g_ce_dev, sizeof(float),
	    cudaMemcpyDeviceToHost, g_st) != cudaSuccess
	    || cudaMemcpyAsync(g_r1b_z_pin, g_r1b_z_dev, sizeof(float),
	    cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
		goto late;
	g_ce_last_rows = rows;
	g_r1b_z_ok = 1;
	if (g_graph_mode) {
		/* db_head accumulates on the device (flushed by gpu_device_sync). */
		colsum_acc *acc = colsum_acc_get(db_host, V);

		if (!acc)
			goto late;
		vec_acc_kernel<<<(V + EW_BLOCK - 1) / EW_BLOCK, EW_BLOCK, 0,
		    g_st>>>(acc->dev, s_db_dev, V);
		if (ew_launch_ok() != 0)
			goto late;
		acc->dirty = 1;
	} else if (!capturing) {
		if (cudaMemcpyAsync(s_db_host, s_db_dev, need_db,
		    cudaMemcpyDeviceToHost, g_st) != cudaSuccess
		    || cudaStreamSynchronize(g_st) != cudaSuccess)
			goto late;
		for (j = 0; j < V; j++)
			db_host[j] += s_db_host[j];
	}
	if (mean_ce && !capturing) {
		if (cudaStreamSynchronize(g_st) != cudaSuccess)
			goto late;
		*mean_ce = (double)(*g_ce_host_pinned) / (double)rows;
	}
	if (ew_finish_sync(0) != 0)
		goto late;
	pthread_mutex_unlock(&g_ew_mu);
	{
		static int reported;

		if (!reported++)
			fprintf(stderr, "[lm] z-loss head: softmax, CE, delta and z term in one kernel\n");
	}
	return 0;
early:
	pthread_mutex_unlock(&g_ew_mu);
	return -1;
late:
	pthread_mutex_unlock(&g_ew_mu);
	return -2;
}

extern "C" int gpu_r1b_ce_zloss_bf16(ann_real *logits, const int *tgt,
	int rows, int V, double coef, const ann_real *bias, ann_real *db_host,
	double *mean_ce)
{
	OpScope _op(OP_CE);
	static int on = -1;
	static h2d_stage s_tgt;
	ew_ref rt;
	ew_ref rb;
	colsum_acc *acc;
	size_t need_db;
	size_t n;
	int capturing;

	if (on < 0) {
		const char *ev = getenv("ANN_CE_BF16");

		on = (ev && ev[0] == '0') ? 0 : 1;
	}
	if (!on || !logits || !tgt || !db_host || rows <= 0 || V <= 0
	    || coef <= 0.0 || !gpu_available() || g_compute_prec != GPU_PREC_BF16
	    || g_sync_mode == GPU_SYNC_EAGER
	    || !ew_is_dev(logits))
		return -1;
	n = (size_t)rows * (size_t)V;
	if (n > (size_t)0x7fffffff)
		return -1;
	need_db = (size_t)V * sizeof(ann_real);
	capturing = stream_is_capturing();
	pthread_mutex_lock(&g_ew_mu);
	if (!g_ce_dev || !g_ce_host_pinned || !g_r1b_z_dev || !g_r1b_z_pin) {
		if (capturing)
			goto bf_early;
		if (!g_ce_dev && cudaMalloc((void **)&g_ce_dev, sizeof(float))
		    != cudaSuccess) {
			g_ce_dev = NULL;
			goto bf_early;
		}
		if (!g_ce_host_pinned
		    && cudaHostAlloc((void **)&g_ce_host_pinned, sizeof(float),
		    cudaHostAllocDefault) != cudaSuccess) {
			g_ce_host_pinned = NULL;
			goto bf_early;
		}
		if (!g_r1b_z_dev && cudaMalloc((void **)&g_r1b_z_dev,
		    sizeof(float)) != cudaSuccess) {
			g_r1b_z_dev = NULL;
			goto bf_early;
		}
		if (!g_r1b_z_pin
		    && cudaHostAlloc((void **)&g_r1b_z_pin, sizeof(float),
		    cudaHostAllocDefault) != cudaSuccess) {
			g_r1b_z_pin = NULL;
			goto bf_early;
		}
	}
	if (ew_is_dev(tgt))
		rt.dev = (ann_real *)tgt;
	else if (capturing)
		goto bf_early;
	else {
		size_t nbt = (size_t)rows * sizeof(int);

		rt.dev = (ann_real *)h2d_stage_put(&s_tgt, tgt, nbt);
		if (!rt.dev && ew_acquire(&rt, 1, tgt, nbt, 1, 0) != 0)
			goto bf_early;
	}
	rb.dev = NULL;
	if (bias && ew_acquire_param(&rb, 2, bias, need_db) != 0)
		goto bf_early;
	acc = colsum_acc_get(db_host, V);
	if (!acc)
		goto bf_early;
	cudaMemsetAsync(g_ce_dev, 0, sizeof(float), g_st);
	cudaMemsetAsync(g_r1b_z_dev, 0, sizeof(float), g_st);
	r1b_ce_zloss_bf16_kernel<<<rows, ew_block_for(V), 0, g_st>>>(logits,
	    (const int *)rt.dev, V, (float)(2.0 * coef), rb.dev, g_ce_dev,
	    g_r1b_z_dev);
	if (ew_launch_ok() != 0)
		goto bf_late;
	r1b_col_sum_bf16_add_kernel<<<(V + EW_BLOCK - 1) / EW_BLOCK, EW_BLOCK,
	    0, g_st>>>(acc->dev, (const __nv_bfloat16 *)logits, rows, V);
	if (ew_launch_ok() != 0)
		goto bf_late;
	acc->dirty = 1;
	if (cudaMemcpyAsync(g_ce_host_pinned, g_ce_dev, sizeof(float),
	    cudaMemcpyDeviceToHost, g_st) != cudaSuccess
	    || cudaMemcpyAsync(g_r1b_z_pin, g_r1b_z_dev, sizeof(float),
	    cudaMemcpyDeviceToHost, g_st) != cudaSuccess)
		goto bf_late;
	g_ce_last_rows = rows;
	g_r1b_z_ok = 1;
	if (mean_ce && !capturing) {
		if (cudaStreamSynchronize(g_st) != cudaSuccess)
			goto bf_late;
		*mean_ce = (double)(*g_ce_host_pinned) / (double)rows;
	}
	if (ew_finish_sync(0) != 0)
		goto bf_late;
	pthread_mutex_unlock(&g_ew_mu);
	pthread_mutex_lock(&g_gemm_mu);
	g_grad_twin[GRAD_TWIN_INPLACE].half = (void *)logits;
	g_grad_twin[GRAD_TWIN_INPLACE].cap = 0;
	g_grad_twin[GRAD_TWIN_INPLACE].src = logits;
	g_grad_twin[GRAD_TWIN_INPLACE].n = n;
	g_grad_twin[GRAD_TWIN_INPLACE].ld = 2 * V;
	g_ce_inplace_used = 0;
	pthread_mutex_unlock(&g_gemm_mu);
	{
		static int reported;

		if (!reported++)
			fprintf(stderr, "[lm] z-loss head: bias, online softmax, CE, z term and BF16 delta in one kernel\n");
	}
	return 0;
bf_early:
	pthread_mutex_unlock(&g_ew_mu);
	return -1;
bf_late:
	pthread_mutex_unlock(&g_ew_mu);
	return -2;
}

extern "C" int gpu_r1b_z_fetch_sum(double *z_sum)
{
	if (!z_sum || !g_r1b_z_ok || !g_r1b_z_pin || stream_is_capturing())
		return -1;
	if (cudaStreamSynchronize(g_st) != cudaSuccess)
		return -1;
	*z_sum = (double)(*g_r1b_z_pin);
	return 0;
}
