/*
** run1b seam: RoPE and QK-norm kernels (worker 03, R1B3), CPU-only build.
** Included at the end of gpu_stub.c: stubs for gpu_r1b_rope.h (report failure).
*/
void gpu_r1b_qk_slot_reset(const mat *q)
{
	(void)q;
}

int gpu_r1b_qk_fwd(mat *q, mat *k, mat *qk_r, int B, int T, int H, int dh,
	int qk_norm, int rope, float theta)
{
	(void)q;
	(void)k;
	(void)qk_r;
	(void)B;
	(void)T;
	(void)H;
	(void)dh;
	(void)qk_norm;
	(void)rope;
	(void)theta;
	return -1;
}

int gpu_r1b_qk_bwd(mat *dq, mat *dk, const mat *q, const mat *k,
	const mat *qk_r, int B, int T, int H, int dh, int qk_norm, int rope,
	float theta, int fa2)
{
	(void)dq;
	(void)dk;
	(void)q;
	(void)k;
	(void)qk_r;
	(void)B;
	(void)T;
	(void)H;
	(void)dh;
	(void)qk_norm;
	(void)rope;
	(void)theta;
	(void)fa2;
	return -1;
}
