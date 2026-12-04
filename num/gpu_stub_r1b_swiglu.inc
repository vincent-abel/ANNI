/*
** run1b seam: SwiGLU kernels (worker 02, R1B3), CPU-only build.
** Included at the end of gpu_stub.c: stubs for gpu_r1b_swiglu.h (report failure).
*/
int gpu_swiglu_fwd(ann_real *hidden, ann_real *pre, const ann_real *bias,
	int rows, int ff)
{
	(void)hidden;
	(void)pre;
	(void)bias;
	(void)rows;
	(void)ff;
	return -1;
}

int gpu_swiglu_bwd(ann_real *dpre, const ann_real *dh, const ann_real *pre,
	int rows, int ff)
{
	(void)dpre;
	(void)dh;
	(void)pre;
	(void)rows;
	(void)ff;
	return -1;
}

int gpu_swiglu_bwd_db1(ann_real *dpre, const ann_real *dh, const ann_real *pre,
	ann_real *db1, int rows, int ff)
{
	(void)dpre;
	(void)dh;
	(void)pre;
	(void)db1;
	(void)rows;
	(void)ff;
	return -1;
}

long gpu_swiglu_launches(void)
{
	return 0;
}
