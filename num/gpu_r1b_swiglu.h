/*
** run1b seam: SwiGLU kernels (worker 02, R1B3).
** Included at the end of gpu.h (C linkage). Declarations only.
**
** pre is the fused W1 GEMM output, rows x (2 ff): columns [0, ff) the gate
** g, [ff, 2 ff) the up u. Pointers are mat_compute_ptr results: device
** buffers are used in place, host ones are staged (tests, fallbacks).
*/
#ifndef GPU_R1B_SWIGLU_H__
#define GPU_R1B_SWIGLU_H__

/*
** hidden (rows x ff) = SiLU(g) * u. When pre already holds the bias, pass
** bias NULL; else bias (2 ff, host vector) is added to pre first, in place.
** Publishes the BF16 twin of a device hidden for the W2 GEMM. -1 = no GPU.
*/
int	gpu_swiglu_fwd(ann_real *hidden, ann_real *pre, const ann_real *bias,
		int rows, int ff);
/*
** dpre (rows x 2 ff) from dh (rows x ff) and pre: dg = dh u SiLU'(g),
** du = dh SiLU(g). In BF16 mode a device dpre also gets its BF16 gradient
** twin (the W1 wgrad and dgrad GEMMs read it instead of converting).
** -1 = no GPU.
*/
int	gpu_swiglu_bwd(ann_real *dpre, const ann_real *dh, const ann_real *pre,
		int rows, int ff);
/* Same, with db1 (2 ff, host vector) column-sum accumulated on device. */
int	gpu_swiglu_bwd_db1(ann_real *dpre, const ann_real *dh,
		const ann_real *pre, ann_real *db1, int rows, int ff);
/* Kernel launches so far (tests check that the GPU path really ran). */
long	gpu_swiglu_launches(void);

#endif
