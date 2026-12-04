/*
**	Position-wise feed-forward block + backward
**
**	ReLU (legacy):  y = ReLU(x W1 + b1) W2 + b2, W1 is D x D_FF.
**	SwiGLU:         y = (SiLU(x Wg + bg) * (x Wu + bu)) W2 + b2, with gate
**	                and up fused in w1 (D x 2 D_FF: columns [0, D_FF) the
**	                gate, [D_FF, 2 D_FF) the up) so one GEMM computes both.
*/
#ifndef FFN_H__
#define FFN_H__

#include "lm_config.h"
#include "mat.h"
#include "vec.h"

typedef struct	ffn {
	mat	*w1;	/* D x D_FF (ReLU) or D x 2 D_FF (SwiGLU: gate | up) */
	vec	*b1;	/* D_FF or 2 D_FF, like the columns of w1 */
	mat	*w2;
	vec	*b2;
	mat	*dw1;
	vec	*db1;
	mat	*dw2;
	vec	*db2;
	int	swiglu;	/* copied from lm_arch_cur at create time */
} ffn;

/*
** pre_act: the fallback ReLU paths keep x W1 + b1 there (T x D_FF); SwiGLU
** always keeps it (T x 2 D_FF, gate | up) for the backward. Allocated on
** first use with the width of the ffn that runs.
*/
typedef struct	ffn_cache {
	mat	*x_in;
	int	x_in_alias;	/* x_in points at the caller's input, not owned */
	mat	*pre_act;
	mat	*hidden;
	int	T;
} ffn_cache;

ffn	*ffn_create(void);
void	ffn_free(ffn **f);
void	ffn_zero_grad(ffn *f);
int	ffn_forward(mat *x, const ffn *f);
int	ffn_forward_cache(mat *out, const mat *x, ffn *f, ffn_cache *c);
/* Same with the block residual fused into the W2 GEMM (res may be NULL). */
int	ffn_forward_cache_res(mat *out, const mat *x, ffn *f, ffn_cache *c,
		const mat *res);
int	ffn_backward(mat *dx, const mat *dout, ffn *f, const ffn_cache *c);

ffn_cache	*ffn_cache_create(int T);
void		ffn_cache_free(ffn_cache **c);

#endif
