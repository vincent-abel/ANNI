/*
**	LM weight (+ optional Adam) binary serialization
*/
#ifndef LM_SERIALIZE_H__
#define LM_SERIALIZE_H__

#include "lm.h"
#include "lm_adam.h"

#define LM_MAGIC	0x46434D4CUL	/* LMCF: float (ann_real) checkpoints */
#define LM_MAGIC_F64	0x4B434D4CUL	/* LMCK: legacy double (rejected) */
#define LM_MAGIC_BPE	0x56434D4CUL	/* LMCV: float + embedded BPE merge table */
#define LM_MAGIC_TIED	0x54434D4CUL	/* LMCT: LMCV without the embedding table */
/*
** LMCA: optional block-recipe prefix, written before the usual magic when the
** model is not the legacy recipe (lm_arch_cur): i32 version (1), i32 count n,
** n i32 flags (rmsnorm, swiglu, rope, qk_norm, final_norm), f32 rope_theta.
** Legacy models are written without it, byte for byte as before.
*/
#define LM_MAGIC_ARCH	0x41434D4CUL	/* LMCA */
#define LM_ARCH_VERSION	1
#define LM_ARCH_NFLAGS	5

int	lm_save(const lm *model, const char *path);
lm	*lm_load(const char *path);
int	lm_save_checkpoint(const lm *model, const lm_adam *opt,
		int epoch, int step, const char *path);
lm	*lm_load_checkpoint(const char *path, lm_adam **opt_out,
		int *epoch_out, int *step_out);
/*
** Average weights of n models into *out (fresh lm). Same architecture required.
** Adam state is not merged. Returns 0 on success.
*/
int	lm_merge_average(lm *const *models, int n, lm **out);
/* Weights-only or checkpoint (Adam discarded). */
lm	*lm_load_any(const char *path);

#endif
