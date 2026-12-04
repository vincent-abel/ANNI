/*
**	Language-model shape.
**
**	D, heads, FF and blocks are runtime values: a checkpoint carries its
**	own shape and lm_load sets it, and a new model takes it from
**	lm_shape_set (the --d-model / --heads / --d-ff / --blocks options).
**	The LM_* names below read the current shape, so code that used the
**	old compile-time macros works unchanged.
**
**	One shape per process: the first lm_create freezes it, so buffers
**	sized for one shape are never reused by another.
**
**	-DLM_DEFAULT_D_MODEL=... and friends set the default shape (make test
**	builds a small LM that way).
*/
#ifndef LM_CONFIG_H__
#define LM_CONFIG_H__

#if defined(LM_D_MODEL) || defined(LM_N_HEADS) || defined(LM_D_FF) \
    || defined(LM_N_BLOCKS)
# error "the shape is runtime now: use -DLM_DEFAULT_D_MODEL=... (and N_HEADS, D_FF, N_BLOCKS)"
#endif
#ifndef LM_DEFAULT_D_MODEL
# define LM_DEFAULT_D_MODEL	1024
#endif
#ifndef LM_DEFAULT_N_HEADS
# define LM_DEFAULT_N_HEADS	16
#endif
#ifndef LM_DEFAULT_D_FF
# define LM_DEFAULT_D_FF	4096
#endif
#ifndef LM_DEFAULT_N_BLOCKS
# define LM_DEFAULT_N_BLOCKS	12
#endif

/* The largest window of the build: a compile-time limit, not a shape. */
#ifndef LM_MAX_CTX
# define LM_MAX_CTX	2048
#endif
#define LM_BYTE_VOCAB	256

typedef struct	lm_shape {
	int	d_model;
	int	n_heads;
	int	d_ff;
	int	n_blocks;
} lm_shape;

extern lm_shape	lm_shape_cur;

#define LM_D_MODEL	(lm_shape_cur.d_model)
#define LM_N_HEADS	(lm_shape_cur.n_heads)
#define LM_D_HEAD	(lm_shape_cur.d_model / lm_shape_cur.n_heads)
#define LM_D_FF		(lm_shape_cur.d_ff)
#define LM_N_BLOCKS	(lm_shape_cur.n_blocks)

/*
** Set the shape for the models this process will create. Returns 0, or -1
** with a message on stderr when a value is invalid (D not a multiple of
** the heads, anything below 1) or when a model already
** froze a different shape. Setting the current shape again always works.
*/
int	lm_shape_set(int d_model, int n_heads, int d_ff, int n_blocks);
/* Called by lm_create: no lm_shape_set to another shape after this. */
void	lm_shape_freeze(void);
int	lm_shape_frozen(void);

/*
** Block recipe, a runtime value like the shape: the run1b block turns each
** part on, a checkpoint stores it (lm_serialize.c), and the first lm_create
** freezes it with the shape. All zero is the original block (LayerNorm,
** ReLU FFN, sinusoidal positions), which old checkpoints use.
**
**   rmsnorm     RMSNorm instead of LayerNorm; layernorm.beta stays 0 and
**               gets no gradient, so the tensor list does not change
**   swiglu      SwiGLU FFN: ffn.w1 is D x (2 D_FF), gate | up side by side
**   rope        rotary positions on Q and K; no sinusoids are added
**   qk_norm     parameter-free RMS norm of each Q and K head, before RoPE
**   final_norm  a norm (LayerNorm or RMSNorm) before the head: lm.ln_f
**   rope_theta  RoPE base (100000 for run1b)
*/
typedef struct	lm_arch {
	int	rmsnorm;
	int	swiglu;
	int	rope;
	int	qk_norm;
	int	final_norm;
	float	rope_theta;
} lm_arch;

extern lm_arch	lm_arch_cur;

/* Same contract as lm_shape_set: -1 with a message once frozen to another. */
int	lm_arch_set(const lm_arch *a);
/* The run1b recipe: every part on, rope_theta 100000. */
void	lm_arch_modern(lm_arch *a);
/* 1 when every part is off (the original block). */
int	lm_arch_is_legacy(void);
/*
** Tests only: set the recipe even when frozen. Every module copies the
** parts it needs from lm_arch_cur into its own object at create time, so a
** test may switch the recipe once it has freed the models of the old one.
*/
void	lm_arch_force(const lm_arch *a);

#endif
