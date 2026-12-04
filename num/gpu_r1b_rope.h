/*
** run1b seam: RoPE and QK-norm kernels (worker 03, R1B3).
** Included at the end of gpu.h (C linkage). Declarations only.
**
** The packed attention (lang/attn.c) applies QK-norm then RoPE to Q and K
** between the QKV projection and the attention kernels, and the inverse to
** dQ and dK between the attention backward and the projection backward, so
** no attention kernel changes. Same math as attn_qk_forward / _backward.
*/
#ifndef GPU_R1B_ROPE_H__
#define GPU_R1B_ROPE_H__

/*
** Clear the "live" mark of the layer's BF16 qkv rows (keyed on q's device
** buffer): afterwards they are live only if the next projection wrote them.
*/
void	gpu_r1b_qk_slot_reset(const mat *q);
/*
** In place on the B*T rows of q and k (pos = row % T): on the layer's BF16
** qkv rows when the projection just wrote them, else on the FP32 device
** buffers. qk_r ((2*B*T*H) x 1) gets the RMS of every q, k head. Returns 0;
** -1 when nothing ran (the caller uses the host); -2 when the BF16 rows are
** the only copy of Q and K and the kernel failed (an error).
*/
int	gpu_r1b_qk_fwd(mat *q, mat *k, mat *qk_r, int B, int T, int H, int dh,
		int qk_norm, int rope, float theta);
/*
** dq, dk (device, as the attention backward left them: FP32, its BF16
** twins, or the merged FA2 [dQ|dK|dV] rows) in place to the gradients of
** the projections. fa2: the forward took the FA2 path, so the rotated Q and
** K are read from the layer's BF16 qkv rows. 0, or -1 on failure.
*/
int	gpu_r1b_qk_bwd(mat *dq, mat *dk, const mat *q, const mat *k,
		const mat *qk_r, int B, int T, int H, int dh, int qk_norm,
		int rope, float theta, int fa2);

#endif
