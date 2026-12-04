# 1B run plan (run1b)

## Abstract

Train a decoder of about 1.0B parameters from scratch on the 5070 Ti (16 GB): 30 blocks, \(D=1536\), 12 heads of 128, SwiGLU, RMSNorm, RoPE, QK-norm, window 1024 then 2048. It reads the 15.6B tokens that the 555M run already uses, with a warmup-stable-decay schedule so the budget can be extended later. It does not fit in today's memory layout (18 bytes per parameter), so BF16 master weights and Muon come first. The 555M run stopped at 77% of its epoch and is the baseline.

## What problem it solves

The 555M run proved that the stack trains a model of that size, but its block is the 2017 one: LayerNorm, ReLU, absolute positions, a window of 256. It cannot read a chat or a source file, it cannot be served by standard tools, and at 18 bytes per parameter the card stops near 0.7B. This run brings the modern block, a usable context, and the memory work that lets one card train 1B.

## Formal view

### Shape

| | Value |
|---|---|
| Blocks \(L\) | 30 |
| Width \(D\) | 1536 |
| Heads | 12, head size 128 |
| FFN | SwiGLU, \(D_{FF}=4096\) (\(\approx \tfrac{8}{3}D\)) |
| Vocabulary | 100k BPE (`mix100k.vocab`), tied input/output table |
| Window | 1024, then 2048 for the decay phase |

Parameters per block: attention \(4D^2 = 9.44\)M, FFN \(3\,D\,D_{FF} = 18.87\)M, so 28.3M. Blocks \(30 \times 28.3 = 849\)M, table \(100000 \times 1536 = 154\)M, total about **1.00B**.

### Block

Pre-norm, per block:

\[
\begin{aligned}
h &= x + W_O\,\mathrm{Attn}\bigl(\mathrm{RoPE}(\mathrm{norm}(Q)),\ \mathrm{RoPE}(\mathrm{norm}(K)),\ V\bigr), \quad Q,K,V \text{ from } \mathrm{RMSNorm}(x)\\
y &= h + W_2\bigl(\mathrm{SiLU}(W_1 u) \odot W_3 u\bigr), \quad u = \mathrm{RMSNorm}(h)
\end{aligned}
\]

- QK-norm: RMSNorm per head on \(Q\) and \(K\), before RoPE.
- RoPE base \(\theta = 100000\): fine at 1024–2048 and leaves room for a later extension (NTK or YaRN).
- Init: every matrix as today, then \(W_O\) and \(W_2\) divided by \(\sqrt{2L} = \sqrt{60}\).
- z-loss on the output logits, \(10^{-4}\,(\log Z)^2\).

### Memory

| Tensor | Bytes per parameter |
|---|---|
| Block matrices (849M), Muon: BF16 weight (stochastic rounding), FP32 gradient, BF16 momentum | 8 |
| Table and norms (154M), AdamW: BF16 weight, FP32 gradient, FP32 \(m\) and \(v\) | 14 |

\(849\text{M} \times 8 + 154\text{M} \times 14 \approx 6.8 + 2.2 = 9.0\) GB, plus activations at batch \(1 \times 1024\) (about 1–2 GB, more at 2048) and workspace: about **12 GB**, an estimate to confirm with `--check`. The run needs the card nearly to itself: nothing else that holds 3–4 GB can run beside it.

The gradient stays FP32 because it is summed over 128 microbatches; a BF16 sum would lose the small contributions.

### Time

At the 555M run's rate (about 60 TFLOP/s effective) and \(6N\) operations per token:

\[
t = \frac{6 \cdot 1.0\cdot10^{9} \cdot 15.6\cdot10^{9}}{60\cdot10^{12}} \approx 1.6\cdot10^{6}\ \mathrm{s} \approx 18\ \text{days}
\]

for one pass, about 23 days for 20B tokens. The real rate is unknown until measured: 30 blocks, head size 128 and the new kernels all change it.

## Data

- `mix100k_train_ids.bin`: 15.6B tokens of FineWeb-Edu, permissively licensed GitHub code and French from FineWeb-2, the 555M run's data. No new data for this run.
- One pass is about 16 tokens per parameter, a little below compute-optimal. WSD lets the run continue into a second partial pass if the loss still falls, then decay.
- The ids carry no document boundary today: documents are concatenated text. Re-tokenize with `VOCAB_EOS` between documents (**DAT3**), so packed windows can mask attention across documents and the model learns where text ends. Deduplicate (**DAT4**) in the same pass.
- Validation: `mix100k_val{,_web,_code,_fr}_ids.bin`, unchanged, so the curve can be set against the 555M run.

## Training

- Optimizer: Muon on the block matrices, AdamW on the table and the norms. Muon's update is rescaled to AdamW's size, so learning rate and weight decay stay close to the 555M values (lr \(3\cdot10^{-4}\), wd 0.1, \(\beta_2 = 0.95\), clip 1.0).
- Schedule: warmup 1000 steps, then constant, then a linear decay over the last 10–20% of the token budget (**C12**).
- Batch: \(1 \times 1024\) tokens per microbatch, 128 microbatches per step, 131,072 tokens per step as in the 555M run; \(1 \times 2048 \times 64\) during the decay.
- Precision: BF16 activations and weights, FP32 gradients and FP32 accumulation, flash attention.

## Prerequisites, in order

1. **C1** Model shape read from the checkpoint, not compiled in: one binary loads the 555M and the new model.
2. **DAT3 / DAT4** Re-tokenize with document boundaries, deduplicate.
3. **C6 / C7 / C8** RMSNorm, RoPE, SwiGLU, plus QK-norm, z-loss and the \(1/\sqrt{2L}\) init.
4. **Flash attention for head size 128**: the FA2 kernels take 16 to 64 today (`num/attn_fa2.cuh`).
5. **BF16 master weights** with stochastic rounding in the fused optimizer kernel.
6. **Muon** for the block matrices.
7. **C12** Token budget and the WSD schedule.
8. **EV2** `lm eval` with bits per byte, to compare runs with different tokenizers or windows.
9. **OPS1** Run manifest beside the checkpoint.
10. Short validation runs at about 100M, each change against the previous step, then the `--check` memory probe at the full shape.

## Evaluation

- Held-out NLL and bits per byte on the 555M run's validation files, at the same token counts as its `curve.csv` (up to its 77% point).
- During the run: `--eval-windows 1024 --eval-every-tokens 100000000`, the log perplexity with its standard error and the bits per byte every 100M tokens (about 2 h, under 1% of the time), on the live dashboard ([Held-out eval](held-out-eval.md)).
- HellaSwag at each test step, as in the 555M run.
- Long-context NLL at 2048 after the decay.
- Chat fine-tune afterwards, then `qbench/` and `taskbench/`.

## Risks

- Several new parts at once. Each one goes in only after a short run shows the loss is no worse than without it.
- Stochastic rounding, Muon and FP32 accumulation all touch the optimizer step: they need a deterministic seed so a regression can be reproduced.
- Head size 128 moves the attention kernel out of its tested range.
- About three weeks of exclusive GPU use.

## How it shows up in this repo

- Nothing yet. The 555M run's driver, `scripts/run555m.sh`, is the model for a `scripts/run1b.sh`.

## References

- Zamirai et al., *Revisiting BFloat16 Training*, 2020 (stochastic rounding, Kahan summation).
- Jordan et al., *Muon: An optimizer for hidden layers*, 2024; Liu et al., *Muon is Scalable for LLM Training*, 2025.
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021.
- Shazeer, *GLU Variants Improve Transformer*, 2020.
- Zhang and Sennrich, *Root Mean Square Layer Normalization*, 2019.
- Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, 2024 (WSD).
- Muennighoff et al., *Scaling Data-Constrained Language Models*, 2023.
