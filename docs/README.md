# Documentation

## Table of contents

### Neural network

- [Neurons](neurons.md)
- [Layers](layers.md)
- [Inputs and weights](inputs-and-weights.md)
- [Biases](biases.md)
- [Connections](connections.md)
- [Activation functions](activation-functions.md)
- [Forward propagation](forward-propagation.md)
- [MSE loss](mse-loss.md)
- [Backpropagation](backpropagation.md)
- [Gradient descent](gradient-descent.md)
- [Training loop](training-loop.md)
- [XOR dataset](xor-dataset.md)
- [Unit tests](unit-tests.md)
- [Memory management](memory-management.md)

### Numerical engine

- [Vectors](vectors.md)
- [Matrices](matrices.md)
- [Tensors](tensors.md)
- [Optimized matrix multiplication](optimized-matrix-multiplication.md)
- [Softmax](softmax.md)
- [Cross-entropy](cross-entropy.md)
- [Mini-batches](mini-batches.md)
- [Adam optimizer](adam-optimizer.md)
- [Model serialization](model-serialization.md)

### Language model

- [Tokenizer](tokenizer.md)
- [Vocabulary](vocabulary.md)
- [Token embeddings](token-embeddings.md)
- [Positional encoding](positional-encoding.md)
- [Query / Key / Value](query-key-value.md)
- [Self-attention](self-attention.md)
- [Multi-head attention](multi-head-attention.md)
- [Feed-forward layers](feed-forward-layers.md)
- [Layer normalization](layer-normalization.md)
- [Residual connections](residual-connections.md)
- [Causal attention](causal-attention.md)
- [Transformer blocks](transformer-blocks.md)
- [Next-token prediction](next-token-prediction.md)
- [Text generation](text-generation.md)

### Language model training

- [Transformer backpropagation](transformer-backpropagation.md)
- [Train all parameters](train-all-parameters.md)
- [Adam for LM weights](adam-lm-weights.md)
- [Text dataset loading](text-dataset-loading.md)
- [Mini-batch corpus training](mini-batch-corpus-training.md)
- [LM weight serialization](lm-weight-serialization.md)
- [Checkpoint and resume](checkpoint-and-resume.md)
- [Held-out loss / perplexity](held-out-loss-perplexity.md)
- [Generation from trained checkpoints](generation-from-checkpoints.md)
- [Scale toward target size](scale-toward-target-size.md)
- [Train / generate / load CLI](lm-cli.md)
- [Interactive chat (AnnI)](lm-chat.md)
- [Training control tower](training-control-tower.md)
- [HellaSwag bench](hellaswag.md)
- [Latent space viewer](latent-space-viewer.md)

### Performance

- [Contiguous memory](contiguous-memory.md)
- [Cache-friendly data structures](cache-friendly-data-structures.md)
- [SIMD](simd.md)
- [Multithreading](multithreading.md)
- [AVX2 / AVX-512](avx2-avx-512.md)
- [Quantization](quantization.md)
- [Optimized inference](optimized-inference.md)
- [GPU support](gpu-support.md)

### GPU training

- [Device buffers for activations](gpu-device-buffers.md)
- [CUDA GEMM backward](cuda-gemm-backward.md)
- [Attention backward on GPU](gpu-attention-backward.md)
- [FFN + LayerNorm backward](gpu-ffn-layernorm-backward.md)
- [LM head + cross-entropy backward](gpu-head-cross-entropy.md)
- [Adam step on GPU](gpu-adam.md)
- [KV-cache generate on GPU](gpu-kv-generate.md)
- [Optional cuBLAS / cuDNN](cublas-cudnn.md)
- [Host↔device sync at batch boundaries](gpu-batch-sync.md)
- [nvidia-smi / train util proof](gpu-train-util-proof.md)
- [GPU activation residency (R1)](gpu-activation-residency.md)
- [Huge batch / VRAM fill (R3–R4)](huge-batch-vram.md)
- [Safe default learning rate (E1)](safe-default-lr.md)
- [Throughput dashboard (E10)](throughput-dashboard.md)
- [GPU embed lookup (R2)](gpu-embed-lookup.md)
- [Packed activation arena (E4)](packed-activation-arena.md)
- [Pinned host staging (E5)](pinned-host-staging.md)
- [LR schedule, clip, weight decay (E2)](lr-schedule-clip-wd.md)
- [Tokens per step (E9)](tokens-per-step.md)
- [Microbatch prefetch (E3)](microbatch-prefetch.md)
- [Streaming dataloader (E14 mmap)](streaming-dataloader.md)
- [Repro JSON sidecar (E11)](repro-json-sidecar.md)
- [CUDA Graphs train (R12)](cuda-graphs-train.md)
- [CUDA streams overlap (R8/E6)](cuda-streams-overlap.md)
- [Fused LN / softmax (E7)](fused-ln-softmax.md)
- [Early-stop val plateau (E15)](early-stop-val-plateau.md)
- [Diverge ditch (E16)](diverge-ditch.md)
- [Mixed precision train (R10)](mixed-precision-train.md)
- [Device-fused CE (S1)](device-fused-ce.md)
- [GPU positional encoding (S2)](gpu-posenc.md)
- [GPU bias grad reduce (S3)](gpu-bias-grad-reduce.md)
- [Speed stack bench (S6/S10/S15)](speed-stack-bench.md)
- [Bench harness (`lm bench step|gemm|decode|sweep`)](bench-harness.md)
- [Fused epilogues (S8)](fused-epilogues.md)
- [Multi-stream train (S9)](multi-stream-train.md)
- [Activation buffer reuse (S12)](activation-buffer-reuse.md)
- [Adam CPU offload (S13)](adam-cpu-offload.md)
- [SOTA train systems proposals](sota-train-systems.md)
- [SOTA memory proposals](sota-memory.md)
- [Scale toward Target size](scale-toward-target-size.md)
- [Attention heads scale (R5b)](attention-heads-scale.md)
- [Activation checkpointing (R9/S11)](activation-checkpointing.md)
- [Flash attention (R11/S7)](flash-attention.md)
- [Tiled flash attention (40TF T1)](tiled-flash-attention.md)
- [Scale D=1024 / 12 blocks (40TF T2)](scale-d1024-40tf.md)
- [Fused QKV + CE (40TF T3)](fused-qkv-ce-40tf.md)
- [Variable-length packing (E8)](variable-length-packing.md)
- [Compile profile (E12)](compile-profile.md)
- [GPU training audit: stale caches and BF16](gpu-training-audit.md)
- [FFN ReLU backward in one pass (80 TF)](ffn-relu-backward-fusion.md)
- [Fused attention on mma.sync (93 TF)](attention-fa2-mma.md)
- [BF16 outputs straight from the GEMMs (97 TF)](bf16-direct-outputs.md)
- [Code audit: dead paths and remaining compute](code-audit-dead-paths-and-compute.md)
- [Plan: proper 8-bit and 4-bit training](low-precision-plan.md)
- [GPU residency, step by step (G1–G3, K1–K3)](gpu-residency-steps.md)
- [Packed batches (P1–P3, M1)](packed-batch-attention.md)
- [Transposed GEMMs (H2)](transposed-gemm.md)
- [cuBLASLt algorithm choice](cublaslt-algo-choice.md)
- [Residual add fused into the GEMM](residual-fused-gemm.md)
- [BF16 twins](bf16-twins.md)
- [BF16 Adam](bf16-adam.md)
- [One-pass LayerNorm](layernorm-one-pass.md)
- [Fused head and cross-entropy](fused-head-ce.md)
- [Merged QKV backward](qkv-backward-merged.md)
- [Deterministic gradients](deterministic-gradients.md)
- [VRAM diet](vram-diet.md)
- [FP8 training path](fp8-train-path.md)
- [Op profiler](op-profiler.md)
- [Batched validation probe](batched-validation-probe.md)
- [GPU prefill](gpu-prefill.md)

### From toy LM → small LLM

#### Near-term

- [FP32 train and inference](fp32-train-infer.md)
- [Cheaper window eval](cheaper-window-eval.md)
- [Train window vs generate](train-window-vs-generate.md)
- [Generate sampling](generate-sampling.md)
- [`--out` and resume confirmation](out-resume-confirm.md)
- [Byte tokenizer as teaching path](byte-tokenizer-teaching-path.md)
- [GPU-resident Adam](gpu-adam-residency.md)

#### Subword

- [Subword BPE tokenizer](subword-bpe-tokenizer.md)
- [Vocab in checkpoints and CLI](vocab-checkpoint-cli.md)
- [Real corpora at scale](real-corpora-scale.md)
- [Held-out document split](held-out-document-split.md)
- [Streaming dataloader](streaming-dataloader.md)

#### Autotrain

- [Autotrain executable](autotrain.md)

#### Milestones beyond Target

Full code checklists live in the root [`../README.md`](../README.md): **Capable local LLM (C1–C14)** and **Toward ChatGPT-class** (`ARCH*` / `TOK*` / `DAT*` / `DIST*` / `ALN*` / `EV*` / `SRV*` / `OPS*`). Research notes for those land here as each track starts.

---

### Talking model (talk-170m)

- [Talking model plan](talk-170m-plan.md)
- [Talking model data](talk-170m-data.md)
- [Talking model pretraining run](talk-170m-pretrain.md)
- [Talking model chat fine-tune](talk-170m-chat.md)
- [Weight-space edits](weight-space-edits.md)
- [Weight tying](weight-tying.md)
- [1B run plan](run1b-plan.md)
- [Runtime model shape](runtime-shape.md)
- [Dream updates](dream-updates.md)
- [100k BPE trainer](bpe-trainer-100k.md)
- [Context 2048](context-2048.md)
- [LR schedule on continue](lr-schedule-continue.md)
- [Mid-epoch checkpoints](mid-epoch-checkpoints.md)
- [Run control](run-control.md)
- [Held-out eval during training](held-out-eval.md)
- [Merging checkpoints](lm-merge.md)

# How this neural network works

Short notes on each piece that is already built. Each note explains the idea in ordinary language, then the arithmetic this C program actually runs.

## [Neurons](neurons.md)

A neuron is one small calculator in the network. It adds up its weighted inputs, adds a bias, and squashes the result into a number between 0 and 1. That number is what the next neurons read.

## [Layers](layers.md)

A layer is a row of neurons that all see the same previous row. The network is a chain of these rows, from the raw sample to the final guess. The last row is the output the loss compares with the target.

## [Inputs and weights](inputs-and-weights.md)

An input is one number coming in, and a weight is how strongly that number counts. The neuron multiplies each input by its weight and adds those products. A bigger weight means that input can push the neuron harder.

## [Biases](biases.md)

A bias is a number added on top of the weighted inputs, so the neuron can sit above or below zero even when every input is quiet. Each neuron has its own bias, chosen at random near zero when the network is created. Training nudges that bias up or down along with the weights.

## [Connections](connections.md)

A connection is a wire from a source number to a neuron, carrying a weight. The first layer's wires read the sample itself. Every later neuron is wired to every neuron in the previous layer, which is what fully connected means here.

## [Activation functions](activation-functions.md)

The activation is the S-shaped curve that turns an unlimited sum into a value between 0 and 1. This program uses the logistic sigmoid, and it doubles the sum before the curve, which makes the bend steeper. Near 0 and near 1 the curve flattens, so a saturated neuron barely moves during learning.

## [Forward propagation](forward-propagation.md)

Forward propagation is the left-to-right pass that turns a sample into a guess. Each layer reads the outputs the previous layer just wrote, then writes its own. When the last layer finishes, those outputs are the network's answer.

## [MSE loss](mse-loss.md)

Mean squared error measures how far the guess is from the target by squaring the gap and averaging. Squaring makes every miss count as a positive amount and punishes big misses more than small ones. A perfect guess has loss 0.

## [Backpropagation](backpropagation.md)

Backpropagation walks the error from the output back toward the inputs. Each neuron works out how much it contributed to the miss, then passes a share of that blame to the neurons behind it. The share on a wire is the error signal times the weight on that wire.

## [Gradient descent](gradient-descent.md)

Gradient descent changes each weight and bias by a small step in the direction that reduces the error. The gradient says which way increases the error, and the update steps the opposite way. The learning rate, 0.5 in the programs shipped here, sets the size of that step.

## [Training loop](training-loop.md)

The training loop repeats the same lesson: load a sample, guess, measure the miss, send the error backward, then update. One pass through every sample is an epoch. The XOR run does this for 5000 epochs.

## [XOR dataset](xor-dataset.md)

XOR is four tiny examples of "one or the other, but not both." A single weighted sum cannot draw that pattern, so the network needs a hidden layer. This repo stores the four rows and trains a 2-input, 4-hidden, 1-output network on them.

## [Unit tests](unit-tests.md)

The tests are small programs that check known numbers, so a change that breaks the math fails immediately. They check the loss formula, the 0-to-1 range of the S-curve, cleanup, rejected sizes, and that XOR actually learns. `make test` prints `ok` when all of them pass.

## [Memory management](memory-management.md)

Every neuron, wire, layer, and the input buffer is allocated on the heap and freed by walking those lists. `network_free` releases the whole graph and sets the caller's pointer to NULL so it cannot be used again. If creation fails partway, what was already allocated is freed before the function returns.

# Numerical Engine docs

Short guides for each Numerical Engine piece, written for humans first and math second.

### [Vectors](vectors.md)
A vector is a contiguous list of numbers the engine can scale, add, and combine. The core score between two lists is the dot product. This repo stores them in `vec` with helpers like `vec_dot` and `vec_axpy`.

### [Matrices](matrices.md)
A matrix is a row-major grid of weights that transforms vectors in one shot. Matrix–vector multiply mixes every input into each output; matrix–matrix multiply chains those transforms. `mat_vec_mul` and `mat_mul` implement those products here.

### [Tensors](tensors.md)
A tensor is contiguous storage plus a multi-axis shape for batches and higher ranks. Flat indexing maps coordinates into one array; rank-1/2 views expose the same memory as `vec` or `mat` without copying.

### [Optimized matrix multiplication](optimized-matrix-multiplication.md)
Blocked multiply does the same \(C=AB\) math as the naive loops but in cache-friendly tiles. `mat_mul` uses 32×32 blocks while `mat_mul_naive` stays as a correctness reference. Only the visit order changes, not the result.

### [Softmax](softmax.md)
Softmax turns logits into a probability distribution that sums to one. Subtracting the max logit before `exp` keeps the math stable. `vec_softmax` implements that path on contiguous vectors.

### [Cross-entropy](cross-entropy.md)
Cross-entropy scores how little probability the model put on the true class. `vec_cross_entropy` uses \(-\log p_y\); `vec_softmax_cross_entropy` does the same from logits with a stable log-sum-exp.

### [Mini-batches](mini-batches.md)
Mini-batches average gradients over a few examples before each weight update. That smooths the noisy single-sample steps. `network_train_mb` accumulates, scales by batch size, then updates once.

### [Adam optimizer](adam-optimizer.md)
Adam mixes momentum with per-weight adaptive step sizes from squared-gradient history. Bias correction warms up early averages. `adam_create` / `adam_step` drive training instead of plain SGD.

### [Model serialization](model-serialization.md)
Serialization writes architecture sizes plus every bias and weight in a fixed walk order. Loading rebuilds the graph and fills the same slots. `network_save` / `network_load` round-trip a trained net through a binary file.

# Language Model docs

Short guides for each Language Model piece, from plain intuition up to formal detail.

### [Tokenizer](tokenizer.md)
A tokenizer maps text to integer ids and back. This repo starts with one id per byte (0–255). Encode and decode are linear scans with a fixed 256-wide alphabet.

### [Vocabulary](vocabulary.md)
A vocabulary names every id the model can emit, including pad/bos/eos/unk. Byte tokens sit after four specials, for size 260. Lookups give strings for logging and generation.

### [Token embeddings](token-embeddings.md)
Token embeddings store a learned vector per vocab id in a V×d table. Looking up a sequence of ids stacks those rows into a T×d matrix. That matrix is the model's continuous view of the text.

### [Positional encoding](positional-encoding.md)
Sinusoidal positional encoding adds a fixed pattern so order matters. Even dimensions get sine, odd get cosine, with wavelengths growing across channels. The values are added onto the token embedding matrix in place.

### [Query / Key / Value](query-key-value.md)
Queries, keys, and values are three linear views of the same token matrix. Matching questions to labels decides whose payloads mix. This repo stores Wq/Wk/Wv and projects X into Q, K, and V.

### [Self-attention](self-attention.md)
Self-attention scores every position against every other with scaled dot products of Q and K. Softmax turns those scores into weights that mix the value rows. This repo implements that path in attn_self on T×d matrices.

### [Multi-head attention](multi-head-attention.md)
Multi-head attention runs several smaller attentions in parallel subspaces. Heads are concatenated and mixed by Wo. attn_mha projects X, splits heads, attends, and projects back.

### [Feed-forward layers](feed-forward-layers.md)
The feed-forward block is a position-wise two-layer MLP after attention. This repo expands to d_ff, applies ReLU, then projects back to d_model. Same weights run on every token row independently.

### [Layer normalization](layer-normalization.md)
Layer norm recenters and rescales each token vector. Learnable gamma and beta restore scale after the unit Gaussian step. This repo normalizes rows of the T×d sequence matrix in place.

### [Residual connections](residual-connections.md)
Residuals add the sub-layer output back onto the stream so depth stays trainable. This stack commits to pre-norm: normalize, transform, then add. resid_add and resid_copy are the small helpers blocks use.

### [Causal attention](causal-attention.md)
Causal masking blocks future positions so token t only attends to ≤ t. Scores for j>i are driven to a large negative before softmax. Decoder training and generation share that left-context rule.

### [Transformer blocks](transformer-blocks.md)
A decoder block is pre-norm causal MHA plus residual, then pre-norm FFN plus residual. Stacking LM_N_BLOCKS repeats that pattern. transformer_forward runs the toy two-block body.

### [Next-token prediction](next-token-prediction.md)
Next-token prediction trains the model to score the following id at each position. Softmax cross-entropy on the LM head is the loss. A tiny loop on a fixed phrase updates the head and embeddings until NLL drops.

### [Text generation](text-generation.md)
Generation samples the next id from the final-position logits and appends it. Greedy uses argmax; temperature>0 samples the softened distribution. ./ann lm trains a phrase then prints a short continuation.

# Language Model Training docs

### [Transformer backpropagation](transformer-backpropagation.md)
Manual backward walks CE through the head, blocks, and embeddings with activation caches. Grad mats sit beside every learnable weight. Finite-difference checks on the head confirm the chain rule plumbing.

### [Train all parameters](train-all-parameters.md)
Full-stack SGD replaces the old head-and-embed shortcut. Every attention, FFN, LayerNorm, embedding, and head weight receives gradients. lm_train_steps now zeros grads, runs cached forward/backward, then steps all params.

### [Adam for LM weights](adam-lm-weights.md)
LM Adam registers every param/grad scalar into flat slots. Bias-corrected moments update weights like the MLP optimizer, without touching network*. lm_train_steps uses Adam by default after full backward.

### [Text dataset loading](text-dataset-loading.md)
Text datasets load a UTF-8 file into byte token ids. Sliding windows of length window feed next-token pairs. data/toy.txt is the shipped fixture for tests.

### [Mini-batch corpus training](mini-batch-corpus-training.md)
Corpus training walks sliding windows in batches. Gradients average over the batch before one Adam step. lm_train_corpus runs epochs over a text_dataset.

### [LM weight serialization](lm-weight-serialization.md)
LMCK binary files store config dims and every weight tensor in a fixed walk order. lm_save and lm_load round-trip a model without the MLP ANN1 format. Matching NLL after reload verifies the bytes.

### [Checkpoint and resume](checkpoint-and-resume.md)
Checkpoints store Adam moments and step counters with the weights. Resume continues optimization without resetting momentum. lm_save_checkpoint and lm_load_checkpoint implement that path.

### [Held-out loss / perplexity](held-out-loss-perplexity.md)
Held-out NLL scores generalization on unseen windows. Perplexity is exp of that mean NLL and stays at least one. data/toy_val.txt exercises the metric in tests.

### [Generation from trained checkpoints](generation-from-checkpoints.md)
Loaded checkpoints feed lm_generate without reinitializing random weights. Greedy decode from a trained file is the smoke path. Tests save a checkpoint then generate a short continuation.

### [Scale toward target size](scale-toward-target-size.md)
Config bumps d_model to 256, heads to 8, ff to 1024, context to 128, and blocks to 4. Byte vocab stays. README Target 10–50M remains aspirational beyond this toy scale.

### [Train / generate / load CLI](lm-cli.md)
The CLI exposes lm train, lm generate, and lm load over model.bin checkpoints. Flags select data, prompt, and output paths. A bare lm [phrase] demo remains for quick smoke runs.

### [Training control tower](training-control-tower.md)
Ncurses TUI for live train metrics, loss sparkline, pause/lr/save/quit, and generate samples; plus `lm tower inspect` / `lm info` for checkpoint architecture and parameter counts.

### [HellaSwag bench](hellaswag.md)
`anni lm hellaswag` scores a checkpoint on the 10,042 HellaSwag validation questions: four endings per context, the one with the lowest loss per byte wins, chance is 25%. The 555M run scores itself at each test step.

### [Latent space viewer](latent-space-viewer.md)
`anni-probe` writes a checkpoint's token table and the hidden states of real text at every layer. `anni-latent` shows them as a 3D cloud with a layer slider, search, nearest neighbours, and the comparison of two checkpoints.

# Performance docs

### [Contiguous memory](contiguous-memory.md)
A bump arena hands out consecutive scratch bytes without per-object free. LM transformer caches persist across forwards of the same length, and attention keeps head/softmax temps in the cache. ./ann lm bench reports mean forward milliseconds for later speedups.

### [Cache-friendly data structures](cache-friendly-data-structures.md)
Attention scores and outputs use mat_mul_bt and mat_mul on contiguous rows. Embeddings memcpy token rows; logits are a blocked 1xD GEMM against the head. Hot paths drop mat_get/mat_set loops.

### [SIMD](simd.md)
ann_dot and friends use restrict on contiguous doubles so -O2 can auto-vectorize. vec_dot and vec_axpy call those kernels. Explicit AVX intrinsics come later.

### [Multithreading](multithreading.md)
OpenMP splits mat_mul tiles and attention heads across cores. Each head keeps private scratch so softmax and writes do not race. OMP_NUM_THREADS controls width.

### [AVX2 / AVX-512](avx2-avx-512.md)
ann_dot picks AVX-512, AVX2, or scalar at compile time. Pass ARCH=-mavx2 when the CPU supports it. ann_simd_backend reports which path linked.

### [Quantization](quantization.md)
Int8 qmat stores weights with one scale for cheaper inference GEMVs (the LM-head hook lm_quantize_head was removed: nothing called it). Training remains full precision.

### [Optimized inference](optimized-inference.md)
A KV cache stores per-layer Keys and Values so generate attends only the new query. lm_generate_kv walks the prompt once then appends tokens. lm_generate prefers that path with a full-reforward fallback.

### [GPU support](gpu-support.md)
Default builds link a CPU GPU stub so make test needs no CUDA. make cuda swaps in a naive CUDA mat_mul when nvcc is available. mat_mul falls back to the CPU GEMM on any GPU miss.

# GPU training docs

### [Device buffers for activations](gpu-device-buffers.md)
Mats may own a CUDA d_data twin with H2D/D2H helpers. Attention and LM caches try to pin H/Q/K/V when a GPU is present. The CPU stub leaves pinning as a no-op.

### [CUDA GEMM backward](cuda-gemm-backward.md)
gpu_mat_mul_bt and gpu_mat_mul_at form dA and dB for C=AB on device (the combined gpu_mat_mul_backward was removed). mat_mul_bt and mat_outer_add try GPU kernels then fall back to CPU. Stubs keep make test green without nvcc.

### [Attention backward on GPU](gpu-attention-backward.md)
MHA backward uses mat_mul, mat_mul_bt, mat_mul_at, and outer_add so CUDA GEMMs apply. Softmax Jacobian rows stay on the host.

### [FFN + LayerNorm backward](gpu-ffn-layernorm-backward.md)
FFN backward is GEMM-shaped with a ReLU mask. LayerNorm tries a CUDA row kernel then falls back to the CPU loop.

### [LM head + cross-entropy backward](gpu-head-cross-entropy.md)
CE delta updates dw_head via mat_outer_add so CUDA outer_add can run. dhidden accumulates W times delta on the host for the toy vocab.

### [Adam step on GPU](gpu-adam.md)
lm_adam_step packs flat param/grad/m/v buffers and runs gpu_adam_step_dev_bf16 on the device-resident flat buffers. CUDA Adam updates moments and weights then zeros grads; stubs keep the host loop.

### [KV-cache generate on GPU](gpu-kv-generate.md)
Decode-step attention tries gpu_kv_attn_decode for QKV, K/V append, scores, and Wo. Softmax of the short score row stays on the host; sampling stays on the host.

### [Optional cuBLAS / cuDNN](cublas-cudnn.md)
make cuda defaults to ANN_CUBLAS=1 so gpu_mat_mul prefers cublasDgemm then falls back to the teaching kernel. cuDNN is reserved; LN/softmax stay educational.

### [Host↔device sync at batch boundaries](gpu-batch-sync.md)
GPU_SYNC_BATCH skips per-GEMM D2H when outputs are pinned. The train loop syncs at Adam and epoch NLL boundaries instead.

### [nvidia-smi / train util proof](gpu-train-util-proof.md)
lm train --bench-gpu and lm bench --train time full train steps and print the GPU backend. Use nvidia-smi dmon alongside make cuda builds to confirm util. They time an unpacked B=1 step; for the packed train path use [lm bench step](bench-harness.md).

### [GPU residency, step by step (G1–G3, K1–K3)](gpu-residency-steps.md)
Each matrix has a host pointer, a device pointer and a state saying which side holds the truth. Weights are pinned once, activations live on the device, and the host waits once per microbatch.

### [Packed batches (P1–P3, M1)](packed-batch-attention.md)
`B` windows in one `(B*T) x D` matrix: embedding, LayerNorm, FFN and head run as fat GEMMs over all rows, attention stays causal per window in one fused launch. `--grad-accum` grows the batch without growing memory.

### [Transposed GEMMs (H2)](transposed-gemm.md)
`A B^T` and `A^T B` on row-major data through column-major cuBLAS, with no transposed copy. The three recipes and the backward products that use them.

### [cuBLASLt algorithm choice](cublaslt-algo-choice.md)
Each GEMM shape is timed once over the library's candidates and the fastest is cached, keyed by shape, epilogue and pointer alignment. Why alignment is in the key, and the switches to fall back to the heuristic.

### [Residual add fused into the GEMM](residual-fused-gemm.md)
The block's `x + f(x)` rides on the output projection with `beta = 1`, so the separate add pass over the activations is gone.

### [BF16 twins](bf16-twins.md)
FP32 stays the master; weights, activations and gradients each get a BF16 copy that the GEMMs read. Who writes each twin, when it goes stale, and the check that catches a stale one.

### [BF16 Adam](bf16-adam.md)
One kernel updates the FP32 weight and its moments and writes the BF16 twin in the same pass. The clip norm is a block-ordered sum instead of atomics.

### [One-pass LayerNorm](layernorm-one-pass.md)
One warp per row computes mean, variance and the BF16 output in a single read. The backward recomputes `x_hat` instead of storing it, which frees 384 MB at the 555M sizes.

### [Fused head and cross-entropy](fused-head-ce.md)
Bias, softmax, loss, bias gradient and the BF16 logit gradient in one kernel, written in place over the logits. The widest buffer of the model is read once.

### [Merged QKV backward](qkv-backward-merged.md)
The three input gradients of attention become one GEMM with `K = 3D`, and the three weight gradients one strided batch.

### [Deterministic gradients](deterministic-gradients.md)
Float sums done in a fixed order: column sums, the embedding scatter and the clip norm. Two runs with the same seed give the same weights, for a small cost in the LayerNorm backward.

### [VRAM diet](vram-diet.md)
Which activation buffers were dropped or aliased, and the peak going from 13.5 GB to 9.0 GB at the same batch.

### [FP8 training path](fp8-train-path.md)
E4M3 weights and activations, E5M2 gradients, per-tensor scales with delayed scaling. What it costs today against BF16 and why it is not the default.

### [Op profiler](op-profiler.md)
`ANN_OP_PROF=1` times each kernel category with CUDA events and prints a table per optimizer step; `ANN_STEP_PROF=1` gives forward / loss / backward wall time.

### [Batched validation probe](batched-validation-probe.md)
The held-out probe reuses the training's packed cache: 16 windows per forward and a read-only loss kernel. About 2 s instead of 40 s.

### [GPU prefill](gpu-prefill.md)
Filling the KV cache from the prompt: one full forward for short prompts, the device decode step token by token past 256. Attention never falls back to the CPU.

# From toy LM → small LLM docs

Short guides for the planned path from the byte-level toy model toward a small subword LLM. Some pieces describe behavior that is planned rather than shipped; each note says where it lands in the repo.

### [FP32 train and inference](fp32-train-infer.md)
Single precision halves memory and speeds GEMMs versus today's doubles. A new LMCF checkpoint magic marks float files, and the GPU path moves to cublasSgemm. Pure FP16 is deferred.

### [Cheaper window eval](cheaper-window-eval.md)
--eval-every and --eval-windows cut the cost of lm_nll_windows during training (defaults: every epoch, 32 windows; `0` windows = full pass). A fixed strided subset keeps curves comparable. A larger eval still runs at the end.

### [Train window vs generate](train-window-vs-generate.md)
The default --window becomes 64 while LM_MAX_CTX stays 128. Training length sets what the model has seen; the max sets what it accepts. Long prompts keep their most recent tokens.

### [Generate sampling](generate-sampling.md)
--temperature, --top-k, and --top-p reshape next-token odds before a draw. Temperature scales, top-k truncates by rank, top-p truncates by mass. Survivors are renormalized and sampled.

### [`--out` and resume confirmation](out-resume-confirm.md)
Writing to an existing --out without --resume warns first. On a terminal, y resumes and anything else overwrites. --force skips the prompt, and non-TTY runs never block.

### [Byte tokenizer as teaching path](byte-tokenizer-teaching-path.md)
The byte tokenizer stays as a selectable, transparent path. Tests and lessons use it; real runs use BPE. Checkpoints record the mode so the two cannot be mixed.

### [GPU-resident Adam](gpu-adam-residency.md)
Track C keeps params, grads, and Adam moments on the device. Gradient scaling happens there too. Only loss and checkpoints cross back to the host.

### [Subword BPE tokenizer](subword-bpe-tokenizer.md)
BPE merges the most frequent adjacent pair until the vocab reaches a 16k default. Bytes remain the base alphabet, so nothing is unknown. Sequences shorten by roughly 3–4× on English.

### [Vocab in checkpoints and CLI](vocab-checkpoint-cli.md)
Checkpoints carry the tokenizer mode and merge table with the weights. Generate and resume rebuild the tokenizer from the file. Mismatched vocab sizes are an error.

### [Real corpora at scale](real-corpora-scale.md)
A real run needs tens to hundreds of megabytes of cleaned text, such as a Wikipedia slice. The docs cover fetching, cleaning, and sizing by tokens per parameter. The data itself stays out of git.

### [Held-out document split](held-out-document-split.md)
Validation is chosen by whole document with a stable hash, not by window. No article appears on both sides. Windows are cut after the split.

### [Streaming dataloader](streaming-dataloader.md)
Shards are read from disk, tokenized once, and yielded as shuffled window batches. Memory holds a buffer instead of the corpus. Resume stores the shard and offset.

### [Autotrain executable](autotrain.md)
A second binary, `./autotrain`, picks Target-oriented defaults (BPE, stream, batch auto, safe LR), ensures data, trains, and smoke-generates. `./ann lm train` stays the explicit teaching CLI; phase 2 adds a light LR sweep.

# Talking model docs

### [Talking model plan](talk-170m-plan.md)
Train the D=1024, 12-block shape (about 185M parameters) on about 3B tokens of FineWeb-Edu and permissive code, then fine-tune on chat. The note sizes the data, the tokenizer and the GPU time.

### [Talking model data](talk-170m-data.md)
3.81B training tokens (3.21B FineWeb-Edu, 0.60B permissive code) encoded with a 16k BPE retrained on the mix, a held-out split, and 150k chat conversations in User:/Assistant: form. Id files are memory-mapped and counted in a long.

### [Talking model pretraining run](talk-170m-pretrain.md)
Batch 16 × 32 accumulation at window 256, BF16 flash attention, 11.7 GB peak VRAM and about 34k tok/s, about 33 h. Checkpoints every 30 minutes resume at the window they reached; a tmux driver restarts the run after a crash.

### [Talking model chat fine-tune](talk-170m-chat.md)
Two epochs on 24M tokens of User:/Assistant: conversations from the pretrained checkpoint. User turns are stored as -(id+1) and masked out of the loss on the host and the GPU, so the model is trained only on its answers.

### [Weight-space edits](weight-space-edits.md)
Edits to the FFN output weights, with no training: one direction projected out of one block, after the Weight-Space Programming blog article. Edits against held-out code/web NLL all made it worse. Removing the chat model's "talk reply" direction from block 9 made the coding bench's File: format 0.12 nats per token more likely, with no cost on code or web text.

### [Weight tying](weight-tying.md)
`--tied`: the embedding reads columns of the head, one table instead of two. Saves about 154M parameters at a 100k vocabulary and `D = 1536`.

### [100k BPE trainer](bpe-trainer-100k.md)
The trainer behind the 555M run's vocabulary: the sample is read in chunks, only distinct words are kept with their counts, and each merge comes from a heap. Runs of spaces are their own words.

### [1B run plan](run1b-plan.md)
About 1.0B parameters (30 blocks, D=1536, 12 heads of 128) with SwiGLU, RMSNorm, RoPE and QK-norm on the 555M run's 15.6B tokens. BF16 master weights and Muon bring it to about 12 GB; about 18 days per pass at the 555M run's rate.

### [Runtime model shape](runtime-shape.md)
D, heads, FF and blocks are runtime values: a checkpoint is loaded at the shape in its header, a new model takes `--d-model`, `--heads`, `--d-ff`, `--blocks`. One binary loads every model; the first model of a process freezes its shape.

### [Dream updates](dream-updates.md)
Learning from failure in the weights: by day, episodes logged with an outside verdict; at night, failures retried until a check passes, then all weights trained on the successes, failure-vs-fix pairs and consolidated context, with replay and a KL tie to the previous night, kept only if a gate passes. Plain facts can go in faster by a gradient-free FFN edit.

### [Context 2048](context-2048.md)
Windows of up to 2048 tokens instead of 256. Nothing in the weights depends on the length; talk-170m was stretched by training a little more on long windows, while the 555M run trained at 256 throughout.

### [LR schedule on continue](lr-schedule-continue.md)
`--lr-sched-from STEP` makes warmup and decay count from a given Adam step, so a finished model can train some more with a fresh warmup and cosine.

### [Mid-epoch checkpoints](mid-epoch-checkpoints.md)
`--ckpt-minutes` saves in the middle of an epoch with the window reached; `--resume` rebuilds the same shuffle and continues there.

### [Run control](run-control.md)
Pause, save now and save-and-stop by signal (`SIGUSR2`, `SIGUSR1`, `SIGTERM`; exit status 3), and the live dashboard's buttons for them plus Restart, which resumes from the save. Every save keeps the window reached.

### [Held-out eval during training](held-out-eval.md)
`--eval-every-tokens N`: the same windows, spread over the validation file, every N tokens; logs the log perplexity with its standard error, the perplexity and the bits per byte, shown on the live dashboard.

### [Merging checkpoints](lm-merge.md)
`anni lm merge` writes the mean of 2 to 32 models of the same shape and tokenizer. The output has no Adam state.
