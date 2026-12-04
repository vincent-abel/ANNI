# Dream updates: learning after training

## Abstract

A trained model today is frozen: what it reads in a chat is gone when the chat ends. This goal lets anni change its own weights after training, in two ways. **Test-time training** adapts a throwaway copy of a few weights to the current context, then discards it. **Dream updates** run offline, like sleep: the model replays what it saw during the day, writes its own training data from it, trains a small adapter on that data mixed with pretraining replay, and keeps the adapter only if the evaluation suite says nothing got worse. An accepted adapter can stay separate or be merged into the weights; knowledge that was only in the context can be consolidated into the weights the same way (Cortex). Repeating the dream step on its own output makes it a slow, gated form of recursive self-improvement.

## What problem it solves (plain language)

- A local model never learns a user's code base, vocabulary or corrections; the same mistake comes back in every session.
- Fine-tuning by hand works, but it needs a person to collect data, run a job and check the result.
- Training directly on whatever the model reads is unsafe: it forgets older skills (catastrophic forgetting) and it can learn its own mistakes.

## How it works for a human (intuition, analogy)

The brain is often described as two systems: a fast one that stores the day's episodes, and a slow one that holds general knowledge and changes a little each night, when the episodes are replayed during sleep. Here the context window and an episode log are the fast system, the weights are the slow one, and the dream step is the night. A gate plays the part of the morning check: if the model is worse at its old tests after the night, the night is undone.

## Formal view (definitions, formulas, shapes, algorithms)

An update is a weight delta \(\Delta\). By default it is a low-rank adapter \(\Delta = BA\) on chosen matrices, \(A \in \mathbb{R}^{r \times D}\), \(B \in \mathbb{R}^{D \times r}\), \(r \ll D\), kept beside the frozen base \(\theta_0\), so a bad update is removed by deleting the adapter. It can also be merged into the weights themselves (see *Merge modes*).

**Test-time training (per request).** On a context \(c\), take \(k\) gradient steps on the next-token loss of \(c\) itself, with a fresh adapter \(\Delta_c\), then answer with \(\theta_0 + \Delta_c\) and discard \(\Delta_c\). Nothing persists.

**Dream step (offline, periodic).**

1. *Episodes.* The episode log \(E\) holds the day's sessions: prompts, answers, user corrections, test or tool results.
2. *Dreams.* The current model \(\theta_t\) turns each episode into training examples: restatements, question–answer pairs, worked fixes of the mistakes it made (self-edits, as in SEAL). Examples are kept only when a check passes: the code runs, the tests pass, the answer matches a correction.
3. *Replay.* The batch mixes dreams with a fraction \(\rho\) of pretraining windows, so the old distribution keeps its weight.
4. *Update.* Train the adapter on
   \[
   \mathcal{L} = \mathcal{L}_{\text{dream}} + \rho\,\mathcal{L}_{\text{replay}} + \beta\,\mathrm{KL}\bigl(p_{\theta_t}\,\|\,p_{\theta_0}\bigr)
   \]
   on held-out prompts; the KL term stops the model from drifting away from the base.

   For knowledge that was only in the context (a document, a code base, a correction), \(\mathcal{L}_{\text{dream}}\) is a context distillation, as in Cortex: the model imagines the questions it may be asked later about the context \(c\), answers them with \(c\) in the window (teacher), and the update trains the model without \(c\) (student) to give the same distribution:
   \[
   \mathcal{L}_{\text{dream}} = \sum_{q} \mathrm{KL}\bigl(p_{\theta_t}(\cdot \mid c, q)\,\|\,p_{\theta_t + \Delta}(\cdot \mid q)\bigr)
   \]
   The gain of having \(c\) in the context stays after \(c\) is gone.
5. *Gate.* Evaluate \(\theta_{t+1}\): held-out NLL (bits per byte), HellaSwag, `qbench/`, `taskbench/`, and a probe set built from the new episodes. Keep the adapter only if the old scores stay within a tolerance and the probe improves; otherwise roll back to \(\theta_t\).
6. *Merge.* Accepted deltas go into the weights, by one of the modes below.

**Merge modes.**

| Mode | What changes | Undo |
|---|---|---|
| Adapter | \(\Delta\) stays a separate file, loaded beside \(\theta_0\) | delete the file |
| Fold | \(\theta_0' = \theta_0 + \Delta\) after an accepted night, then a fresh adapter | keep \(\theta_0\) or \(\Delta\) to subtract it |
| Direct (gradient-free) | a closed-form edit of the FFN output matrix of a few blocks, computed from forward passes, no loss gradient (below) | snapshot of those matrices before the night |
| Combine | several independent deltas (one per document, project or user) summed or weighted, \(\theta = \theta_0 + \sum_i \lambda_i \Delta_i\) | drop or rescale one \(\Delta_i\) |

Every mode goes through the same gate, and every merge keeps what it needs to be undone. Direct writes are the hardest to undo cleanly once later nights build on them, so they keep a snapshot per night and a limit on how many nights back a rollback can go.

**Gradient-free write (DRM9).** The preferred direct mode writes into the weights by weight editing, with no loss and no backward pass. The FFN of block \(l\) is read as a key–value memory: its hidden activation \(h \in \mathbb{R}^{D_{FF}}\) is the key, and its output \(o = h W_2\) (\(W_2\) is \(D_{FF} \times D\)) is the value written into the residual stream.

1. *Keys.* Run the model on the dream questions \(q\) without the context. At the chosen positions, stack the keys of block \(l\) into \(K \in \mathbb{R}^{n \times D_{FF}}\).
2. *Targets.* Run it again with the context \(c\) before each \(q\). The residual stream after block \(l\) differs by \(\delta\) at the same positions. The target value is what the block writes today plus that difference, \(V^* = K W_2 + \delta\), so \(R = V^* - K W_2 = \delta\). Both are forward passes.
3. *Preservation.* \(C = \mathbb{E}[h^\top h]\) over pretraining windows, the second moment of the keys the block normally sees, gathered once per model with forward passes (as `scripts/lm_edit.c` already gathers moments of \(o\)).
4. *Edit.* The least-squares update that maps the new keys to their targets while moving the old outputs as little as possible:
   \[
   \Delta W_2 = \bigl(K^\top K + \lambda C\bigr)^{-1} K^\top R
   \]
   one \(D_{FF} \times D_{FF}\) solve per block (4096 × 4096 at the 1B shape). Optionally, as in AlphaEdit, project \(\Delta W_2\) onto the null space of \(C\)'s top eigenvectors so the outputs on ordinary text do not move at all.
5. Spread \(\delta\) over a few consecutive blocks (MEMIT) instead of writing it all in one, then gate as usual.

Cost: forward passes and one linear solve per block, seconds rather than a fine-tune. Where ROME and MEMIT find the target value with a small gradient search, here the target comes from the context forward pass, so the whole edit is gradient-free.

Limits: a closed-form write stores associations (facts, names, a project's conventions). The weight-space edits on talk-170m showed that an edit can remove a behaviour but not add a skill, and the same is expected here. When the gate rejects the edit, or the knowledge is a skill rather than a fact, the night falls back to a gradient update into an adapter, which can then be folded.

Each night writes a record: episodes used, dreams kept and rejected, scores before and after, accept or roll back.

**Later: fast weights.** Instead of gradient steps at test time, a memory layer whose weights are updated in the forward pass (Titans, TTT layers) learns the context as it reads it. This is an architecture change and comes after the adapter path works.

## How it shows up in this repo

- Nothing yet. Roadmap items **DRM1–DRM8** in the README.
- Building blocks that exist: `lm train --resume` on masked ids (**TALK4**), `qbench/`, `taskbench/`, `anni lm hellaswag`, the held-out validation files.
- Building blocks still missing: adapters, `lm eval` (**EV2**), a run manifest (**OPS1**).
- The checkpoint format already stores whole matrices, so a fold or a direct write produces an ordinary checkpoint that every tool can load.

## Pitfalls

- **Forgetting.** Training on a narrow stream erases skills that the stream never exercises. Replay, the KL term and the gate are all there for this.
- **Learning its own mistakes.** A model that writes its own training data can reinforce its errors (model collapse). Only examples that an outside check confirms are kept; unverifiable dreams are dropped.
- **Gaming the gate.** A model that improves itself against a fixed test set eventually fits the test set. The gate needs held-out sets that the dream step never reads, refreshed from time to time.
- **Privacy.** The episode log holds everything the user typed. It stays local, and the user can see and delete it.
- **Control.** Every weight change is logged, can be undone, and can be turned off; nothing updates the weights without passing the gate.
- **Cost.** A night is a short fine-tune: it competes with training runs for the one GPU.
- **Merged deltas interfere.** Two deltas that each pass the gate alone can conflict when summed. A combined set is gated as a whole, not delta by delta.

## Related

- [1B run plan](run1b-plan.md): the model this would first run on.
- [HellaSwag](hellaswag.md): one of the gate's scores.
- [Weight-space edits](weight-space-edits.md): the gradient-free edits already done on talk-170m (`scripts/lm_edit.c`).

## References

- McClelland, McNaughton and O'Reilly, *Why there are complementary learning systems in the hippocampus and neocortex*, 1995.
- Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*, 2017.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- Sun et al., *Learning to (Learn at Test Time): RNNs with Expressive Hidden States*, 2024.
- Akyürek et al., *The Surprising Effectiveness of Test-Time Training for Abstract Reasoning*, 2024.
- Behrouz, Zhong and Mirrokni, *Titans: Learning to Memorize at Test Time*, 2024.
- Zweiger et al., *Self-Adapting Language Models* (SEAL), 2025.
- Zhang et al., *Cortex: Consolidating Context into Parametric Memory*, arXiv:2610.20399, 2026 (prospective queries, context distilled into LoRA or FFN updates that can be merged; on a 14B model, after 50 facts added one by one, 88.9% of the in-context gain kept and 99.8% of the other scores; technical report, not peer reviewed).
- Ilharco et al., *Editing Models with Task Arithmetic*, 2023 (adding and subtracting weight deltas).
- Meng et al., *Locating and Editing Factual Associations in GPT* (ROME), 2022.
- Meng et al., *Mass-Editing Memory in a Transformer* (MEMIT), 2023.
- Fang et al., *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models*, 2025.
- Zheng et al., *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*, arXiv:2609.14858, 2026: a "dream" loop that replays past searches to improve an agent's search policy; the weights never change, so it is the name's source more than a method used here.
- Shumailov et al., *AI models collapse when trained on recursively generated data*, 2024.
