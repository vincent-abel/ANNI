# Dream updates: learning after training

## Abstract

A trained model today is frozen: what happens in a chat is gone when the chat ends, and a mistake comes back in every session. This goal makes anni keep learning, in its own weights. During the day it works and logs every episode with its outcome: tests passed or failed, tool errors, user corrections. At night it goes back over its failures, retries them until an outside check says an attempt worked, and trains all its weights on what it found: the successful attempts, failure-versus-fix pairs, and the knowledge that was only in its context. Pretraining replay and a tie to the previous night's model limit forgetting, and a gate keeps the new weights only if the failures now pass and nothing else got worse. Each night starts from the last one, so the model drifts, slowly and checked, wherever its failures take it: a gated form of recursive self-improvement.

## What problem it solves (plain language)

- A local model never learns from its mistakes: the same failing test, the same wrong API, the same misunderstood instruction, every day.
- Fine-tuning by hand works, but it needs a person to collect the failures, write the fixes, run a job and check the result.
- Training directly on whatever the model reads is unsafe: it forgets older skills (catastrophic forgetting), and it can learn its own mistakes.

## How it works for a human (intuition, analogy)

A student who fails an exercise does not just read the answer key. That night they redo the exercise until they get it right, then a few similar ones, and the next morning they get it right the first time. They also do not forget the rest of the course. Here the day's work is the exercise, the tests and the user are the answer key, the night is the practice, and the morning check makes sure the rest of the course is still there; if it is not, the night is undone.

## Formal view (definitions, formulas, shapes, algorithms)

### Weights

There is no frozen base. The model is \(\theta_t\) after night \(t\), and night \(t+1\) trains **all** its weights. The anchor is the previous accepted model \(\theta_t\), not the original: the model can move far over many nights, but only a little per night. Every accepted night is a full checkpoint (2 GB in BF16 at 1B); the last \(N\) are kept for rollback.

### Day: the episode log

Each episode records the prompt, the context, the model's answer and its **outcome**, from a signal outside the model:

- tests or a build run on the code it wrote: pass or fail, with the error output;
- tool calls: success, or the error returned;
- the user: a correction, an edit of the answer, a rejection, or nothing;
- `taskbench/`-style tasks: the checker's verdict.

The model cannot write to the log or to the checks: an outcome it could change is not a signal.

### Night: learning from failure

For every failed episode \(e\) with task \(x\):

1. **Retry.** Sample \(k\) attempts (for example 8) with the failure in the context: the wrong answer and the error message or the correction. Run each through the same check. Also retry *without* the hint, to see whether the model can already find the answer alone.
2. **Variants.** The model writes a few variants of the task (other inputs, another file, the same bug elsewhere), each with its own check, so the night teaches the lesson and not one answer.
3. **Learning signal**, from what the retries found:
   - **Success found → imitation.** Train on the successful attempt as the answer to the *original* prompt, without the hint, so next time it is right the first time (expert iteration, STaR's rationalization):
     \(\mathcal{L}_{\text{fix}} = -\log p_\theta(y^+ \mid x)\).
   - **Failure and fix → preference.** The failed answer \(y^-\) and a fix \(y^+\) (found by a retry, or the user's correction) form a pair, trained with DPO against the anchor \(\theta_t\):
     \[
     \mathcal{L}_{\text{pair}} = -\log \sigma\Bigl(\beta \log \tfrac{p_\theta(y^+\mid x)}{p_{\theta_t}(y^+\mid x)} - \beta \log \tfrac{p_\theta(y^-\mid x)}{p_{\theta_t}(y^-\mid x)}\Bigr)
     \]
     This pushes the failure down, not only the fix up.
   - **Several scored attempts → reinforcement.** With rewards \(r_i\) from the check, a group-relative policy gradient (GRPO): advantage \(A_i = (r_i - \bar r)/\sigma_r\) over the \(k\) attempts at the same task, update \(\sum_i A_i \nabla \log p_\theta(y_i \mid x)\). Partial credit (tests passed out of tests run) helps a small model, which often fails all attempts.
   - **No success found → no update** for that task. It goes to a *still-failing* list and is retried the next nights, when the model may have learned what it needs from other fixes.
4. **Context consolidation (Cortex).** Knowledge that was only in the context (a document, a code base, an API's real signature) is distilled into the weights: the model imagines questions it may be asked later, answers them with the context (teacher), and learns to give the same distribution without it (student):
   \(\mathcal{L}_{\text{ctx}} = \sum_q \mathrm{KL}\bigl(p_{\theta_t}(\cdot \mid c, q)\,\|\,p_\theta(\cdot \mid q)\bigr)\).
5. **Replay and anchor.** Each batch mixes in a fraction \(\rho\) of pretraining windows, and the update pays a KL to the previous model on ordinary prompts:
   \[
   \mathcal{L} = \mathcal{L}_{\text{fix}} + \mathcal{L}_{\text{pair}} + \mathcal{L}_{\text{RL}} + \mathcal{L}_{\text{ctx}} + \rho\,\mathcal{L}_{\text{replay}} + \gamma\,\mathrm{KL}\bigl(p_{\theta_t}\,\|\,p_\theta\bigr)
   \]
6. **Gate.** Evaluate \(\theta_{t+1}\):
   - the night's failures, answered *without* hints: they must now pass more often (the probe);
   - held-out variants of them, never trained on: the lesson must transfer;
   - held-out bits per byte, HellaSwag, `qbench/`, `taskbench/`: within a tolerance of \(\theta_t\);
   - a fixed baseline set compared with the original model, so a slow drift over many nights is seen even when each night passes.

   Accept, or roll back to \(\theta_t\).
7. **Record.** Each night writes what it used, what it found, what it trained on and the scores before and after.

### Memory and time on the 5070 Ti

A full update of 1B needs the training memory of the 1B run: BF16 weights, FP32 gradients, Muon momentum for the block matrices and AdamW moments for the table, about 9 GB plus activations, so about 12 GB (see the [1B run plan](run1b-plan.md)). R1B5 (BF16 master weights) and R1B6 (Muon) are prerequisites. The optimizer state is saved with each night, so the next night continues it. The night needs the card nearly to itself.

Rough cost for a day with 50 failures: retries and variants generate about 0.5M tokens and run their checks (the largest part, 10–30 min); training on about 1–2M tokens with replay at \(6N\) per token takes a few minutes; the gate takes 5–15 min. About **30–60 minutes** a night, to be measured.

### Faster paths

- **Gradient-free edit (DRM9).** For a plain fact or association (a name, a signature, a convention), a closed-form write into the FFN output matrices of a few blocks, from forward passes only. The FFN of block \(l\) is a key–value memory: key \(h \in \mathbb{R}^{D_{FF}}\), value \(o = h W_2\).
  1. Keys \(K\) from the questions without the context; target change \(R = \delta\), the difference in the residual stream after block \(l\) when the context is present.
  2. Preservation statistics \(C = \mathbb{E}[h^\top h]\) on pretraining windows (as `scripts/lm_edit.c` gathers moments of \(o\)).
  3. \(\Delta W_2 = (K^\top K + \lambda C)^{-1} K^\top R\), one \(D_{FF} \times D_{FF}\) solve per block, optionally projected onto the null space of \(C\)'s top eigenvectors (AlphaEdit), spread over a few blocks (MEMIT).

  Seconds instead of a night, and gated the same way. It stores associations, not skills: the weight-space edits on talk-170m removed a habit but could not add an ability. Failures that need a skill go to the night.
- **Test-time training (per request).** A few gradient steps on the current context, then answer, then discard. A full copy of the weights per request does not fit beside the served model, so this one path uses a throwaway low-rank adapter.
- **Later: fast weights.** A memory layer whose weights change in the forward pass (Titans, TTT layers) learns the context as it reads it. An architecture change, after the night works.

## How it shows up in this repo

- Nothing yet. Roadmap items **DRM1–DRM10** in the README.
- Building blocks that exist: `lm train --resume` on masked ids (**TALK4**), `qbench/` and `taskbench/` (checks that run code), `anni lm hellaswag`, the held-out validation files, `scripts/lm_edit.c` (**TALK7**).
- Building blocks still missing: BF16 masters and Muon (**R1B5**, **R1B6**), `lm eval` (**EV2**), a run manifest (**OPS1**), DPO (**ALN3**), a policy-gradient loop (**ALN4**), adapters for test-time training.

## Pitfalls

- **Forgetting is the main risk.** Training all the weights on a narrow stream of failures erases what the stream never exercises. Replay, the KL to the previous model, the gate and the fixed baseline set are all there for this.
- **Slow drift.** Each night can pass its gate while a hundred nights together wander off. The fixed baseline against the original model catches it.
- **Learning the answer, not the lesson.** Training on one fixed task teaches that task. Variants and the held-out variants in the gate test the transfer.
- **Learning its own mistakes.** Only attempts that an outside check confirms become training targets; unverifiable dreams are dropped (model collapse).
- **Gaming the check.** A model rewarded by a check learns to satisfy the check: delete the failing test, catch every exception, print what the test expects. The checks run outside its reach, the gate's sets are never trained on and are refreshed, and fixes that touch tests are flagged.
- **No success, no signal.** A small model often fails all \(k\) retries. The still-failing list, partial credit and the user's corrections are what move it.
- **Privacy.** The episode log holds everything the user typed. It stays local, and the user can see and delete it.
- **Control.** Every night is logged and can be undone, and the night can be turned off.

## Related

- [1B run plan](run1b-plan.md): the model, and the memory work a full update needs.
- [HellaSwag](hellaswag.md): one of the gate's scores.
- [Weight-space edits](weight-space-edits.md): the gradient-free edits already done on talk-170m.

## References

- McClelland, McNaughton and O'Reilly, *Why there are complementary learning systems in the hippocampus and neocortex*, 1995.
- Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*, 2017.
- Zelikman et al., *STaR: Bootstrapping Reasoning With Reasoning*, 2022 (train on found successes; rationalization with the answer as a hint).
- Rafailov et al., *Direct Preference Optimization*, 2023.
- Shao et al., *DeepSeekMath* (GRPO), 2024.
- Zweiger et al., *Self-Adapting Language Models* (SEAL), 2025.
- Zhang et al., *Cortex: Consolidating Context into Parametric Memory*, arXiv:2610.20399, 2026 (prospective queries; technical report, not peer reviewed).
- Meng et al., *Mass-Editing Memory in a Transformer* (MEMIT), 2023; Fang et al., *AlphaEdit*, 2025.
- Hu et al., *LoRA*, 2021 (test-time adapters only).
- Sun et al., *Learning to (Learn at Test Time)*, 2024; Akyürek et al., *The Surprising Effectiveness of Test-Time Training for Abstract Reasoning*, 2024.
- Behrouz, Zhong and Mirrokni, *Titans: Learning to Memorize at Test Time*, 2024.
- Zheng et al., *Dream-RSI*, arXiv:2609.14858, 2026: replays past searches to improve an agent's search policy; the weights never change, so it is the name's source more than a method used here.
- Shumailov et al., *AI models collapse when trained on recursively generated data*, 2024.
