# Held-out eval during training: log perplexity with an error bar

## Abstract

`--eval-every-tokens N` makes the trainer measure the model on held-out text every `N` tokens, always on the same `--eval-windows` windows spread over the whole validation file. Each eval logs the log perplexity (mean NLL per token, in nats), its standard error, the perplexity and the bits per byte. The live dashboard shows the latest value as a tile and every eval as a point with an error bar on the loss chart.

## What problem it solves (plain language)

The "training loss" on the dashboard is a running average of the loss on the batches the model is learning from: noisy, measured on text it is fitting at that moment, and wrong for a while after every resume. The held-out probe that existed ran every 5% of the epoch (about once a day at the 1B shape) and read the first windows of the validation file, a few documents of one source. Neither gave a number to trust, or to compare with another run.

## How it works for a human (intuition, analogy)

A fixed exam, given at regular times, with the same questions each time and questions the student never studied. The score on the same exam can be compared from one time to the next; the error bar says how much the score would move with another draw of questions.

## Formal view (definitions, formulas, shapes, algorithms)

- **Windows.** Of the \(W\) windows of the validation file (stride = window), eval window \(i\) of \(K\) is window \(\lfloor iW/K \rfloor\) (`lm_eval_window`): evenly spread, so every part of the file (web, code, French) is in proportion. The same \(K\) windows every time.
- **Log perplexity.** Each window \(w\) gives its mean NLL per predicted token \(\ell_w\) (nats). The eval reports
  \[
  \bar\ell = \frac{1}{K}\sum_w \ell_w, \qquad \mathrm{SE} = \sqrt{\frac{1}{K(K-1)}\sum_w (\ell_w - \bar\ell)^2}, \qquad \mathrm{ppl} = e^{\bar\ell}.
  \]
- **Bits per byte.** \(\mathrm{bpb} = \bar\ell / \ln 2 \,/\, (\text{bytes per token})\), with bytes per token measured once on the same \(K\) windows by decoding them with the run's vocabulary. Bits per byte compares runs with different tokenizers.
- **Schedule.** An eval runs when the absolute token count \(((\text{epochs done}) \cdot W_{\text{train}} + \text{window}) \cdot T\) passes a multiple of \(N\). It is counted from the start of the run, so a resume continues the same schedule instead of starting a new one.
- **Log line:** `eval at 1300096 tokens: val NLL 6.8521 +- 0.0894 (ppl 945.87, 2.0360 bits/byte, 64 windows)`.

## Complexity / numerical pitfalls / design choices

- **Cost.** One forward pass over \(K \cdot T\) tokens, about \(2N_{\text{params}} K T\) operations. At the 1B shape, \(K = 1024\) windows of 1024 tokens is about \(2\cdot10^{15}\) operations, 30–40 s. Every 100M tokens (about 2 h) that is under 1% of the run.
- **What the error bar means.** The SE is the uncertainty of \(\bar\ell\) as an estimate of the whole validation file. Two evals on the same windows differ by much less noise than that, since the windows are the same; a change smaller than the SE between two evals is still real if it persists.
- **Size it for the precision wanted.** The SE falls as \(1/\sqrt{K}\). Windows of 1024 tokens vary by about 0.3–0.6 nats, so 1024 windows give an SE near 0.01–0.02.
- **FP32.** The packed probe computes the log-sum-exp in FP32 on the device; it differs from the FP64 per-window path by about \(10^{-5}\).
- **The other probes changed too.** The start, mid-epoch and end-of-epoch probes, and `lm_nll_windows`, now also read spread windows instead of the first \(K\). Their values are not directly comparable with logs from before this change, such as the 555M run's.
- **Without `--eval-every-tokens`** the old probe at every 5% of the epoch runs, without the error bar.

## How it shows up in this repo

- [`lang/lm_train.c`](../lang/lm_train.c): `lm_eval_window`, `probe_stats`, `train_eval_report`, the trigger in the corpus loop.
- [`main.c`](../main.c): `--eval-every-tokens`, `eval_set_bytes` (bytes per token of the eval windows).
- [`scripts/dashboard.py`](../scripts/dashboard.py): the `EVAL` pattern, the held-out tile, the points on the loss chart.

## Use

```text
anni lm train ... --val-data data/mix100k_val_ids.bin \
    --eval-windows 1024 --eval-every-tokens 100000000 -d
```

## Related

- [1B run plan](run1b-plan.md), [Run control](run-control.md), [Throughput dashboard](throughput-dashboard.md)
