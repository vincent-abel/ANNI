# Runtime model shape

## Abstract

The model's width, head count, FFN size and depth are runtime values, not compile-time macros. A checkpoint already stores its shape in its header; loading it now builds the model to that shape, and a new model takes its shape from `--d-model`, `--heads`, `--d-ff` and `--blocks`. One binary loads talk-170m, the 555M run and any later shape.

## What problem it solves (plain language)

Every size used to be a `#define` in `lang/lm_config.h`. Each model needed its own build: the 555M run's driver rewrote the header with `sed` and compiled a private copy of the tree, and a binary refused any checkpoint of another shape. Comparing two models, or adding a new one, meant another build.

## How it works for a human (intuition, analogy)

The old way printed the room's dimensions on every piece of furniture. Now the furniture reads them from the floor plan, and the floor plan comes with the house: open a checkpoint and the model takes the checkpoint's measurements.

## Formal view (definitions, formulas, shapes, algorithms)

- `lm_shape { d_model, n_heads, d_ff, n_blocks }` in [`lang/lm_config.h`](../lang/lm_config.h), one global `lm_shape_cur`.
- `LM_D_MODEL`, `LM_N_HEADS`, `LM_D_HEAD`, `LM_D_FF` and `LM_N_BLOCKS` are now expressions that read it, so the code that used the macros is unchanged.
- `lm_shape_set(D, H, FF, L)` checks `D % H == 0` and that every value is at least 1.
- The first `lm_create` freezes the shape for the process. Asking for another shape after that fails with a message, and so does loading a checkpoint of another shape. Static buffers sized on first use (in `lang/lm.c`, `latent/probe.c`) can therefore never be reused at a different size.
- `lm_load` reads `D, heads, FF, ctx, blocks, vocab` from the header (format unchanged) and calls `lm_shape_set` before creating the model. The stored context only has to be at most `LM_MAX_CTX`, which stays a compile-time limit.
- `anni lm …` reads `--d-model`, `--heads`, `--d-ff` and `--blocks` before any command. They apply to a new model; a loaded checkpoint keeps its own shape.

## How it shows up in this repo

- [`lang/lm_config.h`](../lang/lm_config.h): the struct, the macros, `LM_DEFAULT_*` (the shape used when nothing sets one).
- [`lang/lm.c`](../lang/lm.c): `lm_shape_cur`, `lm_shape_set`, `lm_shape_freeze` (called from `lm_create_with`).
- [`lang/lm_serialize.c`](../lang/lm_serialize.c): the loader sets the shape from the header instead of comparing it with the build.
- [`main.c`](../main.c): `lm_shape_from_args`.
- [`Makefile`](../Makefile): `make test` and the latent viewer set their default shape with `-DLM_DEFAULT_D_MODEL=…` and friends. The old `-DLM_D_MODEL=…` is refused at compile time.
- Test: `test_lm_shape_guard`.

## Pitfalls

- **Rebuild from clean once.** The Makefile does not track header dependencies, so objects compiled before this change still hold the old constants. Mixed with new ones they build blocks of the wrong size and crash in `lm_adam_create`. Run `make clean` first.
- **One shape per process.** A tool that needs two models of different shapes at once (a draft model for speculative decoding, a distillation teacher) has to move the shape into each model's structs first.
- **Without `--stride`, `lm train` takes every window at stride 1.** On a small file and the CPU build that is slow; pass `--stride` equal to the window for one pass.

## Related

- [Checkpoint and resume](checkpoint-and-resume.md), [LM weight serialization](lm-weight-serialization.md)
- [1B run plan](run1b-plan.md): step R1B1
