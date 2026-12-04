# Run control: pause, save, stop and restart a running training

## Abstract

`anni lm train` takes four signals: pause or resume, save now, and save-and-stop. The live dashboard has a button for each, plus Restart, which stops the run, waits for its save, and starts the run's driver again so it resumes from that checkpoint. Every save stores the window reached, so nothing between the save and the stop is trained twice or skipped.

## What problem it solves (plain language)

A run of several days or weeks needs the card for other things now and then (a game, a model to serve, a driver update), and sometimes a fix in the code. Before this, the choices were to wait for the 30-minute checkpoint and kill the process, losing up to 30 minutes, or to kill it at once and lose more. The tower UI could pause and save, but only in its own terminal, not in a run started by a driver in tmux.

## How it works for a human (intuition, analogy)

A pause button on a long download: the work stays where it is and goes on later. Save is "write my progress to disk now". Stop is "save, then quit cleanly". Restart is "stop, then start the same program again", which picks up from the save, useful after rebuilding the binary with a fix.

## Formal view (definitions, formulas, shapes, algorithms)

**Signals** (`main.c`, for `lm train` without the tower UI; the handlers are installed before setup, so a signal during setup is not lost):

| Signal | Effect | Takes effect |
|---|---|---|
| `SIGUSR2` | toggle pause; the process waits between steps, GPU memory still held | next step boundary |
| `SIGUSR1` | write a checkpoint | next step boundary, or at once while paused |
| `SIGTERM`, `SIGHUP` | write a checkpoint, then exit with status **3** | next step boundary, or at once while paused |

The handlers only set flags in a `train_control`. The training loop reads them once per step in `train_control_point` ([`lang/lm_train.c`](../lang/lm_train.c)). The log gets `paused`, `resumed`, `saved checkpoint PATH on request (epoch E, window I)` and `stopped on request; saved checkpoint PATH (epoch E, window I/N)`.

**What a save stores.** Like the `--ckpt-minutes` save, it stores the number of full epochs done and the window reached in the current one. The next `--resume` rebuilds the same shuffle and starts at that window ([Mid-epoch checkpoints](mid-epoch-checkpoints.md)).

**Exit status 3** means "stopped on request, resume later". A driver that runs with `set -e` (as `scripts/run555m.sh` does) then ends without marking the step done, so its next start resumes pretraining instead of moving on to the fine-tune.

**Dashboard** ([`scripts/dashboard.py`](../scripts/dashboard.py)):

- It finds the trainer as the `anni lm train` process under the panes of the run's tmux session, and signals it.
- Pause and Resume send `SIGUSR2` only when the state changes. The dashboard counts its own toggles, and takes the starting state from the log when it first sees a trainer, so a double click cannot flip the pause twice.
- Restart sends `SIGTERM`, waits for the process to exit (up to 30 min, for the save) and for the tmux session to close, then runs the driver, `scripts/SESSION.sh` unless `--driver` names another. With no trainer running, the same button says Start.
- `POST /control/{pause,resume,save,stop,restart}` needs the header `X-Anni-Control: 1`. A page from another site cannot send a custom header without a CORS preflight, which this server never answers, so a web page cannot press the buttons for you.
- The exported snapshot page (`--export`) has no buttons.

## Complexity / numerical pitfalls / design choices

- **A step is the unit.** At 128 microbatches per step, a pause or stop waits for the step in progress: about 10 s at the 1B shape.
- **Paused keeps the GPU memory.** Use Stop to free the card; Start brings the run back.
- **No authentication.** Anyone who can reach the page can pause or stop the run. Keep the dashboard on a private interface (`dashboard.local.json`).
- **Fixed before this change:** the "save now" path of the tower UI, and a stop from it, wrote "epoch finished" in the middle of an epoch, so a resume would have skipped the rest of the epoch. Both now store the window reached.
- **Streaming mode** has no window index: a save or stop there resumes at the start of the epoch.
- **Ctrl-C** still kills at once, without a save. Use `kill -TERM PID` for a clean stop from a shell.

## How it shows up in this repo

- [`main.c`](../main.c): `train_signal`, `train_signals_install`, exit status 3.
- [`lang/lm_train.c`](../lang/lm_train.c): `train_control_point`, `train_maybe_save`, the stop path of both training loops, `lm_train_stopped`.
- [`lang/train_progress.h`](../lang/train_progress.h): `train_control`, `lm_train_stopped`.
- [`scripts/dashboard.py`](../scripts/dashboard.py): the `Control` class, `POST /control/…`, the button bar.

## Use

```text
kill -USR2 PID     # pause, again to resume
kill -USR1 PID     # save now
kill -TERM PID     # save and stop (exit 3); --resume continues
scripts/dashboard.py --session run1b    # buttons; Restart runs scripts/run1b.sh
```

## Related

- [Mid-epoch checkpoints](mid-epoch-checkpoints.md), [Checkpoint and resume](checkpoint-and-resume.md)
- [Throughput dashboard](throughput-dashboard.md)
- [1B run plan](run1b-plan.md)
