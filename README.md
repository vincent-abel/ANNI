# ANNI

**A Transformer language model you can train and chat with, written from scratch in C and CUDA. No PyTorch, no autograd, no machine-learning framework.**

ANNI started as a single neuron. It grew, one tested step at a time, into a full training stack: hand-written backpropagation, a BPE tokenizer, Adam and Muon, BF16 and FP8 on the GPU, checkpoints that survive a crash. It trains models of up to 1 billion parameters on one 16 GB consumer card. The name is a pun on **ANN** (artificial neural network) and **AI**.

- **Download a model and chat:** 185M parameters, trained here from random weights.
- **Train your own in minutes:** from Wikipedia text to readable sentences on one GPU.
- **Learn how it works:** [more than 100 short notes](docs/README.md), one per building block, from the neuron to flash attention.

> **Set your expectations.** This is a small model trained by one person on one gaming GPU. It is fluent and often wrong. The interesting part is that every line that makes it talk is in this repository.

![Demo: three questions to the 185M model in the terminal chat](docs/chat.webp)

<sub>The 185M model on an RTX 5070 Ti, in real time. Right, right, then confidently absurd.</sub>

## Chat with it

You need Linux, an NVIDIA GPU with 3 GB of free memory, the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads), a C compiler, `make`, `curl` and `libncurses-dev`.

```bash
git clone https://github.com/vincent-abel/ANNI.git && cd ANNI
make cuda                 # about a minute
scripts/fetch_model.sh    # 739 MB
./anni chat --model models/anni-185m-chat.bin
```

Real answers to single questions, picked to show both sides (`--temperature 0`, the last one cut short):

```text
User: What is the capital of Japan?
Assistant: The capital of Japan is Tokyo.

User: Who wrote Romeo and Juliet?
Assistant: The Roman Catholic Church

User: Give me three tips to sleep better.
Assistant: 1. Create a bedtime routine and set a clear schedule for your day.
2. Create a bedtime routine and set a clear schedule for your day.
3. Create a bedtime routine and set a clear schedule for your day.
```

It passes 5 of 20 general questions and 7 of 20 small coding questions in [`qbench/`](qbench/README.md), and none of the 20 multi-file tasks in [`taskbench/`](taskbench/README.md).

Without a GPU, `make` builds a CPU version. It runs the tests and the small examples, but it is too slow to chat.

## Train your own

This model is too small to be useful. The point is to watch random weights learn to write, on your own machine, with nothing hidden.

This fetches 50 MB of Simple English Wikipedia, builds a vocabulary and trains a small model from random weights. The training takes about two minutes on an RTX 5070 Ti.

```bash
MAX_MB=50 scripts/fetch_wiki.sh
mkdir -p models
./anni lm train --data data/wiki_simple.txt --stream --window 128 --stride 128 \
    --tokenizer bpe --vocab-size 8192 --val-frac 0.01 \
    --d-model 384 --heads 6 --d-ff 1536 --blocks 6 \
    --batch 64 --epochs 2 --lr 0.001 --bf16 --flash-attn -d --out models/first.bin
./anni lm generate --model models/first.bin --prompt "The city of Paris is" \
    --tokens 60 --temperature 0.7 --top-k 40
```

It invents everything, in sentences that look like Wikipedia:

```text
The city of Paris is the capital of the Parma region of Salzzza.
The province of Macservo was divided into four districts.
```

To start smaller, `./anni xor` trains a tiny network on the XOR function, on the CPU. For the large runs, see [the training notes](docs/README.md) and `scripts/talk170m_run.sh`.

## Look inside

ANNI comes with a 3D viewer of what a model holds in its layers.

![The latent viewer: points start mixed, then separate into three groups, layer after layer](docs/latent.webp)

Each point is one token of real text, inside the 1B model after 3.4B tokens of training. In the first layer, English, French and code are tangled together. By the last one they form three groups, although nobody ever told the model which was which. Most of the sorting happens in the last third of the layers. The map squeezes 1,536 dimensions into three, so read the groups, not the exact distances.

To explore the vocabulary of the model you downloaded (needs `libglfw3-dev`):

```bash
make latent
./anni-probe --model models/anni-185m-chat.bin --out models/latent-185m
./anni-latent models/latent-185m    # about a minute the first time
```

Drag to turn, scroll to zoom, click a token to see its nearest neighbours. To follow text through the layers, as above, see [the viewer's notes](docs/latent-space-viewer.md).

## The models so far

All trained on one RTX 5070 Ti (16 GB).

| Model | Parameters | Tokens read | HellaSwag | Status |
|---|---|---|---|---|
| **talk-170m** | 185M | 3.8B | not measured | Finished, [download](https://github.com/vincent-abel/ANNI/releases) |
| **run555m** | 555M | 12.0B of 15.6B | 36.9% at 10.2B tokens | Stopped at 77% |
| **run1b** | 1.0B | 4.8B of 15.6B | 36.0% at 3.4B tokens | Paused at 31% |

HellaSwag asks the model to pick the right ending of a sentence among four, so chance is 25%. The score is the length-normalized one, on all 10,042 questions; see [docs/hellaswag.md](docs/hellaswag.md).

The training text is FineWeb-Edu, permissively licensed GitHub code and, for the two larger models, French from FineWeb-2. The chat examples come from SmolTalk and OASST2; see [docs/talk-170m-data.md](docs/talk-170m-data.md).

## Papers

- [ANNI: A Transformer Language-Model Training System Written from Scratch in C and CUDA](https://doi.org/10.5281/zenodo.24226038) (November 2026)
- [Twelve Silent Defects in a From-Scratch C and CUDA Transformer Trainer](https://doi.org/10.5281/zenodo.24256086) (November 2026): how stale GPU caches passed for numerical instability, and how one bug let the loss fall while the model trained on the wrong targets.

Both are preprints, not peer reviewed.

## Find your way around

| Folder | What is in it |
|---|---|
| `net/` | Neurons, layers, the first small networks |
| `num/` | Vectors, matrices, tensors, and the CUDA kernels |
| `lang/` | Tokenizer, attention, Transformer blocks, training, generation |
| `cli/` | The chat and the training screen |
| `latent/` | The 3D viewer |
| `docs/` | One note per building block, with the maths and the pitfalls |
| `qbench/`, `taskbench/` | The two test sets |

## Build and test

```bash
make            # CPU version
make test       # CPU tests, one or two minutes
make cuda       # GPU version
make test-gpu   # GPU tests
make latent     # the viewer (needs libglfw3-dev)
```

`make cuda` looks for the toolkit in `/usr/local` and builds for the card in the machine. To choose: `make cuda CUDA_HOME=/path/to/cuda GPU_CAP=8.9`.

The code has only been run on an RTX 5070 Ti, with CUDA 13.3. It compiles for RTX 30 and 40 cards, but nobody has tried it there yet. If you do, [open an issue](https://github.com/vincent-abel/ANNI/issues) with your card, your CUDA version and what happened, good or bad.

## What is next

Fast generation for the 1B model, whose newer architecture still goes through the slow path, then the rest of its training. The full list, done and open, is in the [roadmap](docs/roadmap.md).

## License

[GPL-3.0](LICENSE)
