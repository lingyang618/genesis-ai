# Genesis — Birth of an AI

[日本語](README.md) · [中文](README_ZH.md) · English


[Open the interactive lab](https://lingyang618.github.io/genesis-ai/) · v0.1.0

![Genesis — local training, measured learning curves and controlled experiments](docs/images/project-preview.jpg)

## WHY — Watch learning happen

Genesis follows a small language model from random weights to its first signs of
language structure. It is an educational research pilot: real training records,
inspectable code and modest claims. All generation comes from locally trained
PyTorch models. No external LLM generation API or simulated training results.

## WHAT — Three models, three seeds

| Model | Parameters | Available history |
|---|---:|---|
| Learned character Bigram | 4,225 | Current character only |
| Full causal Transformer | 421,632 | Up to 64 input characters |
| Local causal Transformer | 421,632 | 8 per layer; at most 15 across two layers |

The decoder has two pre-norm blocks, width 128, four heads, learned positional
embeddings, a 4× GELU MLP, residual connections and an untied output projection.
No dropout or learning-rate schedule. A train-only 65-character vocabulary keeps
the mechanics visible, at the cost of inefficient long-range semantic modeling.

The buildless site defaults to Japanese, with Chinese and English switching.
Inspect nine stages per run, including initialization, unedited fixed-prompt
generation, next-character probabilities, loss and layer/head attention:
81 stages and 162 prompt observations. The decorative globe is explicitly an
illustration, not a measured activation.

## HOW — Reproduce and inspect

Recorded environment: Python 3.13.3, PyTorch 2.15.0. Reuse a suitable environment,
or create a local one. No frontend dependencies or NumPy are required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m genesis.train --config configs/smoke-cpu.json --out runs/my-smoke
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). To view the already exported
site, only the last command is needed. Use HTTP rather than `file://` because the
site fetches JSON. `docs/` can be served directly by GitHub Pages. Code is MIT licensed; the demo is served through GitHub Pages.


### Minimal workflow versus full experiment reproduction

The commands above check installation, tests, a 30-update smoke run and serving
the existing site. To reproduce all nine runs and verify 81 new checkpoints,
use separate outputs so the published evidence remains unchanged:

```sh
python -m genesis.experiment --device auto --root runs/reproduction
python -m genesis.export --root runs/reproduction --destination runs/reproduction-export
python -m genesis.verify --root runs/reproduction --site runs/reproduction-export
```

The experiment refuses existing outputs. For a new suite use another `--root`,
and pass that root to export and verify. Per-run configurations are saved under
`configs/`. To generate locally or resume a checkpoint:

```sh
python -m genesis.generate runs/final/full-seed-42/step-001200.pt --prompt 'ROMEO:' --tokens 200 --device cpu
python -m genesis.train --config configs/full-seed-42.json --out runs/resumed-full-42 \
  --resume runs/final/full-seed-42/step-000600.pt
```

Resume requires the original settings, including device, corpus and training
source hashes. Use trusted checkpoints only; loading uses `weights_only=True`.
Checkpoints are intentionally not included in Git. A fresh clone must train
before checkpoint-dependent commands and full artifact verification can run.

### Predeclared experimental protocol

- Corpus: 1,115,394 characters. Contiguous 90/10 split: 1,003,854 training and
  111,540 validation characters. Vocabulary fits training only; zero unknown
  validation characters. Windows and targets never cross the split boundary.
- Seeds: 17, 42, 123. Each run: 1,200 updates × batch 16 × context 64 =
  **1,228,800 training tokens**, sampled with replacement, not unique characters.
- Full/local share initial weights, batch sequence, parameters and optimizer:
  AdamW LR .001, weight decay .01, gradient clip 1.0. Local window 8 includes
  self; the two-layer maximum input receptive field is `1 + 2 × (8−1) = 15`.
- Bigram uses zero initialization and LR .03 with the same token budget. It is
  a different-capacity reference, not a capacity-controlled attention ablation.
- Evaluate 128 fixed evenly spaced windows × 64 targets = 8,192 targets per
  split. Training curves are fixed-window evaluations, not noisy update losses.
- Token-weighted cross-entropy in nats/character; BPC = loss / ln(2),
  perplexity = exp(loss). Compare final steps, without early stopping or best
  checkpoint selection. Evaluation never updates model weights.
- Save model, optimizer, RNG and config at step 0 and every 150 steps. Two fixed
  prompts, 96 generated characters, temperature .8 and sampling seeds 2026/2027.
  Next-character probabilities use temperature 1. Attention and probabilities
  are recomputed on CPU from the actual saved weights.

Verification checks all 81 checkpoints and 162 observations against exports and
raw records, recomputes final losses, and checks paired initialization hashes.
Exact CPU continuation is unit-tested. MPS works outside this execution sandbox;
sandbox GPU isolation hid it initially. MPS replay across devices or library
versions is not promised bitwise. PyTorch emits an optional NumPy integration
warning in the reused environment; no `.numpy()` operation is used.

[Raw records](docs/data/raw/) · [Summary and checksums](docs/data/manifest.json) ·
[Protocol](docs/experiment.md) · [Environment](docs/environment.md)

## SO WHAT — Findings with boundaries

Final validation loss, mean ± sample SD across three seeds, nats/character:

| Model | Loss |
|---|---:|
| Bigram | 2.5053 ± 0.0016 |
| Full | 1.9057 ± 0.0073 |
| Local | 1.8714 ± 0.0096 |

Paired local-minus-full differences: −.0199, −.0340, −.0488; mean −.0343.
The hypothesis asked whether more history would help. Under this short training
budget, local attention finished lower on all three seeds. Local inductive bias
or easier optimization are possible explanations, not identified causes. SD is
neither a confidence interval nor a significance test.

The final nine-run suite took **93.1 seconds wall time**, including initialization,
evaluation, generation and saving. An earlier review suite took 118.3 seconds;
30-update smoke runs took about .45 seconds on CPU and 6.25 seconds on MPS.
Only the final-source suite contributes to the reported comparison. These
workflow timings do not establish a general hardware or sparse-attention speed claim.

The model begins to imitate word shapes but still makes spelling, grammar and
semantic errors. One author, three seeds, small capacity, short training and a
sampled within-corpus holdout cannot establish general language understanding.
There is no independent test set. Repeated phrases can cross the split despite
nonoverlapping positions. Local attention is a dense masked implementation, so
sparse implementation efficiency is not evaluated. Attention weights are not a
complete explanation of reasoning; the static explorer supports two saved inputs,
not arbitrary live inference.

### Sources, AI assistance and publication

Project code is MIT licensed. The implementation follows standard Transformer
ideas from [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and uses
[PyTorch](https://docs.pytorch.org/docs/stable/notes/mps.html). It was written for
this project rather than copied as an entire existing project. The text comes
from [char-rnn / Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
Upstream declares MIT in its README but supplies no separate corpus-specific
license. See [NOTICE](data/NOTICE.md) and [provenance/checksum](data/provenance.json).

AI agents assisted design, implementation, tests, documentation, UI and independent
code review. This is not represented as independently human-written or peer-reviewed
research. Numbers and samples are real local outputs. Virtual environments,
caches and checkpoints are Git-ignored. The owner approved publication as v0.1.0, retaining source attribution,
licensing and AI disclosure.

[Verification record and unverified scope](docs/validation.md) · [Mobile preview](docs/images/mobile.jpg)

An isolated clean install, minimal workflow and all nine experiments were verified.
[Measured reproduction record](docs/reproduction.json): 71.0 seconds on CPU; maximum
group-mean difference from original MPS results 1.27×10⁻⁶.

[Public deployment verification](docs/publication.json) · [Live-site screenshot](docs/images/published.jpg)
