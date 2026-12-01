# WHY — Evidence before publication

This record separates verified local behavior from untested deployment scope.
The owner authorized public publication on 2026-12-01. Clean-environment verification
and final safety checks are recorded below; public deployment verification is
reported separately when complete.

# WHAT — Verified implementation and artifacts

- Character tokenizer; train-only vocabulary; contiguous split; target windows
  stay within their split. Zero unknown validation characters.
- Decoder masking, multi-layer local receptive field, same full/local initial
  weights, finite gradients, context limits and autoregressive generation.
- Checkpoint model/optimizer/RNG/config loading and exact CPU continuation,
  no-op resume and changed-corpus rejection.
- Output preflight and immutable canonical configs; different experiment roots
  retain their own config snapshots.
- Three seeds × full/local/Bigram: 9 final runs, 81 saved stages, 162 prompt
  observations. Token budget 1,228,800 per run. All artifacts real, no synthetic
  training curves or externally generated model samples.
- Static site data agrees with raw metrics, checkpoint histories and weights.
  Full artifact verification recomputes final losses on CPU; maximum discrepancy
  from the MPS-recorded loss: 1.7881393432617188e-7 nats/character.

# HOW — Checks performed

```sh
python -m unittest discover -s tests -v
node --check docs/app.js
node --test tests/site.test.cjs
python -m genesis.verify
```

Final checks passed: 15 Python tests, 5 Node data-binding/release checks, no
syntax errors; 9 runs / 81 stages / 162 observations in artifact verification.
Node tests use a minimal DOM adapter, not a real layout engine. Real browser
checks were also performed through the in-app browser after the Mac was unlocked:

- Desktop viewport 1280×900 and mobile 390×844 / 340×800.
- Japanese, Chinese and English; document scroll width equals viewport width
  in all three languages at 340px. Headline and chart sizing refined after review.
- Model, seed, fixed prompt, checkpoint slider via keyboard, layer, head, query
  selector and clickable heatmap row; visible values match exported records.
- Bigram shows uniform initialization and no attention mechanism.
- Console warnings/errors empty. Desktop/mobile screenshots in `images/`.
- Loopback-only HTTP server returns 200. Site uses only relative local assets;
  no fonts, analytics or model APIs are fetched from third parties.

Independent AI reviewer inspected source, raw outputs, documentation and release
risks. Fixed issues: empty result on no-op resume, config overwrite on failed
rerun, unanchored Git ignore rule excluding public payloads, hardcoded device
provenance, incomplete observation checks, and mislabeled Bigram initialization.
Reviewer confirmed no remaining release-blocking findings.

# SO WHAT — Remaining boundaries

- MPS continuation is operational, not bitwise identical: one 150-step resume
  had max parameter difference 8.78e-4, validation loss difference 5.96e-8,
  and identical sampled text. CPU exact continuation passes.
- Clean installation and both minimal/full reproduction passed in an isolated
  environment; see `reproduction.json`. Physical phones, other browser engines and
  screen-reader usability have not been tested. Labels, keyboard controls,
  focus indication, data tables and reduced-motion CSS are implemented.
- The static site has no live inference. Two fixed prompts, rather than arbitrary
  user text, have exported activations. Dense local masking does not test sparse
  implementation efficiency.
- This is a three-seed, single-corpus, short-training pilot with no independent
  test set or cross-split semantic deduplication. It cannot establish general
  language understanding or universal architecture superiority.
- Large checkpoints, environments and caches are ignored. Public JSON payloads
  are explicitly checked against Git ignore rules. Corpus provenance/declared
  upstream MIT terms are in `data/NOTICE.md` and `data/provenance.json`.
- Final public-file scan: 64 files, about 6.9 MB; no checkpoint/cache/environment
  files, private absolute user paths or credential-pattern matches. Relative site
  assets exist. This targeted scan is not a comprehensive security audit.
- Owner approved publication under `lingyang618/genesis-ai`, MIT code license,
  v0.1.0 and GitHub Pages on 2026-12-01. No existing repository was overwritten.

## Clean-environment release verification

A new venv with `system_site_packages=False` installed every pinned requirement
from PyPI. An independent copy of publishable source was used. `pip check`,
15 Python tests, 5 Node checks and the 30-update smoke passed. Its HTTP-served
site loaded actual JSON successfully in a real browser. Existing environments
and original checkpoints were untouched.

Full reproduction was also performed, separately from the minimal workflow:
9 CPU runs, 1,200 updates each, 81 stages, 162 observations; 70.9832 seconds.
Recomputed CPU losses exactly matched the new records. The largest difference
between the three group means and the original MPS means was 1.2716e-6.
The site retains the original MPS data. See `reproduction.json` for the actual
numeric record. This is one-platform verification, not cross-platform certification.

Final public safety review found no credential/private-path patterns; virtual
environments, checkpoints, caches and the internal task plan are excluded.
Largest file: 1,115,394 bytes. Git had no reachable prior commits; existing local
objects were scanned without findings. Unreachable objects are not pushed.
The configured Git author uses a GitHub noreply address. Project code is MIT;
Shakespeare corpus attribution and upstream MIT declaration remain explicit.
No third-party model implementation, dependency wheels or fonts are vendored.

## Public deployment verification

The new repository is public at https://github.com/lingyang618/genesis-ai with
MIT code licensing, Japanese description, eight relevant topics and a real
measured-curve project preview. GitHub Pages is served from `main:/docs` at
https://lingyang618.github.io/genesis-ai/ with HTTPS enforced.

The public site was actually visited in a browser. Initial display was Japanese;
JA/ZH/EN switching, model/seed/checkpoint/prompt selection, prediction bars,
attention layer/head/query and Bigram's uniform/no-attention states worked.
At 340px width every language kept document width equal to viewport width.
Desktop 1280×900 was also inspected. Console warnings/errors were empty.
Twenty-five core deployed resources, including all nine run payloads and nine
raw records, were downloaded and matched local SHA-256 checksums exactly.
See `publication.json` and `images/published.jpg`.
