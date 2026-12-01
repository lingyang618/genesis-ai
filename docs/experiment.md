# WHY — Does access to more history help a tiny decoder?

Hypothesis (not a result): full causal attention may improve next-character
prediction over local causal attention at equal parameters and training tokens.
A learned character Bigram is a deliberately small baseline, not a matched-capacity
ablation. This is an educational pilot, not a benchmark claim.

# WHAT — Objects and controls

- Decoder: 2 pre-norm blocks, width 128, 4 heads, GELU MLP expansion 4,
  learned positions, context 64, no dropout, untied output embedding.
- Local window: 8 positions **including the current character**. Each layer can
  move information at most 7 positions. Two layers have a maximum receptive
  field of `1 + 2*(8-1) = 15` input characters. No global token or hidden cache.
- Full attention: all preceding positions within the 64-character input.
- Paired full/local runs use identical initial parameters, batch RNG seeds,
  tokenizer, contiguous 90/10 split, sequence length, batch size, optimizer,
  learning rate, gradient clipping, update count, and evaluation positions.
- Seeds: 17, 42, 123. Each run: 1,200 updates x 16 sequences x 64 targets =
  1,228,800 training tokens, sampled with replacement. Checkpoints at step 0 and
  every 150 updates. Fixed evaluation: 128 windows x 64 targets = 8,192
  targets per split; evaluation tokens do not count toward training tokens.
  AdamW LR .001 for both Transformers, .03 for Bigram; weight decay .01,
  gradient clip 1.0, no learning-rate schedule. Generation: 96 characters,
  temperature .8, two fixed prompts, seeds 2026 and 2027.
- Bigram: learnable V x V logits, zero initialization (uniform probabilities),
  trained using the same batches and token budget. A separately declared learning
  rate is allowed for its different scale; do not attribute its gap only to attention.

# HOW — Measurement and reproduction

Vocabulary is fitted on training text only; unknown validation characters fail
rather than being silently dropped. Windows are constructed separately within
splits. The final character of every window has an in-split next-token target.
Evaluation uses fixed evenly spaced window starts and a token-weighted mean
cross-entropy in natural logarithms (nats/character); BPC = loss / ln(2),
perplexity = exp(loss). The same evaluation windows are used across seeds and
models. Training loss on the chart is fixed training-window evaluation, not a
single noisy optimizer batch. Validation does not drive early stopping.

At every saved stage, generation uses the same prompts, CPU sampling RNG seeds
and temperature. Generation RNG and evaluation never advance the training-batch
RNG. Checkpoints include optimizer, batch RNG, CPU RNG, actual config and corpus
and source hashes. Exact CPU continuation is tested. MPS replay is not promised
bit-for-bit across devices or library versions.

# SO WHAT — Interpretation boundaries

Final measured validation loss (mean ± sample SD, n=3): full 1.9056506 ±
0.0072544, local 1.8713962 ± 0.0095819, Bigram 2.5052907 ± 0.0016121
nats/character. Paired local−full deltas: −0.0199292, −0.0340016, −0.0488327;
mean −0.0342545. Thus the pilot did not support the proposed full-context
advantage at this fixed short training horizon. A local inductive bias or
optimization differences are possibilities; this experiment cannot isolate them.
No significance test or general architectural ranking is claimed. Final suite
wall time: 93.0674 seconds, including initialization/evaluation/generation/saving.

 Three seeds describe limited
initialization/batch variability; they are not three independent corpora. The
holdout is contiguous text from the same source with shared author/style and
possible repeated phrases. Split positions do not overlap; this does not prove
semantic deduplication. Fixed evaluation windows are a sample, not the full
holdout. Local attention uses a dense masked implementation, so this experiment
does not establish a speed or memory advantage for sparse attention. Attention
weights describe routing in one layer and are not a complete causal explanation.
