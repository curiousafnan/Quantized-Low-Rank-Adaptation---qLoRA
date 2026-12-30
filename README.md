# Day 58 — Quantization and QLoRA from Scratch

Block-wise 4-bit quantization (uniform and NF4) with packed storage and double-quantized scales,
measured on GPT-2 124M, then QLoRA: LoRA trained on top of NF4-frozen transformer blocks.

## The ideas

- **Rounding error:** 4 bits give 16 levels; every weight snaps to the nearest one.
- **Absmax blocks:** scale each block of 64 weights by its own largest |w|, so one outlier only
  ruins its own block. (One scale for a whole layer with an outlier at 8.0 leaves *no* level inside
  ±0.5 — the nearest levels are ±0.53.)
- **Scale overhead:** a 32-bit scale per 64 weights = 4.5 bits/weight; per 8 weights = 8 bits.
- **Double quantization:** scales stored as 8-bit codes with one FP32 step per 256 scales
  → 4.127 bits/weight.
- **NF4:** levels at the quantiles of a normal distribution (dense near 0, sparse near ±1),
  with an exact zero.
- 4-bit is **storage**: weights are dequantized for every matmul.

## Core (hand-written) and tests

`quantize4` / `dequantize4`, NF4 and uniform tables, 4-bit packing, grouped 8-bit scales,
INT8 round-trip. Tests, all passing:

- Outlier isolation: one global scale zeroes every small weight; blocks of 64 confine the damage
- Zero stays exactly zero; every output is level × block scale
- All 256 packing pairs round-trip
- Grouped scales protect a small block from an outlier 256 blocks away (code 255 vs 0)
- Storage: 1,024 weights → 532 bytes (4.156 bits); 16,384 weights → 4.127 bits/weight

## Results — GPT-2 124M, single run, RTX 3090

### 1. Reconstruction MSE (124,318,464 weights)

| Format | Weight MSE |
|---|---|
| INT8 per channel | 2.05e-6 |
| INT8 per tensor | 1.35e-4 |
| NF4 | 1.63e-4 |
| Uniform INT4 | 2.45e-4 |

Predicted order: identical. ✓

### 2. Held-out loss (one original 2,708-token text, sliding window; FP32 = 3.410)

| Format | Loss | Δ vs FP32 | Prediction |
|---|---|---|---|
| INT8 per channel | 3.484 | +0.074 | ±0.03 — outside |
| INT8 per tensor | 3.539 | +0.129 | ±0.10 — outside |
| Uniform INT4 | 7.853 | +4.443 | 0.1–0.6 — outside |
| NF4 | **11.413** | **+8.002** | 0.03–0.35 — outside |
| **NF4, transformer blocks only** | 3.564 | +0.154 | (not predicted) |

Uniform guessing over 50,257 tokens scores ln V ≈ 10.82, so NF4 on the whole model is *worse than
random*. Lower weight MSE than uniform INT4, yet a much worse loss: the average over 124M weights
hid where the damage was.

### Why: the output layer

| NF4 applied to | Δ loss |
|---|---|
| `wte` (tied input + output) | +7.57 |
| transformer blocks | +0.15 |
| `wpe` | +0.003 |
| `wte` as input only | +0.003 |
| `wte` as output only | +7.57 |

GPT-2's final hidden state has a few dimensions with huge activations (dimension 496: RMS ≈ 216).
Each logit is hidden · row, so rounding error on those dimensions is multiplied by ~216 and hits
every token's logit. Restoring just **4 of 768 dimensions** (0.5% of `wte`) brought the output-only
loss from 10.98 to 3.48. NF4's sparse levels near ±1 make it worse than uniform here: its error in
the 0.8–1.0 band is ~7× uniform's.

In my words: as input, each token looks up only its own row, so a small error in one vector of normal
size passes through, and every block's LayerNorm rescales it. As output, the same small errors are
multiplied by unusually large final activations and land in every logit, so the model becomes
confidently wrong.

This matches known practice ("outlier features", LLM.int8()): bitsandbytes QLoRA keeps embeddings
and `lm_head` in 16-bit and quantizes only the transformer blocks.

### 3. QLoRA vs LoRA (Day 57 run 2 settings: rank 1, scale 1, lr 1e-3, 5 epochs, seed 42)

NF4 transformer blocks; `wte`/`lm_head` and `wpe` frozen in FP32; the 4 chat rows trainable.
Same data, mask and checkpoint as Day 57. Best epoch chosen by answer loss.

| | Day 57 LoRA | Day 58 QLoRA | Prediction |
|---|---|---|---|
| Answer loss | 1.547 | 1.631 | 1.55–1.85 ✓ |
| `<|end|>` loss | 0.11 | 0.211 | 0.08–0.40 ✓ |
| Stop rate | 100% | 100% | 90–100% ✓ |
| Frozen weights | 474.7 MiB | **192.5 MiB** (41%) | |
| Trainable parameters | 39,936 | 39,936 | |

- NF4 cost **+0.25 nats before training** (initial answer loss 3.581 vs 3.329); training recovered
  most of it, ending 0.08 behind LoRA. Single seed: not a reliable gap.
- Answer loss still falling at epoch 5, as in Day 57.
- Memory: NF4 blocks 41.8 MiB; FP32 embeddings 150.7 MiB = **78% of frozen memory**. GPT-2 is
  one-third embeddings; in a 7B model they are a few percent, so QLoRA's saving grows with scale.
- Slower (6 min 21 s vs ~2.5 min): every forward pass rebuilds the weights from NF4. Real QLoRA uses
  fused GPU kernels; this build demonstrates memory, not speed.

## What broke, and how it was found

1. **One scale step per tensor** instead of per 256 scales. Measured on block 0's `c_attn`:
   median code 38 (vs 72 grouped), no zero codes, NF4 MSE only 0.4% worse than FP32 scales.
   Real in principle, small in practice; grouping kept since it costs nothing.
2. **150-token held-out text** — too short for ±0.03 differences. Replaced with 2,708 tokens.
3. **NumPy/torch mismatch** after rewriting the core in torch: every later cell still passed NumPy
   arrays. Loud failures (`.abs()`, `.astype`, `from_numpy`).
4. **Tests deleted** during a cleanup, then restored and extended for grouped scales.
5. **NF4 loss worse than random guessing** — found because the loss exceeded ln V; localized by
   quantizing one component at a time.
6. **Tokenizer saved by Transformers 5** (`extra_special_tokens` as a list) fails to load in
   Transformers 4. Fixed with a workaround plus an assertion that the chat-token IDs are unchanged.

## Honest record

- The core cell (quantize, dequantize, tables, packing, scales) is my rewrite.
- The surrounding code, the component/dimension investigation and the final notebook layout were
  AI-assisted. The investigation was first run in another environment (CPU); experiments 1–3 here
  were run on my RTX 3090, and experiment 2 reproduced the earlier numbers exactly.
- Predictions were recorded before the runs. The QLoRA prediction was made before the design changed
  to full-precision embeddings.

## Open items

- Three seeds for the QLoRA vs LoRA gap
- Keep only the 4 outlier dimensions of `wte` in FP32 and quantize the rest — how much memory does
  that save, and what does it cost?
- More epochs: does QLoRA catch up with LoRA?