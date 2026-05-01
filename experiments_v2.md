# Bayesian Priors for Continuous SVG Diffusion (v2)

## Core Belief: Will Continuous Diffusion Produce Recognizable Icons?

**Prior probability of success: P(success) = 0.60**

"Success" = after ≤50 epochs, ≥30% of samples render as recognizable icon-like shapes.

---

## Key Uncertainties

### 1. Continuous vs. Discrete Formulation
**Prior:** P(continuous MSE outperforms discrete CE) = 0.75, σ = 0.15

MSE on coordinates gives continuous gradients — predicting 5.1 when truth is 5.0 incurs small loss. In discrete space, that's a 520-way classification error. This is the strongest reason to believe v2 works better.

**Evidence needed:** Does loss on 100 examples drop below 1.0 in 20 epochs? (v1 only reached 3.3)

### 2. Onehot Command Diffusion
**Prior:** P(diffusing command onehots works) = 0.65, σ = 0.20

We add Gaussian noise to `[1,0,0,0]`, making it `[0.8,0.1,0.05,0.05]`. The model must denoise back to a sharp onehot. This is non-standard but mathematically sound in continuous space.

**Risk:** Commands might stay "fuzzy" after denoising, causing invalid path sequences.

**Evidence needed:** After training, do argmax-decoded commands form valid M/L/C/Z sequences?

### 3. Geometric Structure Emergence
**Prior:** P(MSE captures shape semantics) = 0.60, σ = 0.20

Locality helps, but the model still needs to learn that "3 points in a curve with control points symmetric around a center" = circle. This requires global attention to capture.

**Evidence needed:** At epoch 20, do any samples show closed curves, straight lines, or symmetry?

### 4. Sequence Length (256 vs 512)
**Prior:** P(256 positions sufficient) = 0.80, σ = 0.10

v1 used 512 interleaved tokens (cmd + coord + coord). v2 uses 256 positions where each position = one command + its coordinates. A C command takes 3 positions (3 control points). So 256 positions ≈ 85 commands. Median icon is ~40 tokens in v1 ≈ ~20 commands. Plenty of headroom.

### 5. DDPM Sampling vs. Mask-Predict
**Prior:** P(DDPM produces better samples) = 0.70, σ = 0.15

DDPM is the mathematically correct sampler for Gaussian diffusion. Mask-predict was a hack for discrete spaces. DDPM should produce smoother interpolation through the data manifold.

### 6. MPS Stability with New Formulation
**Prior:** P(MPS trains stably) = 0.90, σ = 0.05

Same model backbone, just different input/output projections. No new risky ops.

---

## Proposed Experiments (each < 10 min)

### Experiment A: Round-Trip Tokenizer Fidelity
```bash
uv run python -c "
from svg_diffusion.tokenizer_v2 import path_to_continuous, continuous_to_path
from datasets import load_dataset
import re

ds = load_dataset('starvector/svg-icons-simple', split='train', streaming=True)
for i, ex in enumerate(ds.take(5)):
    svg = ex['Svg']
    d = re.search(r'd=\"([^\"]*)\"', svg).group(1)
    cont = path_to_continuous(d)
    recon = continuous_to_path(cont)
    print(f'{i}: orig_len={len(d)}, recon_len={len(recon) if recon else 0}')
    print(f'   orig:  {d[:100]}')
    print(f'   recon: {recon[:100] if recon else \"FAIL\"}')
    print()
"
```
**Decision rule:** If reconstruction preserves path shape, tokenizer is good. If commands decode wrong or coordinates drift, fix decoder.

### Experiment B: Overfit 100 Examples (The Key Test)
**Goal:** Same as v1 — can the model memorize 100 examples quickly?
```bash
uv run python train_v2_overfit.py
```
**Decision rule:**
- Loss < 1.0 in 20 epochs → **strong signal v2 is fundamentally better**
- Loss 1.0–2.0 → **marginal improvement, continue but temper expectations**
- Loss > 2.5 → **formulation still too hard, consider bigger change (e.g., VAE latent space)**

### Experiment C: Noisy Onehot Decode Test
**Goal:** Verify that adding noise to onehots and denoising preserves command identity.
```bash
uv run python -c "
import torch
from svg_diffusion.tokenizer_v2 import NUM_COMMANDS

# Simulate: create clean onehot, add noise, check if argmax still correct
clean = torch.eye(NUM_COMMANDS)
for i in range(NUM_COMMANDS):
    noise = torch.randn(NUM_COMMANDS) * 0.3  # moderate noise
    noisy = clean[i] + noise
    recovered = noisy.argmax().item()
    print(f'Command {i}: argmax after noise = {recovered}, noise_mag={noise.abs().mean():.3f}')
"
```
**Decision rule:** If argmax is robust to σ=0.3 noise, onehot diffusion is viable. If not, we need to diffuse commands and coordinates separately with different noise scales.

---

## Decision Tree

```
Start
  │
  ▼
Run Experiment A (tokenizer round-trip)
  │
  ├── FAIL → Fix tokenizer decoder
  └── PASS
       │
       ▼
Run Experiment C (onehot robustness)
       │
       ├── FAIL → Need separate noise scales for commands vs coords
       └── PASS
            │
            ▼
       Run Experiment B (overfit 100)
            │
            ├── Loss < 1.0 → EXCELLENT, commit to full training immediately
            ├── Loss 1.0-2.0 → GOOD, commit with moderate expectations
            └── Loss > 2.5 → CONCERNING, consider VAE approach before scaling
```

---

## Updated Prior Table (Pre-Experiments)

| Uncertainty | Prior | Notes |
|-------------|-------|-------|
| Continuous > Discrete | 0.75 | Strong theoretical reason |
| Onehot diffusion works | 0.65 | Unusual but sound |
| Geometric structure emerges | 0.60 | Depends on capacity + data |
| 256 seq len sufficient | 0.80 | More efficient than v1 |
| DDPM > Mask-Predict | 0.70 | Mathematically principled |
| MPS stable | 0.90 | Same backbone |

---

## Epoch 10 Training Analysis

### Observation: Paths are 2600 chars (all 256 positions filled with garbage)

**Root cause identified:** Masking loss on padding positions means the model receives **zero gradient signal** on positions where `valid_mask=False`. During 100-step DDPM sampling, each padded position accumulates ~100× random-walk drift from unmodeled noise predictions, turning into hundreds of bogus `C 0.00,0.00` segments.

### Fix: Remove padding mask from MSE loss

```python
# OLD — masked loss causes padding to drift
loss = ((pred_noise - noise) ** 2)
loss = (loss * valid_mask.unsqueeze(-1).float()).sum() / (valid_mask.sum() * (NUM_COMMANDS + COORD_DIM) + 1e-8)

# NEW — unmasked loss so model learns to denoise padding to zero
loss = ((pred_noise - noise) ** 2).mean()
```

**Rationale:** If ground-truth padding is all-zeros, the model learns to predict noise such that the denoising step returns to zero. `continuous_to_path` already skips all-zero vectors. This should collapse padded positions and cut path lengths from ~2600 chars to ~100-500.

**Overall P(success): 0.60**

This is higher than v1's 0.35 because the formulation addresses the root cause (discrete coordinates). But we need Experiment B to push it above 0.75 before committing 2.5 days.
