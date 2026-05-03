# SVG Flow Experiments — Consolidated Log

## v1: Discrete Mask-Predict (ABANDONED)

**Approach:** 520-way classification, iterative unmasking sampler  
**Dataset:** starvector/svg-icons-simple (20k icons, unlabeled)  
**Result:** Loss plateaued at 3.2 after 20 epochs. Samples were valid SVG paths but random scribbles. No recognizable shapes.

**Root cause:** Discrete cross-entropy on sparse masked positions is a hard optimization landscape. Predicting exact token IDs is much harder than continuous regression.

**Decision:** PIVOT to continuous formulation.

---

## v2: Continuous DDPM (ABANDONED)

**Approach:** Continuous coordinates [-1,1] + DDPM noise prediction + DDIM sampling  
**Dataset:** starvector/svg-icons-simple (80k icons, unlabeled)  
**Result:** Epoch 30 loss ~0.016. Samples collapsed to `C 24.00,24.00` (center point).

**Root causes:**
1. **Cosine beta schedule** → model never sees high-noise examples, learns trivial "predict zero" solution
2. **DDIM deterministic sampling** → amplifies any collapse by locking into wrong basin
3. **Unconditional generation** → no mode separation signal

**Key insight:** Low loss ≠ good samples. Cosine schedule + small model = the model memorizes low-noise examples but can't denoise from pure noise.

**Decision:** PIVOT to flow matching + conditioning.

---

## v3: Continuous + Conditioning (PARTIAL SUCCESS)

**Approach:** DDPM + tag/pack/title conditioning + CFG  
**Dataset:** nyuuzyou/svgrepo (80k icons, structured metadata)  
**Result:** Epoch 30 loss ~0.016. Still collapsed to center. Conditioning didn't help.

**Root cause discovered:** 65% tokenize failure rate! `svgpathtools` can't parse SVG's compressed path syntax (`a2 2 0 01-1.788...`). The model only saw 35% of data, heavily biased to a few icon packs.

**Decision:** FIX PARSER + SWITCH TO FLOW MATCHING.

---

## v4: Flow Matching + Text Conditioning (CURRENT)

### 4a: Parser Rewrite

**Fix:** Replaced `svgpathtools` with custom regex-based parser handling:
- Compressed SVG syntax (flags running into coordinates: `01-1.788`)
- Relative commands (h/v/l/c/q/t/s/a → absolute M/L/C)
- Arc → cubic Bezier conversion
- ViewBox-aware coordinate normalization

**Result:** Yield improved from **34% → 69%** on text2svg-stack.

### 4b: Flow Matching Formulation

**Formulation (Lipman rectified flow):**
```
x_t = (1 - t) * x_0 + t * ε      where t ∈ [0,1], ε ~ N(0,I)
target v = ε - x_0
loss = MSE(v_θ(x_t, t, cond), v)
```

**Why it works better than DDPM:**
- Uniform `t ~ U[0,1]` → equal exposure to all noise levels
- No beta schedule to tune
- Single-step ODE sampling (Euler) instead of DDPM's stochastic process
- Mathematically equivalent to optimal transport with straight-line trajectories

### 4c: Text Conditioning Architecture

**Text encoder:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cached locally)  
**Conditioning path:** MiniLM embedding → Linear(384→256) → SiLU → Linear(256→256) → sum with timestep embedding → AdaLN-Zero modulation  
**CFG:** 10% text dropout during training; `v_cfg = v_uncond + w*(v_cond - v_uncond)` at sample time

### 4d: Training Results

| Epoch | Avg Loss | Notes |
|------:|:--------:|-------|
| 1 | 0.268 | Starting point |
| 5 | 0.090 | Steady decrease |
| 10 | 0.081 | Slowing down |
| 20 | 0.074 | Plateauing |

**Sample quality at epoch 20:**
- Loss is healthy (0.074)
- No mode collapse — diverse outputs per prompt
- Command predictions still soft (max prob ~0.3-0.4, threshold 0.4 keeps everything)
- Paths are abstract scribbles, not yet recognizable icons

**Analysis:** The model has learned SVG path grammar but hasn't yet learned to map text → specific geometry. This is expected — text-to-shape alignment typically requires 30-50 epochs. The conditioning signal is present but weak at epoch 20.

### 4e: Key Fix — Masked Target Velocity (CRITICAL)

**Problem identified:** In flow matching, padding positions (x_0 = 0) have target velocity `v = ε - 0 = noise`. The model learns to predict noise for padding, keeping it at random values. At sampling, padding positions retain random command probabilities → all 256 positions appear "active".

**Fix:** Mask target velocity to 0 for padding positions:
```python
target_v = noise - x0
target_v = target_v * valid_mask.unsqueeze(-1).float()
```

**Result:** Padding now learns "zero velocity" → stays at noisy value xt = t*noise → naturally collapses to 0 at t=0. Post-processing then culls near-zero positions.

**Validation (500 samples, 3 epochs):**
- Loss: 1.06 → 0.33 (vs 1.58 → 0.62 without fix)
- Active positions: drops from 256/256 to ~240/256 with actual path structure

### 4f: Remaining Issues — SOLVED by Position-Occupancy Prior

**Problem:** Even with masked target velocity, the model predicts weak command signals for padding positions. At sampling, `cmd_threshold=0.4` keeps 255/256 positions active, producing 3000-char scribbles.

**Root cause:** The model minimizes MSE by predicting *some* non-zero command for every position. The softmax over 4 commands ensures each position has a "winner" even if confidence is low (0.25-0.35). The threshold can't distinguish real commands from padding noise.

**Solution: Position-occupancy prior**

Compute from training data: `p_active[i] = fraction of samples where position i is non-padding`. This decays smoothly from ~1.0 at position 0 to ~0.0 by position 180 (P90 length). At inference, multiply each position's max command probability by `p_active[i]` before thresholding.

```python
prior = torch.load("data/position_prior.pt")["prior"]  # [256]
max_cmd_prob = max_cmd_prob * prior.unsqueeze(0)
```

**Empirical result (epoch 10 unconditional, 32 samples):**

| Metric | Baseline (no prior) | With prior |
|--------|:-------------------:|:----------:|
| Active positions | 255/256 | **37/256** |
| Path length | 3000+ chars | **~400 chars** |
| Visual quality | Dense scribbles | Clean icon-like shapes |

**Why it works:** The prior is a soft mask derived from the data distribution. Position 0 is always active (M command), position 20 is active ~90% of the time, position 80 is active ~40%. Multiplying by this prior suppresses tail noise while preserving real content at early positions. No hyperparameters to tune.

**Comparison with alternatives:**

| Strategy | Active | Risk | Verdict |
|----------|:------:|------|---------|
| Baseline (thresh=0.4) | 255 | Bloated paths | ❌ Fails |
| Tighten knobs (thresh=0.5, temp=1.5) | 0 | Kills everything | ❌ Too aggressive |
| Truncate-at-first-run (K=8) | ~50 | May cut real content mid-path | ⚠️ Fragile |
| **Position prior** | **37** | **Data-driven, preserves content** | ✅ **Best** |

---

## v5: Unconditional Flow Matching (CURRENT — May 3)

**Architecture:** 9.67M-param DiT, no text conditioning  
**Dataset:** starvector/svg-icons-simple (80k icons, unlabeled)  
**Formulation:** Flow matching + masked target velocity + position-occupancy prior  
**Training:** Epoch 10, loss ~0.08, stable on MPS

**Sample quality with prior (epoch 10):**
- Clean icon-like shapes: circles, teardrops, angular geometric forms
- Sparse paths (~37 active positions vs 255 without prior)
- No mode collapse — diverse outputs
- Not yet semantically meaningful (unconditional), but structurally valid

**Key finding:** The model architecture is sound. The "scribble" problem was entirely a post-processing issue — the model generates reasonable geometry, but the padding noise drowns it without the position prior.

---

## Design Decisions Log

| Decision | Context | Rationale |
|----------|---------|-----------|
| Continuous coords over discrete tokens | v1 failure | MSE gives continuous gradients; discrete CE is 520-way error |
| Flow matching over DDPM | v2 collapse | Uniform noise exposure; no schedule tuning; straighter trajectories |
| Tag-multi-hot over cross-attention | Simplicity | Tags capture same semantic info as MiniLM for structured metadata |
| MiniLM over CLIP | Offline availability | 87MB cached, 384-dim, perfect for 10M-param model |
| Sum fusion over concat | Parameter efficiency | +160K params vs +2M for concat + cross-attn |
| Unmasked MSE loss (flow matching) | DDPM padding bug | Masking starves padding of gradient in DDPM; in flow matching, target_v=0 for padding is correct |
| **Position-occupancy prior** | **Padding noise suppression** | **Data-driven soft mask; no hyperparameters; 7x reduction in path length** |
| Euler sampling over Heun/RK4 | Speed | 50 steps sufficient; higher-order not needed at this resolution |
| VIEWBOX=24 normalization | Scale matching | [-1,1] coords match N(0,1) noise scale |

---

## Kill Conditions (pre-committed)

- [x] Loss plateaus >0.3 for 5 consecutive epochs → **Not triggered**
- [x] NaN/Inf in loss → **Not triggered**
- [x] MPS crash → **Fixed (nn.Linear(0,dim) bug)**
- [x] Mode collapse (all samples identical) → **Not triggered since v2**
- [x] <50% valid SVG parse rate → **Fixed by custom parser**
- [x] Padding noise drowning real content → **Fixed by position prior**

## Current Checkpoints

**Unconditional (best for shape quality):**
```bash
# Sample with position prior
uv run python sample.py \
  --checkpoint outputs/checkpoints_uncond/dit_uncond_epoch10.pt \
  --n 32 --use_position_prior
```

**Text-conditioned (training in progress):**
```bash
# Resume from epoch 20
uv run python train.py \
  --epochs 30 --batch_size 64 --grad_accum_steps 2 \
  --lr 1e-3 --max_samples 80000 --cfg_dropout 0.1 \
  --device mps --save_dir outputs/checkpoints_flow_text \
  --num_workers 0 \
  --resume outputs/checkpoints_flow_text/dit_flow_text_epoch20.pt

# Sample with text + prior
uv run python sample.py \
  --checkpoint outputs/checkpoints_flow_text/dit_flow_text_epoch30.pt \
  --prompt "a heart shape" --use_position_prior
```
