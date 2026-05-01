# Unconditional Diffusion Transformer for SVG Icon Synthesis

A continuous diffusion transformer trained to generate scalable vector graphics (SVG) icons from noise. Built for the Mac M4 Max (MPS backend) with no CUDA dependencies.

## Architecture

```
Input: Gaussian noise [B, 256, 6]
  ↓
Linear projection: 6 → 256
  ↓
DiT Backbone (9.7M params):
  - 8 transformer layers, 8 heads, dim=256
  - AdaLN-Zero conditioning on diffusion timestep
  - RoPE positional embeddings
  - Causal masking for autoregressive structure
  ↓
Linear projection: 256 → 6
  ↓
Output: Predicted noise [B, 256, 6]
```

### Tokenizer Design

Each SVG path is converted to a **continuous structured representation**:
- **4-dim onehot**: Command type (M=move, L=line, C=cubic bezier, Z=close)
- **2-dim coordinates**: Normalized to [0, 1] on a 24×24 viewBox
- **Sequence length**: 256 positions (each C command consumes 3 positions)

This differs from prior discrete-token approaches (e.g., 520-way classification) by preserving geometric continuity — predicting coordinate 0.51 when truth is 0.50 incurs small MSE loss, whereas in discrete space that's a 520-way error.

### Diffusion Formulation

- **Forward process**: DDPM with cosine beta schedule (Nichol & Dhariwal, 2021)
- **Reverse process**: Noise prediction with DDIM deterministic sampling
- **Loss**: MSE on all positions (including padding, so model learns to collapse padding to zero)
- **Timesteps**: 1000 training, 50-step DDIM sampling

## Training

| Config | Value |
|--------|-------|
| Dataset | 80k SVG icons from `starvector/svg-icons-simple` |
| Model | 9.7M parameters |
| Batch | 128 × grad_accum 2 = effective 256 |
| Precision | bfloat16 on MPS |
| Epochs | 30 |
| Time/epoch | ~4.5 min |
| Total time | ~2.5 hours |
| Device | Mac M4 Max 48GB |

### Loss Trajectory

| Epoch | Loss |
|-------|------|
| 1 | 0.094 |
| 10 | 0.0046 |
| 20 | 0.0040 |
| 30 | 0.0039 |

## Key Technical Decisions

### v1 → v2 Pivot

**v1 (discrete tokens)**: Masked diffusion on 520-way classification. Epoch 30 loss: 3.0. Samples: structurally valid but visually random.

**Root cause**: Discrete coordinate tokens destroy geometric continuity. Adjacent bins (e.g., coordinate 127 vs 128) are unrelated in embedding space.

**v2 (continuous)**: MSE on coordinates + softmax on commands. Epoch 20 loss: 0.0040. Samples: closed paths with recognizable icon structure.

### DDPM → DDIM

Stochastic DDPM re-adds noise at every step, destroying discrete command structure over 50-100 steps. DDIM's deterministic update preserves command identity — critical for valid SVG syntax.

### Cosine Schedule + Epsilon Clamping

The cosine `alpha_cumprod` drops to ~0 at t=999, causing division-by-zero in DDIM. We clamp to `1e-6` minimum, enabling stable deterministic sampling.

## Samples

### Generated (Epoch 30)

![Generated Samples](assets/samples_epoch30.png)

### Real Dataset (for comparison)

![Real Samples](assets/real_samples.png)

Generated samples show:
- Valid M/L/C/Z command sequences
- Closed paths (Z) in 56% of samples
- Smooth bezier curves (proper 3-pair C syntax)
- Variable complexity (8-79 active positions)

The contrast with real icons illustrates the core limitation of **unconditional generation**: without class labels, the model averages all 80k modes into abstract shapes.

## Limitations

**Unconditional generation converges to the mean.** Without class labels or text captions, the model averages all 80k icon modes into abstract shapes. It learns "what an SVG path looks like" but not "this is a house, this is a star."

**Future work**: Class conditioning (extract keywords from filenames), text-to-SVG with CLIP embeddings, or VAE latent diffusion for sharper mode separation.

## Automated Scoring

```bash
uv run python score.py --sample_dir outputs/samples_v2
```

**Epoch 30 results (16 samples):**
| Metric | Value |
|--------|-------|
| Valid SVG parse | **100%** (16/16) |
| Closed paths | **56%** (9/16) |
| Contains curves | **100%** (16/16) |
| Avg path length | **292 chars** |

## Usage

```bash
# Install
uv sync

# Train
cd svg-diffusion
uv run python train.py \
  --epochs 30 \
  --batch_size 128 \
  --grad_accum_steps 2 \
  --schedule cosine \
  --max_samples 80000 \
  --mixed_precision \
  --device mps

# Sample
uv run python sample.py \
  --checkpoint outputs/checkpoints_v2_cosine_test/dit_v2_epoch30.pt \
  --n 16 \
  --sample_steps 50

# Score
uv run python score.py --sample_dir outputs/samples_v2
```

## Resume Bullet

> **Unconditional Diffusion Transformer for SVG Synthesis** — Architected a 9.7M-parameter DiT with continuous coordinate diffusion (vs. discrete 520-way classification) for vector icon generation. Implemented novel mixed onehot+coordinate tokenizer, DDIM sampling with cosine beta schedule, and MPS bfloat16 training on 80k SVGs. Identified discrete-coordinate continuity gap as root cause of v1 failure, pivoted to continuous MSE formulation, and achieved valid closed-path SVG generation.

## License

MIT
