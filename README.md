# Unconditional Diffusion Transformer for SVG Icon Synthesis

A continuous diffusion transformer trained to generate scalable vector graphics (SVG) icons from noise.

## Architecture

```
Input: Gaussian noise [B, 256, 6]
  ↓
Linear projection: 6 → 256
  ↓
DiT Backbone (~9.7M params):
  - 8 transformer layers, 8 heads, dim=256
  - AdaLN-Zero conditioning on diffusion timestep
  - Learned absolute positional embeddings
  - Self-attention via F.scaled_dot_product_attention
  - Padding-aware: key padding mask zeros out attention to padded positions
  ↓
Linear projection: 256 → 6
  ↓
Output: Predicted noise [B, 256, 6]
```

### Tokenizer Design

Each SVG path is converted to a **continuous structured representation**:
- **4-dim onehot**: Command type (M=move, L=line, C=cubic bezier, Z=close)
- **2-dim coordinates**: Re-centered to **[-1, 1]** on a 24×24 viewBox (matches the N(0,1) noise scale used during diffusion).
- **Sequence length**: 256 positions (each C command consumes 3 positions).

Padding rows are all-zero vectors and are distinguished from real commands by the cmd-onehot channel (a real `M (12,12)` decodes to coord `0,0` after re-centering, but its onehot is non-zero).

This differs from prior discrete-token approaches (e.g., 520-way classification) by preserving geometric continuity — predicting coordinate 0.51 when truth is 0.50 incurs small MSE loss, whereas in discrete space that's a 520-way error.

Quadratic beziers are converted to cubics; arcs are explicitly rejected (rather than silently distorted). Multi-subpath inputs emit an explicit `M` at each discontinuity.

### Diffusion Formulation

- **Forward process**: DDPM with cosine or linear beta schedule (Nichol & Dhariwal, 2021).
- **Reverse process**: Noise prediction with DDIM deterministic sampling (η=0).
- **Loss**: Masked MSE — padded positions are excluded from the loss so the model spends capacity on real tokens only.
- **EMA weights** (decay 0.999) are maintained for sampling.
- **Timesteps**: 1000 training, 50-step DDIM sampling.

### Training schedule

- Linear warmup over the first 500 optimizer steps to `lr=1e-3`, then **constant LR**.
- No early stopping. Diffusion training loss is dominated by random-`t` sampling noise and decouples from sample quality, so checkpoints are saved every 10 epochs and selected post-hoc using `score.py`.

## Samples

### Real Dataset (target distribution)

![Real Samples](assets/real_samples.png)

### Generated (Epoch 30)

![Generated Samples](assets/samples_epoch30.png)

The contrast with real icons illustrates the core limitation of **unconditional generation**: without class labels, the model averages all 80k modes into abstract shapes.

## Limitations

**Unconditional generation converges to the mean.** Without class labels or text captions, the model averages all 80k icon modes into abstract shapes. It learns "what an SVG path looks like" but not "this is a house, this is a star."

The [`starvector/svg-icons-simple`](https://huggingface.co/datasets/starvector/svg-icons-simple) dataset has no class labels, so adding classifier-free guidance is non-trivial without a separate labelling step.

**Future work**: extract keywords from filenames in a different dataset; text-to-SVG with CLIP embeddings; rectified flow / v-prediction; VAE latent diffusion for sharper mode separation.

## Automated Scoring

`score.py` reports two tiers of metrics:

1. **Validity** — parse rate, has-curve, has-close, mean path length.
2. **Distribution match + diversity** — KL/JS divergence between sample and reference command histograms; Wasserstein-1 between sample and reference path-length and segment-count distributions; mean per-sample JS distance to the batch-mean cmd-histogram (a mode-collapse detector).

```bash
uv run python score.py --sample_dir outputs/samples_v2 --reference_max 2000
```

## Usage

```bash
# Install (incl. dev deps for tests)
uv sync --extra dev

# Train
uv run python train.py \
  --epochs 30 \
  --batch_size 128 \
  --grad_accum_steps 2 \
  --schedule cosine \
  --max_samples 80000 \
  --warmup_steps 500 \
  --mixed_precision \
  --device auto

# Sample (uses EMA weights from the checkpoint by default)
uv run python sample.py \
  --checkpoint outputs/checkpoints_v2/dit_v2_epoch30.pt \
  --n 16 \
  --sample_steps 50

# Score
uv run python score.py --sample_dir outputs/samples_v2

# Tests
uv run pytest tests/ -v
```

## License

MIT
