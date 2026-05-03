# SVG Flow — Flow-Matching Transformer for Icon Synthesis

A flow-matching transformer trained to generate scalable vector graphics (SVG) icons from noise, using **rectified flow** (optimal transport) and a custom continuous tokenizer.

## What it does

Given Gaussian noise, the model denoises into structured SVG path data:

```
Noise [B, 256, 6]  →  DiT  →  SVG path commands + coordinates
```

Each output is a valid SVG `<path>` with move, line, cubic-bezier, and close commands.

## Architecture

```
Input: Gaussian noise [B, 256, 6]
  ↓
Linear projection: 6 → 256
  ↓
DiT Backbone (~9.7M params unconditional, ~9.8M with text):
  - 8 transformer layers, 8 heads, dim=256
  - AdaLN-Zero conditioning on diffusion timestep (+ optional text)
  - Learned absolute positional embeddings
  - Self-attention with key-padding mask (ignores padding positions)
  ↓
Linear projection: 256 → 6
  ↓
Output: Predicted velocity [B, 256, 6]
```

### Tokenizer

SVG paths are converted to a **continuous structured representation**:
- **4-dim onehot**: Command type (M=move, L=line, C=cubic bezier, Z=close)
- **2-dim coordinates**: Normalized to **[-1, 1]** from the SVG viewBox (matches N(0,1) noise scale)
- **Sequence length**: 256 positions

Padding rows are all-zero vectors and are distinguished from real commands by the cmd-onehot channel.

**Custom parser** handles compressed SVG syntax (`a2 2 0 01-1.788...`) that `svgpathtools` chokes on. Quadratic beziers → cubics; arcs → cubics. Yield improved from 34% → 69%.

### Diffusion: Rectified Flow

- **Forward**: `x_t = (1-t)·x_0 + t·ε` where `t ~ U[0,1]`, `ε ~ N(0,I)`
- **Target**: `v = ε - x_0` (zeroed on padding positions)
- **Loss**: MSE between predicted and target velocity
- **Sampling**: 50-step Euler ODE integration
- **Conditioning**: Optional MiniLM text embedding (384-dim) with 10% CFG dropout

This replaces DDPM/DDIM, which suffered from cosine-schedule collapse (model learned "predict zero").

## Quick Start

```bash
# Install
uv sync --extra dev

# Train unconditional (80k icons, ~5 min/epoch on M4 Max)
uv run python train.py \
  --epochs 50 --batch_size 128 --grad_accum_steps 2 \
  --lr 1e-3 --max_samples 80000 \
  --device mps --num_workers 0

# Sample with position-occupancy prior (essential for clean shapes)
uv run python sample.py \
  --checkpoint outputs/checkpoints_uncond/dit_uncond_epoch70.pt \
  --n 32 --use_position_prior --open_first 0

# Build visual grid
uv run python scripts/build_grid.py \
  --sample_dir outputs/samples_uncond_epoch70 \
  --out outputs/grid_epoch70.png \
  --label "Epoch 70"

# Score
uv run python score.py \
  --sample_dir outputs/samples_uncond_epoch70 \
  --reference_max 2000 \
  --json_out outputs/score_epoch70.json

# Tests
uv run pytest tests/ -v
```

## Key Results

| Epoch | Loss | Active positions | Visual quality |
|------:|-----:|:----------------:|----------------|
| 10 | 0.074 | 255 (no prior) → 37 (with prior) | Abstract scribbles |
| 20 | 0.067 | ~36 | Closed shapes emerging |
| 30 | 0.061 | ~36 | Icons: envelopes, boxes, circles |
| 40 | 0.059 | ~36 | Crisper geometry |
| 50 | 0.056 | ~36 | Best unconditional |
| 70 | ~0.054 | ~36 | Slight refinement |

**The position-occupancy prior is essential.** Without it, the model outputs 255/256 active positions (3000-char scribbles). With it: ~36 active positions, ~400 chars, clean icon shapes.

## Automated Scoring

`score.py` reports structure-aware metrics (no Inception/FID):

| Metric | What it catches |
|--------|----------------|
| **Position occupancy MAE** | Padding noise drowning real content |
| **Length Wasserstein** | Wrong sequence length vs real data |
| **Mean subpaths** | Fragmented/disconnected paths |
| **Curve ratio** | All-lines vs proper curves |
| **Ink density** | Dense overlapping scribbles |

```bash
uv run python score.py --sample_dir outputs/samples_uncond_epoch70
```

## Project Structure

```
├── src/svg_flow/
│   ├── tokenizer.py      # Custom SVG parser + continuous encoder/decoder
│   ├── model.py          # DiTContinuous + ConditioningEmbedder + EMA
│   └── data.py           # Dataset loaders (unconditional + conditioned)
├── train.py              # Flow-matching training loop
├── sample.py             # Euler ODE sampling with position prior
├── score.py              # Structure-aware evaluation metrics
├── scripts/build_grid.py # PNG grid builder from sampled SVGs
├── tests/                # pytest suite (tokenizer + score metrics)
└── experiments.md        # Full v1→v5 experiment log
```

## Datasets

- **Primary unconditional**: [`starvector/svg-icons-simple`](https://huggingface.co/datasets/starvector/svg-icons-simple) — 80k icons, no labels
- **Primary text-conditioned**: [`starvector/text2svg-stack`](https://huggingface.co/datasets/starvector/text2svg-stack) — 1.24M icons with LLaVA captions
- **Text encoder**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cached locally)

## Limitations & Future Work

- **Unconditional generation saturates** at ~50 epochs. Without text labels, the model learns "what an icon looks like" but not "this is a house."
- **Text conditioning** is implemented but needs more training (text2svg-stack, 1.24M samples).
- **Mode separation** remains soft — outputs are diverse but not class-distinct without conditioning.

## License

MIT
