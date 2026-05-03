# SVG Flow

Flow-matching transformer for SVG icon synthesis.

## Architecture

```
Noise [B, 256, 6]  →  DiT  →  SVG path commands + coordinates
```

- **Tokenizer**: Custom SVG parser handling compressed syntax. Converts paths to continuous `[cmd_onehot(4), x_norm, y_norm]` in `[-1, 1]`.
- **DiT**: 8 layers, 8 heads, dim=256, ~9.7M params. AdaLN-Zero on timestep. Key-padding mask ignores padding positions.
- **Flow matching**: `x_t = (1-t)·x_0 + t·ε`. Target `v = ε - x_0`. 50-step Euler ODE sampling.
- **Position prior**: Multiplies command confidence by training-derived occupancy curve. Essential — without it, 255/256 positions stay active.

## Results

![Epoch 70 Samples](assets/samples_epoch70.png)

| Epoch | Loss | Active positions |
|------:|-----:|:----------------:|
| 10 | 0.074 | 255 → 37 (with prior) |
| 20 | 0.067 | ~36 |
| 30 | 0.061 | ~36 |
| 40 | 0.059 | ~36 |
| 50 | 0.056 | ~36 |
| 70 | ~0.054 | ~36 |

```bash
uv sync --extra dev
uv run python train.py --epochs 50 --batch_size 128 --device mps
uv run python sample.py --checkpoint outputs/checkpoints_uncond/dit_uncond_epoch70.pt --n 32 --use_position_prior
uv run pytest tests/ -v
```
