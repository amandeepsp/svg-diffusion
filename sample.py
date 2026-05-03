"""Flow-matching (Euler ODE) sampling for unconditional SVG diffusion.

Uses EMA weights when present.

Sampling:
  Start:  x_1 ~ N(0, I)
  Step:   x_{t - Δt} = x_t - Δt * v_θ(x_t, t)
  End:    x_0
"""

from __future__ import annotations

import argparse
import logging
import re
import subprocess
from pathlib import Path

import torch
from tqdm import tqdm

from svg_flow.model import DiTContinuous
from svg_flow.tokenizer import MAX_SEQ_LEN, NUM_COMMANDS, TOKEN_DIM, continuous_to_path
from svg_flow.utils import pick_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_bbox_from_path(path_str: str) -> tuple[float, float, float, float] | None:
    nums = re.findall(r"[-+]?[0-9]*\.?[0-9]+", path_str)
    coords = [float(n) for n in nums]
    if len(coords) >= 4:
        xs = coords[0::2]
        ys = coords[1::2]
        return min(xs), max(xs), min(ys), max(ys)
    return None


def sample(
    checkpoint: str,
    n: int = 16,
    sample_steps: int = 50,
    device: str = "auto",
    out_dir: str = "outputs/samples_uncond",
    use_ema: bool = True,
    cmd_threshold: float = 0.4,
    cmd_temperature: float = 1.0,
    open_first: int = 4,
    use_position_prior: bool = False,
) -> None:
    device = pick_device(device)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        weights = state["ema"] if use_ema and "ema" in state else state["model"]
        loaded_kind = "EMA" if use_ema and "ema" in state else "live"
    else:
        weights = state
        loaded_kind = "live (legacy)"

    model = DiTContinuous(
        seq_len=MAX_SEQ_LEN,
        dim=256,
        n_layers=8,
        n_heads=8,
    ).to(device)
    model.load_state_dict(weights, strict=False)
    model.eval()
    logger.info(f"Loaded {loaded_kind} weights from {checkpoint}")

    # Start from pure noise at t=1.
    x = torch.randn(n, MAX_SEQ_LEN, TOKEN_DIM, device=device)

    dt = 1.0 / sample_steps
    times = torch.linspace(1.0, 0.0, sample_steps + 1, device=device)

    for i in tqdm(range(sample_steps), desc="Euler Sampling"):
        t_curr = times[i]
        t_mapped = (t_curr * 1000).long()
        t_batch = torch.full((n,), t_mapped.item(), dtype=torch.long, device=device)

        with torch.no_grad():
            v = model(x, t_batch)

        x = x - dt * v

    # Post-process.
    x[:, :, NUM_COMMANDS:] = torch.clamp(x[:, :, NUM_COMMANDS:], -1.0, 1.0)
    x[:, :, :NUM_COMMANDS] = torch.softmax(x[:, :, :NUM_COMMANDS] / cmd_temperature, dim=-1)
    max_cmd_prob = x[:, :, :NUM_COMMANDS].max(dim=-1).values

    # Position-occupancy prior: downweight tail positions where training
    # data rarely has active commands.
    if use_position_prior:
        prior_path = Path("data/position_prior.pt")
        if prior_path.exists():
            prior_blob = torch.load(prior_path, map_location="cpu", weights_only=True)
            prior = prior_blob["prior"].to(device)  # [256]
            max_cmd_prob = max_cmd_prob * prior.unsqueeze(0)  # [B, 256]
        else:
            logger.warning("Position prior not found at data/position_prior.pt — skipping")

    x[max_cmd_prob < cmd_threshold] = 0.0

    for i in range(n):
        active = (max_cmd_prob[i] >= cmd_threshold).sum().item()
        path_str = continuous_to_path(x[i])
        if not path_str:
            path_str = "M 12,12"

        bbox = get_bbox_from_path(path_str)
        if bbox:
            xmin, xmax, ymin, ymax = bbox
            w, h = xmax - xmin, ymax - ymin
            if w < 0.1 or h < 0.1:
                vb = "0 0 24 24"
                stroke = 0.6
                bg_x, bg_y, bg_w, bg_h = 0.0, 0.0, 24.0, 24.0
            else:
                pad = max(w, h) * 0.15 + 0.5
                vb = f"{xmin - pad:.2f} {ymin - pad:.2f} {w + 2 * pad:.2f} {h + 2 * pad:.2f}"
                stroke = max(w, h) * 0.04
                bg_x, bg_y, bg_w, bg_h = xmin - pad, ymin - pad, w + 2 * pad, h + 2 * pad
        else:
            vb = "0 0 24 24"
            stroke = 0.6
            bg_x, bg_y, bg_w, bg_h = 0.0, 0.0, 24.0, 24.0

        svg = f"""<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="400" height="400" preserveAspectRatio="xMidYMid meet">
  <rect x="{bg_x:.2f}" y="{bg_y:.2f}" width="{bg_w:.2f}" height="{bg_h:.2f}" fill="white"/>
  <path fill="none" stroke="black" stroke-width="{stroke:.3f}" stroke-linecap="round" stroke-linejoin="round" d="{path_str}" />
</svg>"""
        (out_path / f"euler_{i:02d}.svg").write_text(svg)
        logger.info(f"Sample {i:02d}: active={active}, len={len(path_str)}, viewBox={vb}")

    for i in range(min(open_first, n)):
        subprocess.run(["open", str(out_path / f"euler_{i:02d}.svg")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"]
    )
    parser.add_argument("--out_dir", type=str, default="outputs/samples_uncond")
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--cmd_threshold", type=float, default=0.4)
    parser.add_argument(
        "--cmd_temperature",
        type=float,
        default=1.0,
        help="Soften (<1) or sharpen (>1) command onehots",
    )
    parser.add_argument(
        "--use_position_prior",
        action="store_true",
        help="Multiply command probs by training-derived position-occupancy prior",
    )
    parser.add_argument(
        "--open_first",
        type=int,
        default=4,
        help="How many samples to auto-open in viewer (0 = none)",
    )
    args = parser.parse_args()
    sample(
        checkpoint=args.checkpoint,
        n=args.n,
        sample_steps=args.sample_steps,
        device=args.device,
        out_dir=args.out_dir,
        use_ema=not args.no_ema,
        cmd_threshold=args.cmd_threshold,
        cmd_temperature=args.cmd_temperature,
        use_position_prior=args.use_position_prior,
        open_first=args.open_first,
    )
