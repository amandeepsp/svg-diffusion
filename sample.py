"""DDIM sampling for continuous SVG diffusion v2."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import torch
from svgpathtools import parse_path
from tqdm import tqdm

from svg_diffusion.model import DiTContinuous
from svg_diffusion.tokenizer import MAX_SEQ_LEN, NUM_COMMANDS, continuous_to_path


def get_bbox_from_path(path_str: str) -> tuple[float, float, float, float] | None:
    """Extract bounding box from SVG path string."""
    try:
        p = parse_path(path_str)
        xmin, xmax, ymin, ymax = p.bbox()
        return float(xmin), float(xmax), float(ymin), float(ymax)
    except Exception:
        # Fallback: extract all numbers from path
        nums = re.findall(r'[-+]?[0-9]*\.?[0-9]+', path_str)
        coords = [float(n) for n in nums]
        if len(coords) >= 4:
            xs = coords[0::2]
            ys = coords[1::2]
            return min(xs), max(xs), min(ys), max(ys)
        return None


def sample(
    checkpoint: str,
    n: int = 16,
    timesteps: int = 1000,
    sample_steps: int = 50,
    device: str = "mps",
    out_dir: str = "outputs/samples_v2",
) -> None:
    device = torch.device(device if torch.backends.mps.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = DiTContinuous(seq_len=MAX_SEQ_LEN, dim=256, n_layers=8, n_heads=8).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
        timesteps = state.get("timesteps", timesteps)
        schedule = state.get("schedule", "linear")
    else:
        model.load_state_dict(state)
        schedule = "linear"
    model.eval()
    print(f"Loaded checkpoint from {checkpoint} (schedule={schedule}, timesteps={timesteps})")

    # Build schedule
    if schedule == "cosine":
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, device=device)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, 0.0001, 0.9999)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # CRITICAL: clamp to avoid division by zero in DDIM
        alphas_cumprod = torch.clamp(alphas_cumprod, min=1e-6)
    else:
        betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

    step_indices = torch.linspace(timesteps - 1, 0, sample_steps, dtype=torch.long)
    x = torch.randn(n, MAX_SEQ_LEN, NUM_COMMANDS + 2, device=device)

    for i in tqdm(range(len(step_indices)), desc="DDIM Sampling"):
        t_curr = step_indices[i].item()
        t_batch = torch.full((n,), t_curr, dtype=torch.long, device=device)

        with torch.no_grad():
            pred_noise = model(x, t_batch)

        alpha_cumprod_t = alphas_cumprod[t_curr]
        alpha_cumprod_prev = alphas_cumprod[step_indices[i + 1].item()] if i + 1 < len(step_indices) else torch.tensor(1.0, device=device)

        x0_pred = (x - torch.sqrt(1.0 - alpha_cumprod_t) * pred_noise) / torch.sqrt(alpha_cumprod_t)
        x = torch.sqrt(alpha_cumprod_prev) * x0_pred + torch.sqrt(1.0 - alpha_cumprod_prev) * pred_noise

    # Clamp coordinates
    x[:, :, NUM_COMMANDS:] = torch.clamp(x[:, :, NUM_COMMANDS:], 0.0, 1.0)

    # Softmax commands for valid probabilities
    x[:, :, :NUM_COMMANDS] = torch.softmax(x[:, :, :NUM_COMMANDS], dim=-1)

    # Truncate: zero positions where no command has prob > 0.4
    max_cmd_prob = x[:, :, :NUM_COMMANDS].max(dim=-1).values
    x[max_cmd_prob < 0.4] = 0.0

    for i in range(n):
        active = (max_cmd_prob[i] >= 0.4).sum().item()
        path_str = continuous_to_path(x[i])
        if not path_str:
            path_str = "M 12,12"

        bbox = get_bbox_from_path(path_str)
        if bbox:
            xmin, xmax, ymin, ymax = bbox
            w, h = xmax - xmin, ymax - ymin
            pad = max(w, h) * 0.15 + 0.5
            vb = f"{xmin - pad:.2f} {ymin - pad:.2f} {w + 2*pad:.2f} {h + 2*pad:.2f}"
            stroke = max(w, h) * 0.04
            bg_x, bg_y, bg_w, bg_h = xmin - pad, ymin - pad, w + 2*pad, h + 2*pad
        else:
            vb = "0 0 24 24"
            stroke = 0.6
            bg_x, bg_y, bg_w, bg_h = 0, 0, 24, 24

        svg = f"""<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="400" height="400" preserveAspectRatio="xMidYMid meet">
  <rect x="{bg_x:.2f}" y="{bg_y:.2f}" width="{bg_w:.2f}" height="{bg_h:.2f}" fill="white"/>
  <path fill="none" stroke="black" stroke-width="{stroke:.3f}" stroke-linecap="round" stroke-linejoin="round" d="{path_str}" />
</svg>"""
        (out_path / f"ddim_{i:02d}.svg").write_text(svg)
        print(f"Sample {i:02d}: active={active}, len={len(path_str)}, viewBox={vb}")

    for i in range(min(4, n)):
        subprocess.run(["open", str(out_path / f"ddim_{i:02d}.svg")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--out_dir", type=str, default="outputs/samples_v2")
    args = parser.parse_args()
    sample(**vars(args))
