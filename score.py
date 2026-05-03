"""Structure-aware scoring for generated SVG samples.

Compares a directory of generated SVGs against a cached reference dataset
of real icons.  Metrics are chosen to catch the failure modes we have
actually seen (padding noise, open paths, all-line icons, dense scribbles).

Usage:
    uv run python score.py --sample_dir outputs/samples_uncond_epoch70 \
                           --reference_max 2000 \
                           --json_out outputs/score_epoch70.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import subprocess
import tempfile
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor

from svg_flow.tokenizer import NUM_COMMANDS, path_to_continuous_with_viewbox

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── helpers ────────────────────────────────────────────────────────────────


def _extract_path_d(svg_text: str) -> str | None:
    paths = re.findall(r'<path[^>]*d="([^"]*)"', svg_text)
    if not paths:
        return None
    return " ".join(paths)


def _count_cmds(d: str) -> dict[str, int]:
    """Count absolute commands in a path string."""
    counts = {"M": 0, "L": 0, "C": 0, "Z": 0}
    for ch in d:
        cu = ch.upper()
        if cu in counts:
            counts[cu] += 1
    return counts


def _normalize_vec(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    s = v.sum()
    if s < eps:
        return v + eps
    return v / s


def _kl_div(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> float:
    """KL(p || q) in nats."""
    return float((p * ((p + eps).log() - (q + eps).log())).sum())


def _wasserstein_1d(xs: list[float], ys: list[float]) -> float:
    """Wasserstein-1 between two empirical 1-D distributions."""
    if not xs or not ys:
        return float("inf")
    xs_s, ys_s = sorted(xs), sorted(ys)
    n, m = len(xs_s), len(ys_s)
    grid = 1000
    qx = [xs_s[int(i * (n - 1) / (grid - 1))] for i in range(grid)]
    qy = [ys_s[int(i * (m - 1) / (grid - 1))] for i in range(grid)]
    return sum(abs(a - b) for a, b in zip(qx, qy)) / grid


# ── metric helpers (pure, testable) ────────────────────────────────────────


def occupancy_vector(masks: list[Tensor]) -> torch.Tensor:
    """Mean occupancy rate per position from a list of bool masks.

    Args:
        masks: list of [seq_len] bool tensors.

    Returns:
        [seq_len] float tensor with values in [0, 1].
    """
    if not masks:
        return torch.zeros(1)
    stacked = torch.stack([m.float() for m in masks])  # [N, L]
    return stacked.mean(dim=0)


def position_occupancy_mae(sample_occ: torch.Tensor, ref_occ: torch.Tensor) -> float:
    """Mean absolute error between two raw position-occupancy curves.

    Values are in [0, 1] per position.  Lower = better match.
    """
    return float((sample_occ - ref_occ).abs().mean())


def length_distribution_wasserstein(
    sample_lengths: list[int], ref_lengths: list[int]
) -> float:
    """Wasserstein-1 between two empirical length distributions."""
    return _wasserstein_1d([float(x) for x in sample_lengths], [float(x) for x in ref_lengths])


def subpath_count(d: str) -> int:
    """Number of subpaths = number of M commands."""
    return d.upper().count("M")


def curve_ratio(d: str) -> float | None:
    """C commands / total active commands.  Returns None for empty paths."""
    counts = _count_cmds(d)
    total = sum(counts.values())
    if total == 0:
        return None
    return counts["C"] / total


def ink_density_from_png(png_path: Path, threshold: int = 250) -> float:
    """Non-white pixels / bounding-box area.  0 = blank, ~1 = completely filled."""
    img = Image.open(png_path).convert("L")
    arr = torch.tensor(list(img.get_flattened_data()), dtype=torch.uint8).view(
        img.height, img.width
    )
    mask = arr < threshold
    if not mask.any():
        return 0.0
    ys, xs = torch.where(mask)
    bbox_area = int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    if bbox_area == 0:
        return 0.0
    return float(mask.sum().item()) / bbox_area


# ── reference loader ───────────────────────────────────────────────────────


def load_reference_masks(cache_path: str, max_n: int = 2000) -> list[Tensor]:
    """Load bool masks from the cached training tensor file."""
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(f"Reference cache not found: {cache_path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    masks = data.get("masks", [])
    if not masks:
        raise ValueError("No 'masks' key in reference cache")
    return masks[:max_n]


# ── main scorer ────────────────────────────────────────────────────────────


def score_samples(
    sample_dir: str,
    reference_cache: str = "data/cache/icons_uncond_n80000_L256.pt",
    reference_max: int = 2000,
    render_size: int = 128,
    no_raster: bool = False,
) -> dict:
    sample_path = Path(sample_dir)
    svg_files = sorted(sample_path.glob("*.svg"))
    if not svg_files:
        logger.warning(f"No SVG files found in {sample_dir}")
        return {}

    logger.info(f"Scoring {len(svg_files)} samples against {reference_max} references...")

    ref_masks = load_reference_masks(reference_cache, reference_max)
    ref_occ = occupancy_vector(ref_masks)

    sample_masks: list[Tensor] = []
    sample_lengths: list[int] = []
    subpath_counts: list[int] = []
    curve_ratios: list[float] = []
    ink_densities: list[float] = []

    path_extracted = 0
    tokenizer_parsed = 0
    blank_renders = 0
    failed_ink = 0

    for svg_file in svg_files:
        svg_text = svg_file.read_text()
        d = _extract_path_d(svg_text)
        if d is None:
            continue
        path_extracted += 1

        # Tokenizer parse
        seq = path_to_continuous_with_viewbox(svg_text)
        if seq is None:
            continue
        tokenizer_parsed += 1

        mask = seq[:, :NUM_COMMANDS].abs().max(dim=-1).values > 1e-4
        sample_masks.append(mask)
        length = int(mask.sum().item())
        sample_lengths.append(length)

        # Subpath count
        subpath_counts.append(subpath_count(d))

        # Curve ratio
        cr = curve_ratio(d)
        if cr is not None:
            curve_ratios.append(cr)

        # Ink density
        if not no_raster:
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                subprocess.run(
                    ["rsvg-convert", "-w", str(render_size), "-h", str(render_size), str(svg_file)],
                    stdout=open(tmp_path, "wb"),
                    check=True,
                )
                density = ink_density_from_png(tmp_path)
                ink_densities.append(density)
                if density < 0.001:
                    blank_renders += 1
                tmp_path.unlink(missing_ok=True)
            except Exception as e:
                logger.debug(f"Ink density failed for {svg_file.name}: {e}")
                failed_ink += 1

    total = len(svg_files)
    n_parsed = len(sample_masks)

    if n_parsed == 0:
        logger.error("No samples could be parsed by the tokenizer")
        return {"total": total}

    sample_occ = occupancy_vector(sample_masks)
    occ_mae = position_occupancy_mae(sample_occ, ref_occ)

    ref_lengths = [int(m.sum().item()) for m in ref_masks]
    len_w1 = length_distribution_wasserstein(sample_lengths, ref_lengths)

    result = {
        "total": total,
        # Sanity
        "path_extract_rate": path_extracted / total,
        "tokenizer_parse_rate": tokenizer_parsed / total,
        "blank_render_rate": blank_renders / max(1, len(ink_densities)),
        # Length
        "mean_active_positions": sum(sample_lengths) / n_parsed,
        "median_active_positions": sorted(sample_lengths)[len(sample_lengths) // 2],
        "p90_active_positions": sorted(sample_lengths)[int(0.9 * len(sample_lengths))],
        "length_wasserstein": len_w1,
        # Position occupancy
        "position_occupancy_mae": occ_mae,
        # Subpaths
        "mean_subpaths": sum(subpath_counts) / n_parsed,
        "subpath_min": min(subpath_counts),
        "subpath_max": max(subpath_counts),
        # Curves
        "mean_curve_ratio": sum(curve_ratios) / max(1, len(curve_ratios)),
        "curve_ratio_std": _std(curve_ratios),
        # Ink
        "mean_ink_density": sum(ink_densities) / max(1, len(ink_densities)),
        "ink_density_std": _std(ink_densities),
        "failed_ink_count": failed_ink,
    }
    return result


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    return math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))


def _fmt_report(r: dict, sample_dir: str) -> str:
    bar = "=" * 60
    lines = [
        "",
        bar,
        f"SVG Sample Scoring: {sample_dir}",
        bar,
        f"Total samples:            {r['total']}",
        f"Path extract rate:        {r['path_extract_rate']:.1%}",
        f"Tokenizer parse rate:     {r['tokenizer_parse_rate']:.1%}",
        f"Blank render rate:        {r['blank_render_rate']:.1%}",
        "",
        "-- Active positions --",
        f"  Mean:   {r['mean_active_positions']:.1f}",
        f"  Median: {r['median_active_positions']:.0f}",
        f"  P90:    {r['p90_active_positions']:.0f}",
        f"  Length Wasserstein:     {r['length_wasserstein']:.1f}",
        "",
        "-- Position occupancy MAE --",
        f"  MAE(sample, real): {r['position_occupancy_mae']:.4f}  (lower = better match)",
        "",
        "-- Subpaths (M commands) --",
        f"  Mean: {r['mean_subpaths']:.2f}  range [{r['subpath_min']}, {r['subpath_max']}]",
        "",
        "-- Curve ratio (C / total cmds) --",
        f"  Mean: {r['mean_curve_ratio']:.3f}  std: {r['curve_ratio_std']:.3f}",
        "",
        "-- Ink density --",
        f"  Mean: {r['mean_ink_density']:.4f}  std: {r['ink_density_std']:.4f}",
        f"  Failed renders: {r['failed_ink_count']}",
        bar,
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score generated SVG samples")
    parser.add_argument("--sample_dir", type=str, required=True)
    parser.add_argument("--reference_max", type=int, default=2000)
    parser.add_argument(
        "--reference_cache",
        type=str,
        default="data/cache/icons_uncond_n80000_L256.pt",
    )
    parser.add_argument("--render_size", type=int, default=128)
    parser.add_argument("--json_out", type=str, default=None)
    parser.add_argument("--no_raster", action="store_true", help="Skip ink density")
    args = parser.parse_args()

    result = score_samples(
        sample_dir=args.sample_dir,
        reference_cache=args.reference_cache,
        reference_max=args.reference_max,
        render_size=args.render_size,
        no_raster=args.no_raster,
    )
    if not result:
        return

    logger.info(_fmt_report(result, args.sample_dir))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2))
        logger.info(f"Saved JSON to {args.json_out}")


if __name__ == "__main__":
    main()
