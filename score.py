"""Automated scoring for generated SVG samples.

Two tiers of metrics:

(1) Validity   — cheap sanity (parse rate, has-curve, has-close, length).
(2) Quality    — distribution match vs. real data + sample diversity.
                 These are what actually catch the "averages all 80k modes
                 into abstract shapes" failure described in the README.

Run:
    uv run python score.py --sample_dir outputs/samples_v2 \
                           --reference_max 2000
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from pathlib import Path

from svgpathtools import parse_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


CMD_NAMES = ["M", "L", "C", "Z"]


# --------------------------------------------------------------------------- #
# Path/cmd extraction
# --------------------------------------------------------------------------- #


def _extract_path_d(svg_text: str) -> str | None:
    paths = re.findall(r'<path[^>]*d="([^"]*)"', svg_text)
    if not paths:
        return None
    return " ".join(paths)


def _cmd_histogram(d: str) -> dict[str, int]:
    """Count occurrences of each absolute path command (uppercase)."""
    counts = {c: 0 for c in CMD_NAMES}
    for ch in d:
        cu = ch.upper()
        if cu in counts:
            counts[cu] += 1
    return counts


def _path_length_chars(d: str) -> int:
    return len(d)


def _num_segments(d: str) -> int:
    try:
        return len(parse_path(d))
    except Exception:
        return 0


# --------------------------------------------------------------------------- #
# Distribution-match metrics
# --------------------------------------------------------------------------- #


def _normalize(hist: dict[str, int]) -> dict[str, float]:
    total = sum(hist.values())
    if total == 0:
        return {k: 0.0 for k in hist}
    return {k: v / total for k, v in hist.items()}


def _kl(p: dict[str, float], q: dict[str, float], eps: float = 1e-8) -> float:
    """KL(p || q) over a shared discrete support."""
    keys = set(p) | set(q)
    out = 0.0
    for k in keys:
        pk = p.get(k, 0.0) + eps
        qk = q.get(k, 0.0) + eps
        out += pk * math.log(pk / qk)
    return out


def _jensen_shannon(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}
    return 0.5 * (_kl(p, m) + _kl(q, m))


def _wasserstein1(xs: list[float], ys: list[float]) -> float:
    """Wasserstein-1 between two empirical 1D distributions (sorted-CDF form)."""
    if not xs or not ys:
        return float("inf")
    xs_s = sorted(xs)
    ys_s = sorted(ys)
    n, m = len(xs_s), len(ys_s)
    # Resample both to the same grid (1000 points) and compare quantiles.
    grid = 1000
    qx = [xs_s[int(i * (n - 1) / (grid - 1))] for i in range(grid)]
    qy = [ys_s[int(i * (m - 1) / (grid - 1))] for i in range(grid)]
    return sum(abs(a - b) for a, b in zip(qx, qy)) / grid


def _aggregate_cmd_hist(ds: list[str]) -> dict[str, float]:
    agg = {c: 0 for c in CMD_NAMES}
    for d in ds:
        for k, v in _cmd_histogram(d).items():
            agg[k] += v
    return _normalize(agg)


# --------------------------------------------------------------------------- #
# Reference-data loader (cached HF download)
# --------------------------------------------------------------------------- #


def load_reference_paths(max_n: int = 2000) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("starvector/svg-icons-simple", split="train")
    out: list[str] = []
    for i, ex in enumerate(ds):
        if i >= max_n:
            break
        d = _extract_path_d(ex["Svg"])
        if d is not None:
            out.append(d)
    return out


# --------------------------------------------------------------------------- #
# Top-level scorer
# --------------------------------------------------------------------------- #


def score_samples(sample_dir: str, reference_max: int = 2000) -> dict:
    sample_path = Path(sample_dir)
    svg_files = sorted(sample_path.glob("*.svg"))
    if not svg_files:
        logger.warning(f"No SVG files found in {sample_dir}")
        return {}

    sample_ds: list[str] = []
    valid_parse = 0
    has_close = 0
    has_curve = 0
    sample_lengths: list[float] = []
    sample_segs: list[float] = []

    for svg_file in svg_files:
        d = _extract_path_d(svg_file.read_text())
        if d is None:
            continue
        try:
            parse_path(d)
        except Exception:
            continue
        valid_parse += 1
        sample_ds.append(d)
        sample_lengths.append(_path_length_chars(d))
        sample_segs.append(_num_segments(d))
        if "Z" in d.upper():
            has_close += 1
        if "C" in d.upper():
            has_curve += 1

    total = len(svg_files)
    sample_cmd_hist = _aggregate_cmd_hist(sample_ds)

    # Diversity: spread of per-sample command histograms (JS distance to mean).
    if len(sample_ds) > 1:
        per_sample_hists = [_normalize(_cmd_histogram(d)) for d in sample_ds]
        mean_hist = {
            k: sum(h.get(k, 0.0) for h in per_sample_hists) / len(per_sample_hists)
            for k in CMD_NAMES
        }
        diversity = sum(_jensen_shannon(h, mean_hist) for h in per_sample_hists) / len(
            per_sample_hists
        )
    else:
        diversity = 0.0

    # Reference comparison.
    logger.info(f"Loading {reference_max} reference paths for distribution comparison...")
    ref_ds = load_reference_paths(reference_max)
    ref_cmd_hist = _aggregate_cmd_hist(ref_ds)
    ref_lengths = [_path_length_chars(d) for d in ref_ds]
    ref_segs = [float(_num_segments(d)) for d in ref_ds]

    cmd_kl = _kl(sample_cmd_hist, ref_cmd_hist)
    cmd_js = _jensen_shannon(sample_cmd_hist, ref_cmd_hist)
    length_w1 = _wasserstein1(sample_lengths, [float(x) for x in ref_lengths])
    seg_w1 = _wasserstein1(sample_segs, ref_segs)

    return {
        "total": total,
        # Validity
        "valid_rate": valid_parse / total,
        "closed_rate": has_close / total,
        "curve_rate": has_curve / total,
        "avg_path_length": sum(sample_lengths) / max(1, len(sample_lengths)),
        # Distribution match
        "sample_cmd_hist": sample_cmd_hist,
        "ref_cmd_hist": ref_cmd_hist,
        "cmd_kl_sample_to_ref": cmd_kl,
        "cmd_js_sample_to_ref": cmd_js,
        "length_wasserstein": length_w1,
        "n_segments_wasserstein": seg_w1,
        # Diversity
        "cmd_diversity_js_to_mean": diversity,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_dir", type=str, default="outputs/samples_v2")
    parser.add_argument(
        "--reference_max",
        type=int,
        default=2000,
        help="Number of real icons to use for distribution comparison.",
    )
    args = parser.parse_args()

    r = score_samples(args.sample_dir, args.reference_max)
    if not r:
        return

    bar = "=" * 60
    report = "\n".join(
        [
            "",
            bar,
            f"SVG Sample Scoring: {args.sample_dir}",
            bar,
            f"Total samples:          {r['total']}",
            f"Valid SVG parse:        {r['valid_rate']:.1%}",
            f"Closed paths (Z):       {r['closed_rate']:.1%}",
            f"Contains curves (C):    {r['curve_rate']:.1%}",
            f"Avg path length:        {r['avg_path_length']:.0f} chars",
            "",
            "-- Command distribution --",
            f"  sample : {r['sample_cmd_hist']}",
            f"  real   : {r['ref_cmd_hist']}",
            f"  KL(sample||real) : {r['cmd_kl_sample_to_ref']:.4f}",
            f"  JS                : {r['cmd_js_sample_to_ref']:.4f}    (lower = better match)",
            "",
            "-- Length / structure match --",
            f"  Wasserstein on path-length    : {r['length_wasserstein']:.2f}",
            f"  Wasserstein on segment-count  : {r['n_segments_wasserstein']:.2f}",
            "",
            "-- Diversity --",
            f"  Mean JS(per-sample cmd-hist, batch mean) : "
            f"{r['cmd_diversity_js_to_mean']:.4f}    (higher = more diverse)",
            bar,
        ]
    )
    logger.info(report)


if __name__ == "__main__":
    main()
