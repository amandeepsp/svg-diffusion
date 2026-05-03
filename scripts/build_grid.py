"""Build a PNG grid from sampled SVGs.

Usage:
    uv run python scripts/build_grid.py \
        --sample_dir outputs/samples_uncond_epoch50 \
        --out outputs/grid_epoch50.png \
        --cols 8 --cell 128

Requires rsvg-convert (brew install librsvg).
"""

from __future__ import annotations

import argparse
import logging
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_grid(
    sample_dir: str,
    out_path: str,
    cols: int = 8,
    cell_size: int = 128,
    label: str | None = None,
) -> None:
    sample_path = Path(sample_dir)
    svg_files = sorted(sample_path.glob("*.svg"))
    if not svg_files:
        logger.error(f"No SVG files found in {sample_dir}")
        return

    n = len(svg_files)
    rows = math.ceil(n / cols)
    bar_h = 28 if label else 0
    grid = Image.new("RGB", (cols * cell_size, rows * cell_size + bar_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    if label:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        except Exception:
            font = ImageFont.load_default()
        draw.rectangle([0, 0, grid.width, bar_h], fill=(50, 50, 50))
        draw.text((10, 4), label, fill=(255, 255, 255), font=font)

    tmp_pngs: list[Path] = []
    for i, svg in enumerate(svg_files):
        png_tmp = sample_path / f"._tmp_grid_{i:03d}.png"
        subprocess.run(
            ["rsvg-convert", "-w", str(cell_size), "-h", str(cell_size), str(svg)],
            stdout=open(png_tmp, "wb"),
            check=True,
        )
        tmp_pngs.append(png_tmp)
        img = Image.open(png_tmp)
        x = (i % cols) * cell_size
        y = (i // cols) * cell_size + bar_h
        grid.paste(img, (x, y))

    # Cleanup temp files
    for p in tmp_pngs:
        p.unlink(missing_ok=True)

    grid.save(out_path)
    logger.info(f"Saved grid ({cols}x{rows}) to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_dir", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--cell", type=int, default=128)
    parser.add_argument("--label", type=str, default=None)
    args = parser.parse_args()

    build_grid(
        sample_dir=args.sample_dir,
        out_path=args.out,
        cols=args.cols,
        cell_size=args.cell,
        label=args.label,
    )


if __name__ == "__main__":
    main()
