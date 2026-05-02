"""Dataset loading for continuous SVG diffusion.

Tokenized tensors are cached to disk so re-runs skip the (slow) parse step.
Cache is invalidated by changes to (max_samples, MAX_SEQ_LEN, coord normalization),
keyed via a small version tag.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from svg_diffusion.tokenizer import MAX_SEQ_LEN, path_to_continuous

logger = logging.getLogger(__name__)

# Bump when the on-disk format / normalization changes.
_CACHE_VERSION = "v3-coords-pm1"


class SVGContinuousDataset(Dataset):
    """SVG paths as continuous tensors with a per-token validity mask."""

    def __init__(self, seqs: torch.Tensor, masks: torch.Tensor) -> None:
        assert seqs.shape[0] == masks.shape[0]
        self.seqs = seqs
        self.masks = masks

    def __len__(self) -> int:
        return self.seqs.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.seqs[idx], self.masks[idx]


def _extract_path(svg: str) -> str | None:
    paths = re.findall(r'<path[^>]*d="([^"]*)"', svg)
    if not paths:
        return None
    # Multiple <path> elements are concatenated; the tokenizer now inserts
    # explicit M commands at subpath boundaries.
    return " ".join(paths)


def _tokenize_all(svg_texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    seqs: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    counts = {"total": len(svg_texts), "no_path": 0, "tokenize_fail": 0, "kept": 0}

    for svg in svg_texts:
        d = _extract_path(svg)
        if d is None:
            counts["no_path"] += 1
            continue
        cont = path_to_continuous(d)
        if cont is None:
            counts["tokenize_fail"] += 1
            continue

        # Validity mask: True for any row where the cmd-onehot channel is non-zero.
        mask = cont[:, :4].abs().max(dim=-1).values > 1e-6
        seqs.append(cont)
        masks.append(mask)
        counts["kept"] += 1

    if not seqs:
        return (
            torch.empty(0, MAX_SEQ_LEN, 6),
            torch.empty(0, MAX_SEQ_LEN, dtype=torch.bool),
            counts,
        )
    return torch.stack(seqs), torch.stack(masks), counts


def load_from_cached(
    split: str = "train",
    max_samples: int = 20000,
    cache_dir: str = "data/cache",
) -> SVGContinuousDataset:
    """Load tokenized SVG paths, using a disk cache when available."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path / f"{_CACHE_VERSION}_{split}_n{max_samples}_L{MAX_SEQ_LEN}.pt"

    if cache_file.exists():
        logger.info(f"Loading tokenized cache: {cache_file}")
        blob = torch.load(cache_file, weights_only=True)
        return SVGContinuousDataset(blob["seqs"], blob["masks"])

    logger.info("No cache hit — downloading + tokenizing dataset (this is slow)...")
    from datasets import load_dataset

    ds = load_dataset("starvector/svg-icons-simple", split="train")
    svg_texts: list[str] = []
    for i, ex in enumerate(ds):
        if i >= max_samples:
            break
        svg_texts.append(ex["Svg"])

    seqs, masks, counts = _tokenize_all(svg_texts)
    logger.info(
        "Tokenization yield: kept=%d, no_path=%d, tokenize_fail=%d (of %d)",
        counts["kept"],
        counts["no_path"],
        counts["tokenize_fail"],
        counts["total"],
    )

    torch.save({"seqs": seqs, "masks": masks}, cache_file)
    logger.info(f"Saved cache to {cache_file}")
    return SVGContinuousDataset(seqs, masks)
