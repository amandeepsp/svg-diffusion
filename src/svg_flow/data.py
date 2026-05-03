"""Dataset loading for continuous SVG diffusion.

Tokenized tensors are cached to disk so re-runs skip the slow parse step.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from svg_flow.tokenizer import MAX_SEQ_LEN, path_to_continuous, _extract_viewbox

logger = logging.getLogger(__name__)


def _norm_tag(t: str) -> str:
    t = t.lower().strip()
    t = re.sub(r"[-_]", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _extract_path(svg: str) -> str | None:
    paths = re.findall(r'<path[^>]*d="([^"]*)"', svg)
    if not paths:
        return None
    return " ".join(paths)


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
