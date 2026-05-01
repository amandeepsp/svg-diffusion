"""Dataset loading for continuous SVG diffusion — uses cached v1 data to avoid streaming blocks."""

from __future__ import annotations

import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from svg_diffusion.tokenizer import path_to_continuous, MAX_SEQ_LEN


class SVGContinuousDataset(Dataset):
    """Loads SVG paths and converts to continuous representation."""

    def __init__(self, svg_texts: list[str]) -> None:
        self.seqs = []
        self.masks = []
        for svg in svg_texts:
            d = self._extract_path(svg)
            if d is None:
                continue
            cont = path_to_continuous(d)
            if cont is None:
                continue
            mask = torch.ones(MAX_SEQ_LEN, dtype=torch.bool)
            nonpad = (cont.abs().sum(dim=-1) > 1e-6).sum().item()
            mask[nonpad:] = False
            self.seqs.append(cont)
            self.masks.append(mask)

    def _extract_path(self, svg: str) -> str | None:
        m = re.search(r'<path[^>]*d="([^"]*)"', svg)
        return m.group(1) if m else None

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.seqs[idx], self.masks[idx]


def load_from_cached(split: str = "train", max_samples: int = 20000) -> SVGContinuousDataset:
    """Load SVG texts from HuggingFace dataset."""
    from datasets import load_dataset

    ds = load_dataset("starvector/svg-icons-simple", split="train")
    svg_texts = []
    for i, ex in enumerate(ds):
        if i >= max_samples:
            break
        svg_texts.append(ex["Svg"])

    return SVGContinuousDataset(svg_texts)
