"""Round-trip and behavioural tests for the SVG tokenizer."""

from __future__ import annotations

import re

import torch

from svg_flow.tokenizer import (
    MAX_SEQ_LEN,
    NUM_COMMANDS,
    TOKEN_DIM,
    continuous_to_path,
    is_padding_row,
    path_to_continuous,
)


def _coords_in(d: str) -> list[tuple[float, float]]:
    """Pull out (x, y) pairs after every command for approximate comparison."""
    nums = [float(x) for x in re.findall(r"[-+]?[0-9]*\.?[0-9]+", d)]
    return list(zip(nums[0::2], nums[1::2]))


def test_basic_shape() -> None:
    seq = path_to_continuous("M 1,2 L 3,4 Z")
    assert seq is not None
    assert seq.shape == (MAX_SEQ_LEN, TOKEN_DIM)


def test_padding_is_disambiguated_from_origin_M() -> None:
    """A real M (12,12) -> coord (0,0) after re-centering. The cmd-onehot
    channel is what distinguishes it from padding."""
    seq = path_to_continuous("M 12,12 L 20,20")
    assert seq is not None
    # Row 0 = M(12,12) — coords 0, but onehot non-zero.
    assert seq[0][NUM_COMMANDS].abs().item() < 1e-6
    assert seq[0][NUM_COMMANDS + 1].abs().item() < 1e-6
    assert not is_padding_row(seq[0])
    # Row 2 onwards is padding.
    assert is_padding_row(seq[2])


def test_roundtrip_simple_lines() -> None:
    src = "M 0,0 L 12,0 L 12,12 L 0,12 Z"
    seq = path_to_continuous(src)
    assert seq is not None
    out = continuous_to_path(seq)
    assert out is not None
    assert out.startswith("M")
    assert out.rstrip().endswith("Z")

    src_pts = _coords_in(src)
    out_pts = _coords_in(out)
    # Z's stored coords are an artifact; allow up to one extra pair.
    assert len(out_pts) >= len(src_pts) - 1
    for (sx, sy), (ox, oy) in zip(src_pts, out_pts):
        assert abs(sx - ox) < 0.05
        assert abs(sy - oy) < 0.05


def test_roundtrip_cubic_bezier() -> None:
    src = "M 0,0 C 4,0 8,4 12,12"
    seq = path_to_continuous(src)
    assert seq is not None
    out = continuous_to_path(seq)
    assert out is not None
    assert "C" in out

    src_pts = _coords_in(src)
    out_pts = _coords_in(out)
    assert len(out_pts) == len(src_pts)
    for (sx, sy), (ox, oy) in zip(src_pts, out_pts):
        assert abs(sx - ox) < 0.05
        assert abs(sy - oy) < 0.05


def test_subpath_emits_extra_M() -> None:
    """Two disjoint subpaths must both be marked with M commands."""
    src = "M 0,0 L 4,4 M 12,12 L 20,20"
    seq = path_to_continuous(src)
    assert seq is not None
    out = continuous_to_path(seq)
    assert out is not None
    assert out.count("M") == 2


def test_arc_is_converted_to_cubic() -> None:
    """Arcs are approximated as cubic Bezier segments by the tokenizer."""
    seq = path_to_continuous("M 0,0 A 12,12 0 0 1 24,24")
    assert seq is not None
    # Should contain C commands after the initial M
    cmd_indices = seq[:, :NUM_COMMANDS].argmax(dim=-1).tolist()
    assert 2 in cmd_indices  # C command index


def test_quadratic_converted_to_cubic() -> None:
    seq = path_to_continuous("M 0,0 Q 6,12 12,0")
    assert seq is not None
    # Three C rows after the M.
    cmd_indices = seq[1:4, :NUM_COMMANDS].argmax(dim=-1).tolist()
    assert cmd_indices == [2, 2, 2]  # C, C, C


def test_oversize_rejected() -> None:
    long_d = "M 0,0 " + " ".join(f"L {i % 24},{(i * 2) % 24}" for i in range(MAX_SEQ_LEN + 5))
    assert path_to_continuous(long_d) is None


def test_padding_row_helper() -> None:
    pad = torch.zeros(TOKEN_DIM)
    assert is_padding_row(pad)
    nonpad = torch.zeros(TOKEN_DIM)
    nonpad[0] = 1.0
    assert not is_padding_row(nonpad)
