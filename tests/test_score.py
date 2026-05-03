"""Tests for score.py metric helpers."""

from __future__ import annotations

import math

import torch

from score import (
    curve_ratio,
    ink_density_from_png,
    length_distribution_wasserstein,
    occupancy_vector,
    position_occupancy_mae,
    subpath_count,
)


def test_occupancy_vector_empty_tail() -> None:
    """Occupancy vector should handle masks with all-False tails."""
    masks = [
        torch.tensor([True, True, False, False]),
        torch.tensor([True, False, False, False]),
        torch.tensor([True, True, True, False]),
    ]
    occ = occupancy_vector(masks)
    assert occ.shape == (4,)
    assert math.isclose(occ[0].item(), 1.0)
    assert math.isclose(occ[1].item(), 2 / 3, rel_tol=1e-4)
    assert math.isclose(occ[2].item(), 1 / 3, rel_tol=1e-4)
    assert math.isclose(occ[3].item(), 0.0)


def test_occupancy_vector_empty_list() -> None:
    """Empty mask list should return a finite vector."""
    occ = occupancy_vector([])
    assert occ.shape == (1,)
    assert occ[0].item() == 0.0


def test_position_occupancy_mae_perfect_match() -> None:
    """MAE should be ~0 when sample and ref are identical."""
    occ = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0])
    mae = position_occupancy_mae(occ, occ)
    assert mae < 1e-6


def test_position_occupancy_mae_finite_with_empty_tail() -> None:
    """MAE should remain finite even when tail positions are empty."""
    sample = torch.tensor([1.0, 0.5, 0.0, 0.0])
    ref = torch.tensor([1.0, 0.8, 0.3, 0.1])
    mae = position_occupancy_mae(sample, ref)
    assert math.isfinite(mae)
    assert mae > 0.0


def test_length_wasserstein_perfect_match() -> None:
    """Wasserstein should be 0 for identical distributions."""
    w = length_distribution_wasserstein([10, 20, 30], [10, 20, 30])
    assert w < 1e-3


def test_length_wasserstein_shifted() -> None:
    """Wasserstein should reflect the shift between distributions."""
    w = length_distribution_wasserstein([10, 10, 10], [20, 20, 20])
    assert abs(w - 10.0) < 1.0


def test_subpath_count_correctly_counts_m() -> None:
    """subpath_count should count M commands."""
    assert subpath_count("M 0,0 L 1,1 Z") == 1
    assert subpath_count("M 0,0 L 1,1 M 2,2 L 3,3") == 2
    assert subpath_count("m 0,0 l 1,1") == 1  # lowercase m
    assert subpath_count("") == 0


def test_curve_ratio_basic() -> None:
    """curve_ratio should return C / total commands."""
    assert curve_ratio("M 0,0 C 1,1 2,2 3,3 Z") == 1 / 3  # 3 cmds total, 1 C
    assert curve_ratio("M 0,0 L 1,1 L 2,2 Z") == 0.0
    assert curve_ratio("M 0,0 C 1,1 2,2 3,3 C 4,4 5,5 6,6 Z") == 2 / 4


def test_curve_ratio_empty() -> None:
    """curve_ratio should return None for empty paths."""
    assert curve_ratio("") is None


def test_ink_density_blank() -> None:
    """A completely white image should have density 0."""
    from PIL import Image
    import tempfile

    img = Image.new("L", (64, 64), 255)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name
    density = ink_density_from_png(tmp_path)
    assert density == 0.0


def test_ink_density_filled() -> None:
    """A completely black image should have density ~1.0."""
    from PIL import Image
    import tempfile

    img = Image.new("L", (64, 64), 0)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        img.save(tmp.name)
        tmp_path = tmp.name
    density = ink_density_from_png(tmp_path)
    assert density == 1.0
