"""Unit tests for post-segmentation part joining and per-part motion amplification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "core"))
if str(REPO_ROOT / "orchestrator") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "orchestrator"))

from motion_amp.part_merge import build_per_gaussian_gain, merge_segmentation_parts
from pipeline.config.models import AmpConfig


def _synthetic_4part_scene():
    """Create 4 foreground parts: (0, 1) share +X sine motion; (2, 3) share +Y opposite-phase motion;
    plus -2 background and -1 floaters.
    """
    t = np.linspace(0.0, 2.0 * np.pi, 40, dtype=np.float32)
    labels = np.array([-2] * 20 + [-1] * 10 + [0] * 15 + [1] * 12 + [2] * 10 + [3] * 8, dtype=np.int64)
    n = len(labels)
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 0.05, size=(n, 3)).astype(np.float32)
    traj = np.repeat(base[:, None, :], len(t), axis=1)

    # Parts 0 & 1 move identically along +X
    traj[labels == 0, :, 0] += 0.1 * np.sin(t)[None, :]
    traj[labels == 1, :, 0] += 0.1 * np.sin(t)[None, :]
    # Parts 2 & 3 move identically along +Y with pi/2 phase shift
    traj[labels == 2, :, 1] += 0.1 * np.cos(t)[None, :]
    traj[labels == 3, :, 1] += 0.1 * np.cos(t)[None, :]
    return labels, traj


def test_merge_preserves_negative_labels_and_merges_comoving_parts() -> None:
    labels, traj = _synthetic_4part_scene()

    merged, info = merge_segmentation_parts(labels, traj, target_n_parts=2, motion_weight=1.0, spatial_weight=0.1)
    assert info["initial_n_parts"] == 4
    assert info["final_n_parts"] == 2
    # Background and floaters untouched
    assert np.all(merged[labels == -2] == -2)
    assert np.all(merged[labels == -1] == -1)
    # Co-moving pairs (0,1) and (2,3) must join together
    assert info["merge_map"][0] == info["merge_map"][1]
    assert info["merge_map"][2] == info["merge_map"][3]
    assert info["merge_map"][0] != info["merge_map"][2]
    # Largest joined part (0+1 = 27 pts) gets new ID 0; smaller (2+3 = 18 pts) gets ID 1
    assert info["merge_map"][0] == 0
    assert info["part_sizes"] == {0: 27, 1: 18}


def test_merge_target_1_and_noop() -> None:
    labels, traj = _synthetic_4part_scene()

    m1, info1 = merge_segmentation_parts(labels, traj, target_n_parts=1)
    assert info1["final_n_parts"] == 1
    assert set(np.unique(m1).tolist()) == {-2, -1, 0}

    m_none, info_none = merge_segmentation_parts(labels, traj, target_n_parts=None)
    assert info_none["final_n_parts"] == 4
    assert np.array_equal(m_none, labels)

    m_high, info_high = merge_segmentation_parts(labels, traj, target_n_parts=10)
    assert info_high["final_n_parts"] == 4
    assert np.array_equal(m_high, labels)


def test_build_per_gaussian_gain_and_coherence() -> None:
    labels = np.array([-2, -1, 0, 0, 1, 1], dtype=np.int64)

    g_all = build_per_gaussian_gain(labels, base_factor=5.0)
    assert np.allclose(g_all, [1.0, 1.0, 5.0, 5.0, 5.0, 5.0])

    g_sel = build_per_gaussian_gain(labels, base_factor=5.0, amplify_parts=[0])
    assert np.allclose(g_sel, [1.0, 1.0, 5.0, 5.0, 1.0, 1.0])

    g_diff = build_per_gaussian_gain(labels, base_factor=5.0, part_amp_factors={0: 6.0, 1: 2.0})
    assert np.allclose(g_diff, [1.0, 1.0, 6.0, 6.0, 2.0, 2.0])


def test_amp_config_part_controls_validation() -> None:
    cfg = AmpConfig(
        seg_labels="seg.npz",
        target_n_parts=3,
        amplify_parts=[0, 1],
        part_amp_factors={0: 5.0, 1: 2.0},
        part_coherence=0.5,
    )
    assert cfg.target_n_parts == 3
    assert cfg.part_coherence == pytest.approx(0.5)

    with pytest.raises(ValueError, match="target_n_parts"):
        AmpConfig(target_n_parts=0)

    with pytest.raises(ValueError, match="part_coherence"):
        AmpConfig(part_coherence=1.5)
