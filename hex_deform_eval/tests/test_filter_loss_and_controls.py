"""Unit tests for DoG/Sobel filter loss, holdout_cameras, and seed config controls."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "core") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "core"))
if str(REPO_ROOT / "orchestrator") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "orchestrator"))

from utils.filter_loss import VALID_FILTER_ARMS, apply_filter_arm, compute_filter_loss
from pipeline.config.models import ModelParams, OptimizationParams, TrainConfig


@pytest.mark.parametrize("arm", ["dog", "sobel", "gradient", "filterbank", "gaussian1", "gaussian2"])
def test_filter_loss_zero_and_grad(arm: str) -> None:
    torch.manual_seed(0)
    target = torch.rand(1, 3, 32, 32)
    rendered = (target + 0.05 * torch.randn_like(target)).clamp(0.0, 1.0).detach().requires_grad_(True)

    zero_loss = compute_filter_loss(target, target, arm=arm)
    assert float(zero_loss.item()) == pytest.approx(0.0, abs=1e-6)

    loss = compute_filter_loss(rendered, target, arm=arm)
    assert loss.ndim == 0
    assert float(loss.item()) > 0.0
    loss.backward()
    assert rendered.grad is not None
    assert torch.isfinite(rendered.grad).all()
    assert float(rendered.grad.abs().max().item()) > 0.0


def test_filter_loss_channel_counts_and_invalid() -> None:
    x = torch.rand(2, 3, 24, 24)
    assert apply_filter_arm(x, "dog").shape == (2, 1, 24, 24)
    assert apply_filter_arm(x, "sobel").shape == (2, 2, 24, 24)
    assert apply_filter_arm(x, "filterbank").shape == (2, 4, 24, 24)
    assert torch.allclose(apply_filter_arm(x, "sobel"), apply_filter_arm(x, "gradient"))
    with pytest.raises(ValueError):
        apply_filter_arm(x, "nonexistent_filter")
    assert "dog" in VALID_FILTER_ARMS and "sobel" in VALID_FILTER_ARMS


def test_config_models_accept_new_fields() -> None:
    mp = ModelParams(holdout_cameras=["cam04", "cam09"])
    assert mp.holdout_cameras == ["cam04", "cam09"]

    op = OptimizationParams(filter_loss_arm="dog", lambda_filter=0.2, filter_loss_fine_only=True)
    assert op.filter_loss_arm == "dog"
    assert op.lambda_filter == pytest.approx(0.2)
    assert op.filter_loss_fine_only is True

    tc = TrainConfig(seed=6667)
    assert tc.seed == 6667
    assert TrainConfig().seed == 6666


def test_multipleview_holdout_cameras_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scene.multipleview_dataset import multipleview_dataset

    monkeypatch.setattr(multipleview_dataset, "get_video_cam_infos", lambda self, folder: [])

    # Create a tiny 3-camera synthetic multipleview folder
    for cam in ("cam01", "cam04", "cam09"):
        cdir = tmp_path / cam
        cdir.mkdir()
        for f in range(1, 5):
            (cdir / f"frame_{f:05d}.jpg").write_bytes(b"")

    cam_extrinsics = {}
    cam_intrinsics = {}
    for cid, num in [(1, 1), (2, 4), (3, 9)]:
        cam_extrinsics[cid] = SimpleNamespace(
            qvec=np.array([1.0, 0.0, 0.0, 0.0]),
            tvec=np.array([0.0, 0.0, 0.0]),
            camera_id=cid,
            name=f"image{num:02d}.jpg",
        )
        cam_intrinsics[cid] = SimpleNamespace(
            model="PINHOLE",
            width=64,
            height=64,
            params=[50.0, 50.0, 32.0, 32.0],
        )

    ds_train = multipleview_dataset(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        cam_folder=str(tmp_path),
        split="train",
        use_camera_offsets=False,
        holdout_cameras=["cam04", "cam09"],
    )
    assert set(ds_train.cam_names) == {"cam01"}
    assert len(ds_train.image_paths) == 4

    ds_test = multipleview_dataset(
        cam_extrinsics=cam_extrinsics,
        cam_intrinsics=cam_intrinsics,
        cam_folder=str(tmp_path),
        split="test",
        use_camera_offsets=False,
        holdout_cameras=["cam04", "cam09"],
    )
    assert set(ds_test.cam_names) == {"cam01", "cam04", "cam09"}


@pytest.mark.parametrize(
    "preset_name,expected_seed,expected_arm,expected_holdout",
    [
        ("turbine_r1_missing_6_undistorted_h1u_dog", 6666, "dog", []),
        ("turbine_r1_missing_6_undistorted_h1u_sobel", 6666, "sobel", []),
        ("turbine_r1_missing_6_undistorted_l1u_seed6667", 6667, "", []),
        ("turbine_r1_missing_6_undistorted_l1u_holdout", 6666, "", ["cam04", "cam09"]),
    ],
)
def test_new_presets_load_cleanly(
    preset_name: str,
    expected_seed: int,
    expected_arm: str,
    expected_holdout: list[str],
) -> None:
    from pipeline.config import validate_config

    cfg = validate_config(preset_name)
    assert cfg.train.seed == expected_seed
    assert cfg.optim.filter_loss_arm == expected_arm
    assert cfg.model.holdout_cameras == expected_holdout
    assert cfg.model.deform_roi_only is True

