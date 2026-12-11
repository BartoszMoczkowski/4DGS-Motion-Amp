"""CPU unit tests for core/scene/background_branch.py (no CUDA rasterizer required)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

torch = pytest.importorskip("torch")

_BG_MOD_PATH = Path(__file__).resolve().parents[2] / "core" / "scene" / "background_branch.py"
_SPEC = importlib.util.spec_from_file_location("_bg_branch_cpu_mod", str(_BG_MOD_PATH))
assert _SPEC is not None and _SPEC.loader is not None
_BG_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BG_MOD)

AppearanceAdapter = _BG_MOD.AppearanceAdapter
StaticBackgroundBranch = _BG_MOD.StaticBackgroundBranch
filter_pcd_to_roi = _BG_MOD.filter_pcd_to_roi
load_background_ref = _BG_MOD.load_background_ref
sample_roi_pcd = _BG_MOD.sample_roi_pcd
save_background_ref = _BG_MOD.save_background_ref
sha256_file = _BG_MOD.sha256_file


def _write_3dgs_ply(path: Path, n_pts: int = 16, sh_degree: int = 3) -> None:
    n_rest = 3 * (sh_degree + 1) ** 2 - 3
    attrs = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    attrs += [f"f_rest_{i}" for i in range(n_rest)]
    attrs += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    dtype = [(a, "f4") for a in attrs]

    rng = np.random.default_rng(42)
    arr = np.zeros(n_pts, dtype=dtype)
    arr["x"] = rng.uniform(-1.0, 1.0, size=n_pts)
    arr["y"] = rng.uniform(-1.0, 1.0, size=n_pts)
    arr["z"] = rng.uniform(-1.0, 1.0, size=n_pts)
    arr["f_dc_0"] = 0.2
    arr["f_dc_1"] = 0.3
    arr["f_dc_2"] = 0.4
    arr["opacity"] = 1.0
    arr["scale_0"] = -3.0
    arr["scale_1"] = -3.0
    arr["scale_2"] = -3.0
    arr["rot_0"] = 1.0

    el = PlyElement.describe(arr, "vertex")
    PlyData([el]).write(str(path))


def _make_asset(tmp_path: Path, n_pts: int = 16) -> Path:
    asset_dir = tmp_path / "8_12_background"
    asset_dir.mkdir(parents=True, exist_ok=True)
    ply_path = asset_dir / "background.ply"
    _write_3dgs_ply(ply_path, n_pts=n_pts)
    manifest = {
        "bg_id": "8_12_background",
        "background_ply": "background.ply",
        "ply_sha256": sha256_file(ply_path),
        "roi_bbox": [-0.2, -0.2, -0.2, 0.2, 0.2, 0.2],
    }
    (asset_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return asset_dir


def test_static_background_branch_frozen_in_compositional_and_arm_c(tmp_path: Path):
    asset_dir = _make_asset(tmp_path, n_pts=20)

    # Arm D: compositional — every tensor is a frozen buffer
    bg_d = StaticBackgroundBranch(asset_dir, mode="compositional", device="cpu")
    assert bg_d.num_points == 20
    assert list(bg_d.parameters()) == []
    assert bg_d.get_color_parameters() == []
    assert not bg_d._xyz.requires_grad
    assert not bg_d._features_dc.requires_grad

    snap = bg_d.geometry_snapshot()
    assert bg_d.compute_geometry_drift_l2(snap) == 0.0

    # Arm C: frozen_geom — geometry frozen, SH color trainable
    bg_c = StaticBackgroundBranch(asset_dir, mode="frozen_geom", device="cpu")
    assert not bg_c._xyz.requires_grad
    assert not bg_c._scaling.requires_grad
    assert not bg_c._rotation.requires_grad
    assert not bg_c._opacity.requires_grad
    assert bg_c._features_dc.requires_grad
    assert bg_c._features_rest.requires_grad
    assert len(bg_c.get_color_parameters()) == 2


def test_static_background_branch_detects_hash_mismatch(tmp_path: Path):
    asset_dir = _make_asset(tmp_path, n_pts=8)
    _write_3dgs_ply(asset_dir / "background.ply", n_pts=9)  # changes hash
    with pytest.raises(ValueError, match="integrity check failed"):
        StaticBackgroundBranch(asset_dir, mode="compositional", device="cpu", verify_hash=True)


def test_appearance_adapter_identity_clamping_and_grad_isolation(tmp_path: Path):
    asset_dir = _make_asset(tmp_path, n_pts=12)
    bg = StaticBackgroundBranch(asset_dir, mode="compositional", device="cpu")
    adapter = AppearanceAdapter(mode="per_camera_affine", cam_names=["cam01", "cam02"])

    # Identity at initialization
    _, _, _, _, shs_id = bg.get_render_tensors(cam_name="cam01", appearance_adapter=adapter)
    _, _, _, _, shs_raw = bg.get_render_tensors(cam_name="cam01", appearance_adapter=None)
    assert torch.allclose(shs_id, shs_raw, atol=1e-6)
    assert float(adapter.regularization_loss(0.01).item()) == pytest.approx(0.0, abs=1e-7)

    # Gradient flows into adapter, NOT into frozen background buffers
    loss = shs_id.pow(2).mean() + adapter.regularization_loss(0.01)
    loss.backward()
    assert adapter.log_gain.grad is not None and float(adapter.log_gain.grad.abs().sum()) > 0
    assert adapter.bias.grad is not None and float(adapter.bias.grad.abs().sum()) > 0
    assert bg._features_dc.grad is None
    assert bg._xyz.grad is None

    # Clamping bounds hold even for extreme raw parameter values
    with torch.no_grad():
        adapter.log_gain.fill_(10.0)
        adapter.bias.fill_(5.0)
    gain, bias = adapter._effective_gain_bias("cam01")
    assert float(gain.detach().max()) <= adapter.max_gain + 1e-6
    assert float(bias.detach().max()) <= adapter.max_bias + 1e-6


def test_roi_filtering_and_background_ref_roundtrip(tmp_path: Path):
    asset_dir = _make_asset(tmp_path, n_pts=10)
    bg = StaticBackgroundBranch(asset_dir, mode="compositional", device="cpu")

    ref_path = save_background_ref(tmp_path / "run_out", bg, n_fg_points=500)
    assert ref_path.is_file()
    loaded = load_background_ref(tmp_path / "run_out")
    assert loaded is not None
    assert loaded["bg_id"] == "8_12_background"
    assert loaded["n_bg_points"] == 10
    assert loaded["n_fg_points"] == 500

    # ROI sampling & filtering
    pcd = sample_roi_pcd([-0.1, -0.1, -0.1, 0.1, 0.1, 0.1], n_points=500, pad_m=0.02)
    assert pcd.points.shape == (500, 3)
    assert np.all(pcd.points >= -0.1201) and np.all(pcd.points <= 0.1201)

    filtered = filter_pcd_to_roi(pcd, [-0.05, -0.05, -0.05, 0.05, 0.05, 0.05], pad_m=0.0, min_points=300)
    assert filtered.points.shape[0] >= 300
