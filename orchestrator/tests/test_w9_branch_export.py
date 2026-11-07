"""CPU regression tests for W9 branch dispatch and diagnostic trajectory export."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CORE_DIR = REPO_ROOT / "core"
for directory in (REPO_ROOT, CORE_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

if "simple_knn" not in sys.modules:
    knn = types.ModuleType("simple_knn")
    knn_c = types.ModuleType("simple_knn._C")
    knn_c.distCUDA2 = lambda *args, **kwargs: None
    knn._C = knn_c
    sys.modules["simple_knn"] = knn
    sys.modules["simple_knn._C"] = knn_c
from scene.deformation_dispatch import dispatch_deformation
from scripts import export_w9_branch_trajectories as w9


class MockHexPlane:
    def __init__(self):
        self.calls = 0

    def __call__(self, means3D, scales, rotations, opacity, shs, time):
        self.calls += 1
        return (
            means3D + torch.tensor([0.10, 0.20, 0.30]),
            scales + 1.0,
            rotations + 2.0,
            opacity + 3.0,
            shs + 4.0,
        )


class MockComponents:
    is_active = True

    def __init__(self):
        self.calls = []

    def apply_deformation(self, **kwargs):
        self.calls.append(kwargs)
        return (
            kwargs["means3D_hex"] + torch.tensor([-0.02, 0.04, 0.06]),
            kwargs["rotations_hex"] + 0.25,
        )


class MockModel:
    def __init__(self, *, components=True):
        self.xyz = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 0.5, 4.0]])
        self.scales = torch.ones(2, 3)
        self.rotations = torch.zeros(2, 4)
        self.opacity = torch.zeros(2, 1)
        self.shs = torch.zeros(2, 1, 3)
        self.time = torch.tensor([[0.25], [0.25]])
        self._deformation = MockHexPlane()
        self.motion_components = MockComponents() if components else None
        self.fourier_head = None

    def dispatch(self, **kwargs):
        return dispatch_deformation(
            pc=self,
            means3D=self.xyz,
            scales=self.scales,
            rotations=self.rotations,
            opacity=self.opacity,
            shs=self.shs,
            time=self.time,
            stage=kwargs.pop("stage", "fine"),
            **kwargs,
        )


def _legacy_combined(model: MockModel):
    means_hex, scales_hex, rotations_hex, opacity_hex, shs_hex = model._deformation(
        model.xyz, model.scales, model.rotations, model.opacity, model.shs, model.time
    )
    means_final = means_hex
    rotations_final = rotations_hex
    active_mc = model.motion_components
    if active_mc is not None and getattr(active_mc, "is_active", True):
        means_final, rotations_final = active_mc.apply_deformation(
            pc=model,
            means3D_canon=model.xyz,
            means3D_hex=means_hex,
            rotations_hex=rotations_hex,
            time=model.time,
            iteration=None,
        )
    return means_final, scales_hex, rotations_final, opacity_hex, shs_hex


def test_default_combined_dispatch_is_exact_legacy_parity():
    model = MockModel()
    expected = _legacy_combined(model)
    actual = model.dispatch()
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)


def test_all_branch_decomposition_and_residuals_are_exact():
    model = MockModel()
    canonical = model.dispatch(motion_branch="canonical", return_residual=True)
    hexplane = model.dispatch(motion_branch="hexplane_only", return_residual=True)
    component = model.dispatch(motion_branch="component_only", return_residual=True)
    combined = model.dispatch(motion_branch="combined", return_residual=True)

    torch.testing.assert_close(canonical[0], model.xyz, rtol=0, atol=0)
    torch.testing.assert_close(canonical[5], torch.zeros_like(model.xyz), rtol=0, atol=0)
    torch.testing.assert_close(hexplane[0], model.xyz + torch.tensor([0.10, 0.20, 0.30]))
    torch.testing.assert_close(hexplane[1], model.scales + 1.0)
    torch.testing.assert_close(component[0], model.xyz + torch.tensor([-0.02, 0.04, 0.06]))
    torch.testing.assert_close(component[1], model.scales, rtol=0, atol=0)
    torch.testing.assert_close(combined[0], hexplane[0] + component[0] - canonical[0])
    torch.testing.assert_close(combined[1], hexplane[1])
    torch.testing.assert_close(combined[2], component[2] + 2.0)
    torch.testing.assert_close(hexplane[5], combined[5])
    torch.testing.assert_close(component[5], torch.zeros_like(model.xyz), rtol=0, atol=0)

    component_call = model.motion_components.calls[0]
    torch.testing.assert_close(component_call["means3D_hex"], model.xyz, rtol=0, atol=0)
    torch.testing.assert_close(component_call["rotations_hex"], model.rotations, rtol=0, atol=0)


def test_hexplane_skips_components_and_component_only_skips_hexplane():
    model = MockModel()
    model.dispatch(motion_branch="hexplane_only")
    assert model._deformation.calls == 1
    assert len(model.motion_components.calls) == 0

    model.dispatch(motion_branch="component_only")
    assert model._deformation.calls == 1
    assert len(model.motion_components.calls) == 1


def test_no_components_is_noop_and_invalid_branches_or_coarse_ablation_fail():
    model = MockModel(components=False)
    canonical = model.dispatch(motion_branch="canonical")
    hexplane = model.dispatch(motion_branch="hexplane_only")
    component = model.dispatch(motion_branch="component_only")
    combined = model.dispatch(motion_branch="combined")
    for actual, expected in ((component, canonical), (combined, hexplane)):
        for actual_tensor, expected_tensor in zip(actual, expected):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)
    with pytest.raises(ValueError, match="Unknown motion branch"):
        model.dispatch(motion_branch="not-a-branch")
    with pytest.raises(ValueError, match="requires the fine stage"):
        model.dispatch(stage="coarse", motion_branch="hexplane_only")
    with pytest.raises(ValueError, match="requires the fine stage"):
        model.dispatch(stage="coarse", motion_branch="component_only")


def _write_binary_ply(path: Path, xyz: np.ndarray) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    ).encode("ascii")
    path.write_bytes(header + np.asarray(xyz, dtype="<f4").tobytes())


def test_checkpoint_scoped_ids_are_deterministic_unique_and_scoped(tmp_path: Path):
    ply = tmp_path / "point_cloud.ply"
    xyz = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    _write_binary_ply(ply, xyz)
    first = w9.checkpoint_scoped_gaussian_ids(ply, expected_count=3)
    second = w9.checkpoint_scoped_gaussian_ids(ply, expected_count=3)
    np.testing.assert_array_equal(first, second)
    assert len(set(first.tolist())) == 3
    assert all(value.startswith("w9ckpt-") for value in first)

    copy = tmp_path / "copy.ply"
    copy.write_bytes(ply.read_bytes())
    np.testing.assert_array_equal(first, w9.checkpoint_scoped_gaussian_ids(copy))
    _write_binary_ply(ply, xyz + np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    changed = w9.checkpoint_scoped_gaussian_ids(ply)
    assert all(left != right for left, right in zip(first, changed))
    with pytest.raises(ValueError, match="does not match loaded Gaussian population"):
        w9.checkpoint_scoped_gaussian_ids(ply, expected_count=4)


def test_physical_time_defaults_to_capture_frames_and_rejects_undersampling(tmp_path: Path):
    offsets = tmp_path / "offsets.json"
    offsets.write_text(json.dumps({"fps": 20.0, "frame_count": 10}), encoding="utf-8")
    timing = w9.resolve_capture_timing(offsets)
    assert timing.n_times == 10
    assert timing.duration_s == pytest.approx(0.5)
    np.testing.assert_allclose(timing.times, np.arange(10) / 10)
    np.testing.assert_allclose(timing.physical_times_s, np.arange(10) / 20)
    assert timing.offsets_sha256 == w9.sha256_file(offsets)
    with pytest.raises(ValueError, match="rejects undersampling"):
        w9.resolve_capture_timing(offsets, n_times=9)


def test_physical_time_accepts_explicit_clock_and_rejects_missing_clock(tmp_path: Path):
    timing = w9.resolve_capture_timing(None, fps=25.0, frame_count=5)
    np.testing.assert_allclose(timing.physical_times_s, np.arange(5) / 25)
    assert timing.offsets_path == ""
    with pytest.raises(FileNotFoundError):
        w9.resolve_capture_timing(tmp_path / "missing.json")
    empty_offsets = tmp_path / "empty.json"
    empty_offsets.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="requires offsets.json or explicit"):
        w9.resolve_capture_timing(empty_offsets)


def _synthetic_export_inputs():
    canonical = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32)
    hexplane = np.repeat((canonical + 0.1)[:, None, :], 3, axis=1)
    component = np.repeat((canonical + 0.2)[:, None, :], 3, axis=1)
    combined = np.repeat((canonical + 0.3)[:, None, :], 3, axis=1)
    return {
        "canonical_xyz": canonical,
        "traj_hexplane_only": hexplane,
        "traj_component_only": component,
        "traj_combined": combined,
        "gaussian_ids": np.array(["w9ckpt-a", "w9ckpt-b"]),
        "times": np.array([0.0, 0.5, 0.75]),
        "physical_times_s": np.array([0.0, 0.25, 0.375]),
        "metadata": {
            "capture_fps": 4.0,
            "capture_frame_count": 2,
            "capture_duration_s": 0.5,
            "point_cloud_sha256": "abc",
        },
    }


def test_npz_schema_is_non_pickle_and_preserves_unknown_provenance(tmp_path: Path):
    output = tmp_path / "branch_trajectories.npz"
    inputs = _synthetic_export_inputs()
    w9.write_branch_export(
        output,
        **inputs,
        opacity=np.array([0.2, 0.8], dtype=np.float32),
        scale=np.ones((2, 3), dtype=np.float32),
        responsibilities=np.array([[0.25], [0.75]], dtype=np.float32),
        null_responsibility=np.array([[0.75], [0.25]], dtype=np.float32),
    )
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["traj"], inputs["traj_combined"])
        assert set(("traj_hexplane_only", "traj_component_only", "canonical_xyz")).issubset(data.files)
        np.testing.assert_array_equal(data["parent_ids"], ["", ""])
        np.testing.assert_array_equal(data["creation_iteration"], [-1, -1])
        np.testing.assert_array_equal(data["existed_before_component_init"], [-1, -1])
        np.testing.assert_allclose(data["responsibilities"], [[0.25], [0.75]])
        np.testing.assert_allclose(data["null_responsibility"], [[0.75], [0.25]])
        assert str(data["stable_id_status"]) == "checkpoint_scoped_not_persistent_training_id"
        assert str(data["parent_provenance_status"]) == "unrecoverable_from_historical_checkpoint"
        assert str(data["time_base"]) == "normalized_capture_duration"
        assert bool(data["branch_identity_verified"]) is True
        assert float(data["branch_decomposition_max_abs_error"]) <= w9.BRANCH_DECOMPOSITION_ATOL
        assert all(data[key].dtype.hasobject is False for key in data.files)


def test_writer_verifies_identity_and_protects_existing_or_baseline_outputs(tmp_path: Path):
    inputs = _synthetic_export_inputs()
    inputs["traj_combined"] = inputs["traj_combined"] + 0.01
    with pytest.raises(ValueError, match="identity failed"):
        w9.write_branch_export(tmp_path / "bad.npz", **inputs)

    inputs = _synthetic_export_inputs()
    with pytest.raises(ValueError, match="refuses to overwrite baseline"):
        w9.write_branch_export(tmp_path / "trajectories.npz", **inputs)
    output = tmp_path / "branch_trajectories.npz"
    w9.write_branch_export(output, **inputs)
    with pytest.raises(FileExistsError, match="pass --overwrite explicitly"):
        w9.write_branch_export(output, **inputs)
    w9.write_branch_export(output, **inputs, overwrite=True)


def test_writer_rejects_duplicate_ids_and_incompatible_optional_populations(tmp_path: Path):
    inputs = _synthetic_export_inputs()
    inputs["gaussian_ids"] = np.array(["duplicate", "duplicate"])
    with pytest.raises(ValueError, match="must be unique"):
        w9.write_branch_export(tmp_path / "duplicates.npz", **inputs)
    inputs = _synthetic_export_inputs()
    with pytest.raises(ValueError, match="does not match"):
        w9.write_branch_export(tmp_path / "opacity.npz", **inputs, opacity=np.ones(3))
    with pytest.raises(ValueError, match="exported together"):
        w9.write_branch_export(
            tmp_path / "responsibilities.npz",
            **inputs,
            responsibilities=np.ones((2, 1)),
        )


def test_w8_ingests_real_branch_arrays_and_suspect_attributes(tmp_path: Path):
    from scripts import eval_w8_frozen as w8

    output = tmp_path / "branch_trajectories.npz"
    inputs = _synthetic_export_inputs()
    w9.write_branch_export(
        output,
        **inputs,
        opacity=np.array([0.2, 0.8], dtype=np.float32),
        scale=np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32),
        responsibilities=np.array([[0.25], [0.75]], dtype=np.float32),
        null_responsibility=np.array([[0.75], [0.25]], dtype=np.float32),
    )
    artifact, evaluation = w8.evaluate_trajectory_artifact(
        output,
        repo_root=tmp_path,
        legacy={"trajectory_3d": {"p50_amp": 999.0}},
        capture_n_frames=2,
        capture_fps=4.0,
        f0_hz=1.0,
    )
    assert artifact["status"] == "READABLE", evaluation.get("reason")
    assert artifact["branch_identity_verified"] is True
    assert evaluation["status"] == "EVALUATED"
    full_branches = {
        record["branch"]: record
        for record in evaluation["branches"]
        if record["population"]["label"] == "full"
    }
    assert set(full_branches) == {"canonical", "combined", "hexplane_only", "component_only"}
    assert full_branches["hexplane_only"]["status"] == "EVALUATED"
    assert full_branches["component_only"]["status"] == "EVALUATED"
    assert evaluation["matched_identity_comparisons"]["status"] == "INCONCLUSIVE"
    assert evaluation["legacy_reconciliation"]["stored_trajectory_metrics_present"] is False
    suspect = next(item for item in evaluation["suspect_trajectories"] if item["array_index"] == 0)
    assert suspect["scale"] == pytest.approx([0.1, 0.2, 0.3])
    assert suspect["responsibilities"] == pytest.approx([0.25])
    assert suspect["null_responsibility"] == pytest.approx(0.75)
    assert suspect["parent_id"] is None
    assert suspect["creation_iteration"] is None
    assert suspect["existed_before_component_init"] is None
    assert "parent_id" in suspect["missing_provenance"]
    assert "scale" not in suspect["missing_provenance"]


def test_w8_rejects_branch_export_with_mismatched_capture_clock(tmp_path: Path):
    from scripts import eval_w8_frozen as w8

    output = tmp_path / "branch_trajectories.npz"
    inputs = _synthetic_export_inputs()
    inputs["metadata"]["capture_frame_count"] = 3
    w9.write_branch_export(output, **inputs)
    artifact, evaluation = w8.evaluate_trajectory_artifact(
        output,
        repo_root=tmp_path,
        legacy=None,
        capture_n_frames=2,
        capture_fps=4.0,
        f0_hz=1.0,
    )
    assert artifact["status"] == "UNREADABLE"
    assert evaluation["status"] == "INCONCLUSIVE"
    assert "capture clock does not match" in evaluation["reason"]
