"""CPU regression tests for W9 branch-comparison rendering helpers."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import render_w9_branch_comparisons as w9r


class _View:
    def __init__(self, cam_name, frame_idx):
        self.cam_name = cam_name
        self.frame_idx = frame_idx


def test_excursion_is_zero_for_static_gaussians():
    traj = np.zeros((4, 7, 3), dtype=np.float64)
    traj += np.array([1.0, 2.0, 3.0])
    assert np.allclose(w9r.compute_mean_anchored_excursion_mm(traj), 0.0)


def test_excursion_matches_known_sine_amplitude():
    t = np.linspace(0.0, 1.0, 9, endpoint=False)
    amp_m = 0.002  # 2 mm on x
    traj = np.zeros((1, t.shape[0], 3), dtype=np.float64)
    traj[0, :, 0] = amp_m * np.sin(2 * np.pi * t)
    excursion = w9r.compute_mean_anchored_excursion_mm(traj)
    # max |x - mean| for a sampled sine reaches the amplitude within sampling error
    assert excursion[0] == pytest.approx(amp_m * 1000.0, abs=0.35)


def test_select_diagnostic_indices_variants():
    opacity = np.array([0.05, 0.2, 0.9, 0.01])
    excursion = np.array([10.0, 40.0, 20.0, 5.0])
    keep = w9r.select_diagnostic_indices(opacity, excursion, filter_name="none")
    assert keep.all() and keep.shape == (4,)
    keep = w9r.select_diagnostic_indices(
        opacity, excursion, filter_name="opacity", opacity_min=0.1
    )
    assert keep.tolist() == [False, True, True, False]
    keep = w9r.select_diagnostic_indices(
        opacity, excursion, filter_name="excursion", excursion_max_mm=33.37
    )
    assert keep.tolist() == [True, False, True, True]
    with pytest.raises(ValueError):
        w9r.select_diagnostic_indices(opacity, excursion, filter_name="bogus")
    with pytest.raises(ValueError):
        w9r.select_diagnostic_indices(opacity, excursion[:-1], filter_name="none")


def test_group_indices_sorts_without_materializing_views():
    names = ["cam02", "cam01", "cam01", "cam02"]
    frames = [3, 2, 1, 1]
    grouped = w9r.group_indices(names, frames)
    assert list(grouped) == ["cam01", "cam02"]
    assert grouped["cam01"] == [2, 1]
    assert grouped["cam02"] == [3, 0]
    with pytest.raises(ValueError):
        w9r.group_indices(names, frames[:-1])


def test_group_camera_views_sorts_by_frame_idx():
    views = [
        _View("cam02", 3),
        _View("cam01", 2),
        _View("cam01", 1),
        _View("cam02", 1),
    ]
    grouped = w9r.group_camera_views(views)
    assert list(grouped) == ["cam01", "cam02"]
    assert [v.frame_idx for _, v in grouped["cam01"]] == [1, 2]
    assert [v.frame_idx for _, v in grouped["cam02"]] == [1, 3]
    assert [i for i, _ in grouped["cam01"]] == [2, 1]


def test_group_camera_views_rejects_missing_names():
    with pytest.raises(ValueError):
        w9r.group_camera_views([_View(None, 0)])


def test_plan_variants_default_is_four_branches_plus_two_filters():
    plan = w9r.plan_variants(list(w9r.BRANCHES), ["opacity", "excursion"])
    assert [name for name, _, _ in plan] == [
        "canonical",
        "hexplane_only",
        "component_only",
        "combined",
        "combined__drop_opacity",
        "combined__drop_excursion",
    ]
    assert all(branch == "combined" for _, branch, _ in plan[4:])
    assert w9r.plan_variants(["canonical"], ["none"]) == [("canonical", "canonical", "none")]
    with pytest.raises(ValueError):
        w9r.plan_variants(["bogus"], ["none"])
    with pytest.raises(ValueError):
        w9r.plan_variants(["combined"], ["bogus"])


def test_build_manifest_records_schema_and_provenance():
    manifest = w9r.build_manifest(
        run_id="run-1",
        git_revision="abc123",
        model_path="/tmp/train_out",
        checkpoint_iteration=30000,
        hashes={"point_cloud": "deadbeef"},
        variants=[("canonical", "canonical", "none")],
        cameras={"cam01": 261},
        fps=20.004025315610498,
        frame_count=261,
        time_base="normalized_capture_duration",
        filter_thresholds={"opacity_min": 0.1, "excursion_max_mm": 33.37},
        branch_export_path="/tmp/branch_trajectories.npz",
        notes="diagnostic",
    )
    assert manifest["schema_version"] == w9r.SCHEMA_VERSION
    assert manifest["diagnostic_only"] is True
    assert manifest["artifact_sha256"]["point_cloud"] == "deadbeef"
    assert manifest["variants"][0]["branch"] == "canonical"
    assert manifest["cameras"]["cam01"] == 261
    assert manifest["fps"] == pytest.approx(20.004025315610498)


def test_gaussian_renderer_render_exposes_motion_branch_default_combined():
    source = (REPO_ROOT / "core" / "gaussian_renderer" / "__init__.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    render_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "render"
    )
    args = render_fn.args
    names = [a.arg for a in list(args.args) + list(args.kwonlyargs)]
    assert "motion_branch" in names
    default_index = names.index("motion_branch") - (len(args.args) - len(args.defaults))
    default = args.defaults[default_index]
    assert isinstance(default, ast.Constant) and default.value == "combined"

    dispatch_call = next(
        node
        for node in ast.walk(render_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dispatch_deformation"
    )
    kwarg_names = [kw.arg for kw in dispatch_call.keywords]
    assert "motion_branch" in kwarg_names
