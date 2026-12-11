"""CPU sandbox tests for versioned background assets, pure COLMAP calibration check, and `amp bg` CLI."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pipeline.artifacts import bg_assets


def _write_dummy_ply(path: Path, n_vertices: int = 12) -> None:
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n_vertices}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    body = "".join(f"{i * 0.1} 0.0 0.0\n" for i in range(n_vertices))
    path.write_text(header + body, encoding="ascii")


def _write_colmap_sparse(
    sparse_dir: Path,
    cam_tvec: tuple[float, float, float] = (0.0, 0.0, 2.0),
    cam_qvec: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    focal: float = 800.0,
    include_cam02: bool = True,
) -> None:
    sparse_dir.mkdir(parents=True, exist_ok=True)
    # cameras.bin: 1 PINHOLE camera (model_id=1, 4 params)
    with open(sparse_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 1, 640, 480))
        f.write(struct.pack("<4d", focal, focal, 320.0, 240.0))

    # images.bin: 1 or 2 images
    imgs = [("cam01.png", 1, cam_qvec, cam_tvec)]
    if include_cam02:
        imgs.append(("cam02.png", 2, (1.0, 0.0, 0.0, 0.0), (1.0, 0.0, 2.0)))
    with open(sparse_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for name, img_id, q, t in imgs:
            f.write(struct.pack("<idddddddi", img_id, q[0], q[1], q[2], q[3], t[0], t[1], t[2], 1))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))


def test_validate_bg_id():
    assert bg_assets.validate_bg_id("8_12_background") == "8_12_background"
    assert bg_assets.validate_bg_id("lab-rig.v2") == "lab-rig.v2"
    for bad in ("", "../escape", "a/b", "a\\b", "-leading", "has space", "a..b"):
        with pytest.raises(ValueError):
            bg_assets.validate_bg_id(bad)


def test_package_list_and_tamper_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PIPELINE_BACKGROUNDS_ROOT", str(tmp_path / "backgrounds"))
    src_scene = tmp_path / "scene_bg"
    _write_colmap_sparse(src_scene / "sparse_")
    trained_ply = tmp_path / "point_cloud.ply"
    _write_dummy_ply(trained_ply, n_vertices=25)

    manifest = bg_assets.package_background_asset(
        bg_id="8_12_background",
        trained_ply=trained_ply,
        source_scene_dir=src_scene,
        roi_bbox=[-0.2, -0.2, -0.2, 0.2, 0.2, 0.2],
    )
    assert manifest["bg_id"] == "8_12_background"
    assert manifest["n_gaussians"] == 25
    assert manifest["sparse_sha256"] is not None

    # Immutability: refuse overwrite without force=True
    with pytest.raises(FileExistsError):
        bg_assets.package_background_asset("8_12_background", trained_ply)

    listed = bg_assets.list_background_assets()
    assert [a["bg_id"] for a in listed] == ["8_12_background"]

    integrity = bg_assets.verify_background_integrity("8_12_background")
    assert integrity["ply_ok"] is True
    assert integrity["sparse_ok"] is True

    # Tamper with background.ply and confirm integrity check fails
    bg_ply = tmp_path / "backgrounds" / "8_12_background" / "background.ply"
    bg_ply.write_text(bg_ply.read_text(encoding="ascii") + "# tampered\n", encoding="ascii")
    with pytest.raises(ValueError, match="PLY integrity failed"):
        bg_assets.verify_background_integrity("8_12_background")


def test_compare_colmap_sparse_pure(tmp_path: Path):
    bg_sparse = tmp_path / "bg_sparse"
    dyn_exact = tmp_path / "dyn_exact"
    dyn_shifted = tmp_path / "dyn_shifted"

    _write_colmap_sparse(bg_sparse, cam_tvec=(0.0, 0.0, 2.0))
    _write_colmap_sparse(dyn_exact, cam_tvec=(0.0, 0.0, 2.0))
    # Shift cam01 by 5 mm along X and rotate 1.0 deg around Z
    half = math.radians(1.0) * 0.5
    q_rot = (math.cos(half), 0.0, 0.0, math.sin(half))
    _write_colmap_sparse(dyn_shifted, cam_tvec=(0.005, 0.0, 2.0), cam_qvec=q_rot, include_cam02=False)

    res_exact = bg_assets.compare_colmap_sparse_pure(bg_sparse, dyn_exact)
    assert res_exact["calibration_exact_match"] is True
    assert res_exact["max_translation_mm"] < 1e-3
    assert res_exact["max_rotation_deg"] < 1e-3

    res_shift = bg_assets.compare_colmap_sparse_pure(bg_sparse, dyn_shifted)
    assert res_shift["calibration_exact_match"] is False
    assert abs(res_shift["max_translation_mm"] - 5.0) < 0.2
    assert abs(res_shift["max_rotation_deg"] - 1.0) < 0.05
    assert res_shift["missing_in_dynamic"] == ["cam02.png"]


def test_amp_bg_cli_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PIPELINE_BACKGROUNDS_ROOT", str(tmp_path / "backgrounds"))
    src_scene = tmp_path / "8_12_background"
    dyn_scene = tmp_path / "8_12_run01"
    _write_colmap_sparse(src_scene / "sparse_")
    _write_colmap_sparse(dyn_scene / "sparse_")
    trained_ply = tmp_path / "bg.ply"
    _write_dummy_ply(trained_ply, n_vertices=10)
    bg_assets.package_background_asset("8_12_background", trained_ply, source_scene_dir=src_scene)

    from amp.cli import app as root_app

    runner = CliRunner()
    res_list = runner.invoke(root_app, ["bg", "list"])
    assert res_list.exit_code == 0, res_list.output
    assert "8_12_background" in res_list.output

    res_inspect = runner.invoke(root_app, ["bg", "inspect", "8_12_background"])
    assert res_inspect.exit_code == 0, res_inspect.output
    payload = json.loads(res_inspect.output)
    assert payload["bg_id"] == "8_12_background"
    assert payload["_integrity"]["ply_ok"] is True

    res_verify = runner.invoke(root_app, ["bg", "verify", "8_12_background", str(dyn_scene)])
    assert res_verify.exit_code == 0, res_verify.output
    v_payload = json.loads(res_verify.output)
    assert v_payload["passed"] is True
    assert v_payload["calibration"]["calibration_exact_match"] is True

    res_dry = runner.invoke(
        root_app,
        ["bg", "build", str(src_scene), "--id", "8_12_bg_v2", "--roi-bbox", "-1 -1 -1 1 1 1", "--dry-run"],
    )
    assert res_dry.exit_code == 0, res_dry.output
    d_payload = json.loads(res_dry.output)
    assert d_payload["overrides"]["optim"]["iterations"] == 0
    assert d_payload["roi_bbox"] == [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
