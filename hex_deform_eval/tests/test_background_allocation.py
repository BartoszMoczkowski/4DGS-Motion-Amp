import numpy as np
import torch

from hex_deform_eval.background_allocation import (
    project_points,
    projected_roi_votes,
    regional_metrics,
    training_wall_time,
)


def test_project_points_uses_perspective_depth_and_image_bounds():
    xyz = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 0.0, -1.0]])

    projection = np.eye(4)
    projection[2] = [0.0, 0.0, 0.0, 1.0]
    projection[3] = [0.0, 0.0, 0.0, 0.0]
    projected = project_points(xyz, projection, (100, 200))

    assert np.allclose(projected["uv"][0], [100, 50])
    assert np.allclose(projected["uv"][1], [200, 50])
    assert projected["visible"].tolist() == [True, False, False]


def test_projected_roi_votes_use_native_mask_coordinates(tmp_path):
    roi = np.zeros((100, 200), dtype=np.uint8)
    roi[:, :100] = 1
    np.save(tmp_path / "cam01.npy", roi)
    camera = type("Camera", (), {"cam_name": "cam01", "full_proj_transform": torch.eye(4)})()
    xyz = np.asarray([[-0.5, 0.0, 1.0], [0.5, 0.0, 1.0]])

    result = projected_roi_votes(xyz, [(camera, tmp_path / "cam01.npy")], tmp_path)

    assert result["votes"].tolist() == [1, 0]
    assert result["visibility"].tolist() == [1, 1]
    assert result["records"][0]["roi_gaussians"] == 1
    assert result["records"][0]["background_gaussians"] == 1


def test_regional_metrics_separate_foreground_and_background():
    target = torch.zeros(3, 16, 16)
    render = target.clone()
    roi = np.zeros((16, 16), dtype=bool)
    roi[4:12, 4:12] = True
    render[:, roi] = 0.25
    render[:, ~roi] = 0.5

    result = regional_metrics(render, target, roi)

    assert np.isclose(result["roi_l1"], 0.25)
    assert np.isclose(result["background_l1"], 0.5)
    assert np.isclose(result["full_l1"], (0.25 * 64 + 0.5 * 192) / 256)
    assert np.isfinite(result["full_psnr"])
    assert -1 <= result["full_ssim"] <= 1


def test_training_wall_time_reads_progress_log(tmp_path):
    model = tmp_path / "model" / "train_out"
    model.mkdir(parents=True)
    (model.parent / "train.log").write_text("Training progress: 15000/15000 [34:04<00:00, 7.34it/s]")

    assert training_wall_time(model) == 2044.0
