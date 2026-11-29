"""Post-training evaluation for controlled filtered-loss runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import compute_recovery, load_metadata
from .known_motion_oracle import camera_mask, image_metrics, make_scene
from .trajectory_supervision import corrected_time


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    _, class_indices = np.unique(labels_true, return_inverse=True)
    _, cluster_indices = np.unique(labels_pred, return_inverse=True)
    contingency = np.zeros((class_indices.max() + 1, cluster_indices.max() + 1), dtype=np.int64)
    np.add.at(contingency, (class_indices, cluster_indices), 1)

    def pairs(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        return values * (values - 1) / 2.0

    observed = pairs(contingency).sum()
    class_pairs = pairs(contingency.sum(axis=1)).sum()
    cluster_pairs = pairs(contingency.sum(axis=0)).sum()
    total = pairs(len(labels_true))
    if total == 0:
        return 1.0
    expected = class_pairs * cluster_pairs / total
    maximum = 0.5 * (class_pairs + cluster_pairs)
    if maximum == expected:
        return 1.0 if observed == maximum else 0.0
    return float((observed - expected) / (maximum - expected))


def normalized_mutual_information(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    contingency = np.zeros((len(classes), len(clusters)), dtype=np.float64)
    for row, label in enumerate(classes):
        for column, cluster in enumerate(clusters):
            contingency[row, column] = np.sum((labels_true == label) & (labels_pred == cluster))
    probability = contingency / contingency.sum()
    class_probability = probability.sum(axis=1, keepdims=True)
    cluster_probability = probability.sum(axis=0, keepdims=True)
    nonzero = probability > 0
    mutual_information = np.sum(
        probability[nonzero]
        * np.log(probability[nonzero] / (class_probability @ cluster_probability)[nonzero])
    )
    class_entropy = -np.sum(class_probability[class_probability > 0] * np.log(class_probability[class_probability > 0]))
    cluster_entropy = -np.sum(cluster_probability[cluster_probability > 0] * np.log(cluster_probability[cluster_probability > 0]))
    return float(2 * mutual_information / (class_entropy + cluster_entropy + 1e-12))


def boundary_fscore(canonical: np.ndarray, labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    from scipy.spatial import cKDTree

    _, neighbors = cKDTree(canonical).query(canonical, k=10)
    true_boundary = np.any(labels_true[neighbors] != labels_true[:, None], axis=1)
    predicted_boundary = np.any(labels_pred[neighbors] != labels_pred[:, None], axis=1)
    intersection = np.sum(true_boundary & predicted_boundary)
    precision = intersection / max(int(predicted_boundary.sum()), 1)
    recall = intersection / max(int(true_boundary.sum()), 1)
    return float(2 * precision * recall / (precision + recall + 1e-12))


def segmentation_metrics(run: Path, scene: Path) -> dict:
    data = np.load(run / "trajectories.npz")
    labels = np.load(scene / "gt_segmentation.npz")["labels"] == 1
    responsibilities = data["responsibilities"][:, 0]
    predicted = responsibilities >= 0.5
    intersection = np.sum(labels & predicted)
    union = np.sum(labels | predicted)
    from scipy.stats import rankdata
    ranks = rankdata(responsibilities)
    positive_count = int(labels.sum())
    negative_count = int((~labels).sum())
    auc = float(
        (ranks[labels].sum() - positive_count * (positive_count + 1) / 2)
        / max(positive_count * negative_count, 1)
    )
    return {
        "ari": adjusted_rand_index(labels.astype(int), predicted.astype(int)),
        "nmi": normalized_mutual_information(labels.astype(int), predicted.astype(int)),
        "housing_iou": float(intersection / max(union, 1)),
        "boundary_f1": boundary_fscore(data["canonical_xyz"], labels, predicted),
        "responsibility_auc": auc,
        "component_support": int(predicted.sum()),
        "gt_support": int(labels.sum()),
        "responsibility_entropy": float(np.mean(
            -responsibilities * np.log(responsibilities + 1e-12)
            -(1 - responsibilities) * np.log(1 - responsibilities + 1e-12)
        )),
        "segmentation_pass": bool(
            adjusted_rand_index(labels.astype(int), predicted.astype(int)) >= 0.8
            and intersection / max(union, 1) >= 0.7
        ),
    }


def real_motion_metrics(run: Path, scene: Path) -> dict:
    data = np.load(run / "trajectories.npz")
    trajectory = data["traj"]
    times = data["times_physical"]
    responsibilities = data["responsibilities"][:, 0]
    housing = responsibilities >= 0.5
    static = ~housing

    def fit(frequency: float) -> tuple[np.ndarray, np.ndarray]:
        design = np.stack([
            np.ones_like(times),
            np.cos(2 * np.pi * frequency * times),
            np.sin(2 * np.pi * frequency * times),
        ], axis=1)
        coefficients = np.einsum("mtn,tk->mnk", trajectory, np.linalg.pinv(design).T)
        return coefficients[:, :, 1], coefficients[:, :, 2]

    cos, sin = fit(5.690745121784875)
    amplitude = np.linalg.norm(np.hypot(cos, sin), axis=1)
    result = {
        "housing_count": int(housing.sum()),
        "static_count": int(static.sum()),
        "amplitude_quantiles": np.quantile(amplitude, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "responsibility_quantiles": np.quantile(responsibilities, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    }
    if housing.any():
        mean_cos = cos[housing].mean(axis=0)
        mean_sin = sin[housing].mean(axis=0)
        housing_amplitude = float(np.sqrt(np.sum(mean_cos**2 + mean_sin**2)))
        result.update({
            "housing_mean_cos": mean_cos.tolist(),
            "housing_mean_sin": mean_sin.tolist(),
            "housing_phasor_amplitude": housing_amplitude,
            "housing_phase_deg": float(np.degrees(np.arctan2(mean_cos.mean(), mean_sin.mean()))),
        })
        static_amplitude = 0.0
        if static.any():
            static_cos = cos[static].mean(axis=0)
            static_sin = sin[static].mean(axis=0)
            static_amplitude = float(np.sqrt(np.sum(static_cos**2 + static_sin**2)))
        result["static_leakage_ratio"] = static_amplitude / (housing_amplitude + 1e-12)
        target_amplitude = housing_amplitude
        offband = []
        for frequency in (2.5, 8.0):
            off_cos, off_sin = fit(frequency)
            mean_off_cos = off_cos[housing].mean(axis=0)
            mean_off_sin = off_sin[housing].mean(axis=0)
            offband.append(float(np.sqrt(np.sum(mean_off_cos**2 + mean_off_sin**2))))
        result["offband_amplitudes"] = offband
        result["offband_to_target_ratio"] = float(np.mean(offband) / (target_amplitude + 1e-12))
    return result


def evaluate_renders(run: Path, scene: Path, limit: int) -> dict:
    resolved = json.loads((run / "result.json").read_text(encoding="utf-8"))
    scene_model, gaussians, _, pipeline = make_scene(
        Path(resolved["config"]), scene, Path(resolved["model_path"]), int(resolved["load_iteration"])
    )
    from scene.motion_components import FourierComponentTrajectory, MotionComponents

    trajectory = FourierComponentTrajectory(
        base_frequency_hz=5.690745121784875,
        fps=float(resolved["fps"]),
        image_length=int(resolved["frames"]),
        num_harmonics=1,
        learn_frequency=False,
        max_amplitude_m=0.035,
    )
    components = MotionComponents(
        num_components=1, components=[trajectory], ramp_start_iter=0, ramp_end_iter=1, lambda_res_max=0.0
    ).cuda()
    components.load_state_dict(torch.load(run / "motion_components.pth", map_location="cuda", weights_only=True))
    gaussians._motion_component_logits = torch.nn.Parameter(
        torch.load(run / "responsibilities.pth", map_location="cuda", weights_only=True)
    )
    gaussians.motion_components = components

    from gaussian_renderer import render

    background = torch.tensor([1.0, 1.0, 1.0], device="cuda")
    cameras = scene_model.getTrainCameras()
    indices = list(range(len(cameras))) if limit >= len(cameras) else sorted(set(np.linspace(0, len(cameras) - 1, limit, dtype=int).tolist()))
    holdout = set(resolved["holdout_cameras"])
    records = []
    with torch.no_grad():
        for index in indices:
            camera = cameras[index]
            custom_time = corrected_time(camera, float(resolved["fps"]), int(resolved["frames"]))
            package = render(
                camera, gaussians, pipeline, background, stage="fine",
                custom_time=torch.tensor(custom_time, device="cuda"),
                motion_components=components, motion_branch="combined", iteration=None,
            )
            components.is_active = False
            zero = render(
                camera, gaussians, pipeline, background, stage="fine",
                custom_time=torch.tensor(custom_time, device="cuda"),
                motion_components=components, motion_branch="combined", iteration=None,
            )["render"]
            components.is_active = True
            target = camera.original_image.cuda()[:3]
            difference = torch.abs(package["render"] - target)
            zero_difference = torch.abs(zero - target)
            record = {
                "camera": camera.cam_name,
                "frame": int(camera.frame_idx) + 1,
                "held_out": camera.cam_name in holdout,
                "full_l1": float(difference.mean().cpu()),
                "zero_motion_l1": float(zero_difference.mean().cpu()),
                "heldout_improvement_over_zero": float((zero_difference.mean() - difference.mean()).cpu()),
                "full_psnr": float((-10.0 * torch.log10(torch.mean((package["render"] - target) ** 2) + 1e-12).cpu())),
            }
            if (scene / "gt_segmentation.npz").is_file():
                record.update(image_metrics(package["render"], target, camera_mask(scene, camera)))
            records.append(record)
    summary = {
        "mean": {
            key: float(np.mean([record[key] for record in records]))
            for key in ("full_l1", "zero_motion_l1", "heldout_improvement_over_zero", "full_psnr")
        },
        "records": records,
    }
    heldout_records = [record for record in records if record["held_out"]]
    if heldout_records:
        summary["heldout_mean"] = {
            key: float(np.mean([record[key] for record in heldout_records]))
            for key in ("full_l1", "zero_motion_l1", "heldout_improvement_over_zero", "full_psnr")
        }
    (run / "render_eval.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate_run(run: Path, scene: Path, kind: str, render_limit: int) -> dict:
    artifact = run / "trajectories.npz"
    if kind == "synthetic":
        data = np.load(artifact)
        motion, _, scale = load_metadata(scene)
        metrics = compute_recovery(
            data["traj"], data["times_physical"],
            {"housing": np.load(scene / "gt_segmentation.npz")["labels"] == 1, "static": np.load(scene / "gt_segmentation.npz")["labels"] == 0},
            motion, scale,
        )
        metrics["segmentation"] = segmentation_metrics(run, scene)
    else:
        metrics = real_motion_metrics(run, scene)
    render_eval = evaluate_renders(run, scene, render_limit)
    result = {"kind": kind, "motion": metrics, "render_eval_mean": render_eval["mean"]}
    if "heldout_mean" in render_eval:
        result["render_eval_heldout_mean"] = render_eval["heldout_mean"]
    (run / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--kind", choices=["real", "synthetic"], required=True)
    parser.add_argument("--render-limit", type=int, default=40)
    args = parser.parse_args()
    result = evaluate_run(args.run, args.scene, args.kind, args.render_limit)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
