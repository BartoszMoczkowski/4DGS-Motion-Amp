"""Uniform post-training evaluator for the 8_12 background-reuse ablation study.

Runs inside the `cuda` container (PYTHONPATH=/workspace/core) so it can load each
arm's checkpoint via `Scene(..., load_iteration=...)` (automatically re-hydrating
`StaticBackgroundBranch` + `AppearanceAdapter` for Arms C/D) and measure:
  - Full-image PSNR / SSIM / L1
  - Static-region PSNR / L1 (outside projected 3D turbine ROI bbox)
  - Dynamic / Turbine ROI-region PSNR / L1 (inside projected 3D turbine ROI bbox)
  - Wall-clock time-to-quality curve from `training_curves.json`
  - Model size (per-run PLY bytes), FG/BG point counts, peak VRAM, and BG drift
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from arguments import ModelHiddenParams, ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from scene.background_branch import project_roi_bbox_to_static_mask
from utils.loss_utils import ssim


def _load_cfg_namespace(model_path: Path) -> SimpleNamespace:
    cfg_path = model_path / "cfg_args"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing cfg_args in {model_path}")
    from argparse import Namespace  # noqa: F401 - needed for eval(cfg_args)

    ns = eval(cfg_path.read_text(encoding="utf-8"))
    return ns


def evaluate_run(
    run_dir: Path,
    roi_bbox: list[float],
    roi_pad_m: float = 0.25,
    max_views: int = 30,
) -> dict[str, Any]:
    model_path = run_dir / "train_out"
    cfg_ns = _load_cfg_namespace(model_path)

    # Merge bridge config if present
    cfg_file = getattr(cfg_ns, "configs", "")
    if cfg_file and os.path.isfile(cfg_file):
        import mmengine
        from utils.params_utils import merge_hparams

        cfg_ns = merge_hparams(cfg_ns, mmengine.Config.fromfile(cfg_file))

    parser = argparse.ArgumentParser()
    mp = ModelParams(parser, sentinel=True)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)

    dataset = mp.extract(cfg_ns)
    dataset.model_path = str(model_path)
    pipe = pp.extract(cfg_ns)
    hyper = hp.extract(cfg_ns)

    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    bg_color = torch.tensor(
        [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0],
        dtype=torch.float32,
        device="cuda",
    )

    test_cams = scene.getTestCameras()
    n_total = len(test_cams)
    step = max(1, n_total // max_views)
    indices = list(range(0, n_total, step))[:max_views]

    full_psnrs, full_ssims, full_l1s = [], [], []
    static_psnrs, static_l1s = [], []
    roi_psnrs, roi_l1s = [], []

    with torch.no_grad():
        for idx in indices:
            view = test_cams[idx]
            pkg = render(
                view,
                gaussians,
                pipe,
                bg_color,
                stage="fine",
                cam_type=scene.dataset_type,
            )
            pred = torch.clamp(pkg["render"], 0.0, 1.0)
            gt = torch.clamp(view.original_image[:3].cuda(), 0.0, 1.0)

            diff = pred - gt
            mse_full = float((diff * diff).mean().item())
            l1_full = float(diff.abs().mean().item())
            psnr_full = -10.0 * math.log10(max(mse_full, 1e-10))
            ssim_full = float(ssim(pred.unsqueeze(0), gt.unsqueeze(0)).item())

            full_psnrs.append(psnr_full)
            full_ssims.append(ssim_full)
            full_l1s.append(l1_full)

            static_m = project_roi_bbox_to_static_mask(
                view, roi_bbox=roi_bbox, pad_m=roi_pad_m, device=pred.device
            )
            roi_m = 1.0 - static_m

            s_den = float(static_m.sum().item()) * 3.0
            if s_den > 10.0:
                s_mse = float(((diff * diff) * static_m).sum().item()) / s_den
                s_l1 = float((diff.abs() * static_m).sum().item()) / s_den
                static_psnrs.append(-10.0 * math.log10(max(s_mse, 1e-10)))
                static_l1s.append(s_l1)

            r_den = float(roi_m.sum().item()) * 3.0
            if r_den > 10.0:
                r_mse = float(((diff * diff) * roi_m).sum().item()) / r_den
                r_l1 = float((diff.abs() * roi_m).sum().item()) / r_den
                roi_psnrs.append(-10.0 * math.log10(max(r_mse, 1e-10)))
                roi_l1s.append(r_l1)

    # Harvest timing, summary, and checkpoint sizes
    curves_path = model_path / "training_curves.json"
    curves = []
    if curves_path.is_file():
        curves = json.loads(curves_path.read_text(encoding="utf-8")).get("curves", [])

    test_curve = [
        {
            "stage": c.get("stage"),
            "iteration": c.get("iteration"),
            "test_psnr": round(float(c["test_psnr"]), 3),
            "train_psnr": round(float(c.get("train_psnr", 0.0)), 3),
            "points": c.get("points"),
        }
        for c in curves
        if "test_psnr" in c
    ]

    reuse_summary = {}
    summary_path = model_path / "bg_reuse_summary.json"
    if summary_path.is_file():
        reuse_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    manifest_path = run_dir / "manifest.json"
    stage_duration_s = None
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        st = m.get("stages", {}).get("train.default", {})
        stage_duration_s = st.get("duration_s")
        if stage_duration_s is None and st.get("started_at") and st.get("finished_at"):
            import datetime as _dt
            t0 = _dt.datetime.fromisoformat(st["started_at"].replace("Z", "+00:00"))
            t1 = _dt.datetime.fromisoformat(st["finished_at"].replace("Z", "+00:00"))
            stage_duration_s = (t1 - t0).total_seconds()

    ply_path = model_path / "point_cloud" / f"iteration_{scene.loaded_iter}" / "point_cloud.ply"
    ply_mb = round(ply_path.stat().st_size / (1024 * 1024), 3) if ply_path.is_file() else None

    bg_branch = getattr(gaussians, "background_branch", None)
    return {
        "run_id": run_dir.name,
        "loaded_iter": int(scene.loaded_iter),
        "views_evaluated": len(indices),
        "full_psnr": round(float(np.mean(full_psnrs)), 3),
        "full_ssim": round(float(np.mean(full_ssims)), 4),
        "full_l1": round(float(np.mean(full_l1s)), 5),
        "static_psnr": round(float(np.mean(static_psnrs)), 3) if static_psnrs else None,
        "static_l1": round(float(np.mean(static_l1s)), 5) if static_l1s else None,
        "roi_psnr": round(float(np.mean(roi_psnrs)), 3) if roi_psnrs else None,
        "roi_l1": round(float(np.mean(roi_l1s)), 5) if roi_l1s else None,
        "n_bg_points": bg_branch.num_points if bg_branch is not None else 0,
        "n_fg_points": int(gaussians.get_xyz.shape[0]),
        "per_run_ply_mb": ply_mb,
        "stage_duration_s": round(float(stage_duration_s), 1) if stage_duration_s is not None else None,
        "bg_param_drift_l2": reuse_summary.get("bg_param_drift_l2"),
        "peak_vram_mb": reuse_summary.get("peak_vram_mb"),
        "trainable_params": reuse_summary.get("trainable_params"),
        "test_curve": test_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True, help="Run directories under /workspace/runs/")
    parser.add_argument(
        "--roi-bbox",
        nargs=6,
        type=float,
        default=[-1.597, 1.65, 0.939, 1.478, 4.186, 3.192],
    )
    parser.add_argument("--roi-pad", type=float, default=0.25)
    parser.add_argument("--out", type=str, default="/workspace/runs/8_12_ablation_eval.json")
    args = parser.parse_args()

    results = []
    for r in args.runs:
        print(f"[eval] Evaluating {r} ...", flush=True)
        res = evaluate_run(Path(r), roi_bbox=args.roi_bbox, roi_pad_m=args.roi_pad)
        results.append(res)
        print(
            f"  -> {res['run_id']}: full={res['full_psnr']} dB (SSIM {res['full_ssim']}), "
            f"static={res['static_psnr']} dB, roi={res['roi_psnr']} dB, "
            f"ply={res['per_run_ply_mb']} MB, time={res['stage_duration_s']}s",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"[eval] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
