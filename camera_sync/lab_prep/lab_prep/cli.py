"""`amp prep` CLI — reusable multi-camera lab capture auditing & cleaning.

Lazy-import rule: typer + stdlib only at module scope; numpy/cv2/scipy live
inside command functions so `src/amp/cli.py` stays lightweight.
"""

from __future__ import annotations

from typing import Optional

import typer

app = typer.Typer(
    help="Audit, stabilize, color-harmonize, undistort, and export multi-camera lab captures.",
    no_args_is_help=True,
)


@app.command("audit")
def audit_cmd(
    capture_dir: str = typer.Argument(..., help="Path to synced capture directory."),
    ref: Optional[str] = typer.Option(None, "--ref", help="Optional baseline capture for inter-capture shift check."),
    out: Optional[str] = typer.Option(None, "--out", help="Optional directory to save qa_report.json & contact sheet."),
    samples: int = typer.Option(16, "--samples", help="Number of frames to sample per camera."),
    max_shift_fail: float = typer.Option(15.0, "--max-shift-fail", help="Excessive drift threshold (px)."),
) -> None:
    """Run read-only photometric + geometric diagnostics on a synced capture."""
    import json

    from lab_prep.audit import audit_capture

    report = audit_capture(
        capture_dir=capture_dir,
        ref_capture_dir=ref,
        out_dir=out,
        sample_count=samples,
        max_shift_fail_px=max_shift_fail,
    )
    typer.echo(json.dumps(report["summary"], indent=2))
    if out:
        typer.echo(f"Full report & contact sheet written to: {out}")


@app.command("run")
def run_cmd(
    capture_dir: str = typer.Argument(..., help="Path to synced capture directory."),
    out: Optional[str] = typer.Option(None, "--out", help="Destination multipleview scene directory."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Optional YAML config file."),
    ref: Optional[str] = typer.Option(None, "--ref", help="Optional baseline capture for inter-capture shift check."),
    intrinsics: Optional[str] = typer.Option(None, "--intrinsics", help="Reuse intrinsics_raw.json or cameras.bin."),
    color_cal: Optional[str] = typer.Option(None, "--color-cal", help="Reuse color_calibration.json."),
    colmap_source: Optional[str] = typer.Option(None, "--colmap-source", help="Baseline prepared scene to reuse rig if unshifted."),
    color_target: Optional[str] = typer.Option(None, "--color-target", help="neutral_cams | neutral_wb_midpoint | camXX."),
    color_method: Optional[str] = typer.Option(None, "--color-method", help="idt_3dlut | mkl_tone | correspondence_gain_bias."),
    chroma_denoise: bool = typer.Option(False, "--chroma-denoise", help="Light LAB chroma-only denoise on lifted dark cameras."),
    no_deband: bool = typer.Option(False, "--no-deband", help="Disable raw-row rolling-shutter debanding."),
    large_drift_policy: Optional[str] = typer.Option(None, "--large-drift-policy", help="trim_stable_window | stabilize_and_mask | drop_camera."),
    max_shift_px: Optional[float] = typer.Option(None, "--max-shift-px", help="Threshold (px) above which large-drift policy triggers."),
    scale: Optional[float] = typer.Option(None, "--scale", help="Output resolution scale (1.0 = full res, 0.5 = half)."),
    workers: Optional[int] = typer.Option(None, "--workers", help="Parallel worker threads."),
    skip_colmap: bool = typer.Option(False, "--skip-colmap", help="Skip COLMAP calibration & sparse export."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print resolved configuration without executing."),
) -> None:
    """Clean, stabilize, color-harmonize, undistort, and export one capture."""
    import json
    from pathlib import Path

    from lab_prep.config import LabPrepConfig

    cfg = LabPrepConfig.load_yaml(config) if config else LabPrepConfig()
    if intrinsics:
        cfg.undistort.intrinsics_file = intrinsics
        cfg.undistort.intrinsics_source = "file"
    if color_cal:
        cfg.color_match.calibration_file = color_cal
    if colmap_source:
        cfg.export.colmap_source_dir = colmap_source
    if color_target:
        cfg.color_match.target = color_target
    if color_method:
        cfg.color_match.method = color_method
    if chroma_denoise:
        cfg.color_match.chroma_denoise = True
    if no_deband:
        cfg.deband.enabled = False
    if large_drift_policy:
        cfg.stabilize.large_drift_policy = large_drift_policy
    if max_shift_px is not None:
        cfg.stabilize.max_shift_px = float(max_shift_px)
    if scale is not None:
        cfg.export.scale = float(scale)
    if workers is not None:
        cfg.export.workers = int(workers)

    cap_path = Path(capture_dir)
    dst_dir = Path(out) if out else (Path(cfg.export.output_root) / cap_path.name)

    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "action": "amp prep run",
                    "capture_dir": str(cap_path),
                    "out_dir": str(dst_dir),
                    "ref_capture_dir": ref,
                    "skip_colmap": skip_colmap,
                    "config": cfg.to_dict(),
                },
                indent=2,
            )
        )
        return

    from lab_prep.pipeline import prepare_capture

    manifest = prepare_capture(
        capture_dir=cap_path,
        out_dir=dst_dir,
        cfg=cfg,
        ref_capture_dir=ref,
        skip_colmap=skip_colmap,
    )
    typer.echo(f"Prepared scene written to: {manifest['output_dir']}")


@app.command("batch")
def batch_cmd(
    root_dir: str = typer.Argument(..., help="Directory containing multiple capture folders."),
    out_root: Optional[str] = typer.Option(None, "--out-root", help="Output root directory."),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Optional YAML config file."),
    only: Optional[str] = typer.Option(None, "--only", help="Comma-separated scene names to include."),
    exclude: Optional[str] = typer.Option(None, "--exclude", help="Comma-separated scene names to skip."),
    baseline: Optional[str] = typer.Option(None, "--baseline", help="Baseline scene name to calibrate intrinsics/rig first."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print batch plan without executing."),
) -> None:
    """Batch-process multiple captures under a root directory with shared-intrinsics/rig reuse."""
    import json
    from pathlib import Path

    from lab_prep.config import LabPrepConfig

    cfg = LabPrepConfig.load_yaml(config) if config else LabPrepConfig()
    root = Path(root_dir)
    dst_root = Path(out_root) if out_root else Path(cfg.export.output_root)

    scenes = sorted([d.name for d in root.iterdir() if d.is_dir() and (d / "synced_output").is_dir()])
    if only:
        allow = {s.strip() for s in only.split(",") if s.strip()}
        scenes = [s for s in scenes if s in allow]
    if exclude:
        deny = {s.strip() for s in exclude.split(",") if s.strip()}
        scenes = [s for s in scenes if s not in deny]

    if baseline and baseline in scenes:
        scenes.remove(baseline)
        scenes.insert(0, baseline)

    if dry_run:
        typer.echo(
            json.dumps(
                {
                    "action": "amp prep batch",
                    "root_dir": str(root),
                    "out_root": str(dst_root),
                    "scenes": scenes,
                    "baseline": scenes[0] if scenes else None,
                },
                indent=2,
            )
        )
        return

    from lab_prep.pipeline import prepare_capture

    base_cap: Path | None = None
    base_out: Path | None = None
    intr_file: str | None = None

    for idx, sc in enumerate(scenes):
        cap_dir = root / sc
        out_dir = dst_root / sc
        sc_cfg = LabPrepConfig.from_dict(cfg.to_dict())
        if idx > 0 and intr_file:
            sc_cfg.undistort.intrinsics_file = intr_file
            sc_cfg.undistort.intrinsics_source = "file"
        if idx > 0 and base_out is not None:
            sc_cfg.export.colmap_source_dir = str(base_out)

        prepare_capture(
            capture_dir=cap_dir,
            out_dir=out_dir,
            cfg=sc_cfg,
            ref_capture_dir=base_cap if idx > 0 else None,
        )
        if idx == 0:
            base_cap = cap_dir
            base_out = out_dir
            cand_intr = out_dir / "intrinsics_raw.json"
            if cand_intr.is_file():
                intr_file = str(cand_intr)


@app.command("preview-look")
def preview_look_cmd(
    capture_dir: str = typer.Argument(..., help="Path to synced capture directory."),
    out: str = typer.Option(..., "--out", help="Directory to write A/B preview contact sheets and metrics."),
    intrinsics: Optional[str] = typer.Option(None, "--intrinsics", help="Optional intrinsics_raw.json for undistortion."),
    neutral_cams: str = typer.Option("cam08,cam09,cam10", "--neutral-cams", help="Comma-separated reference cameras."),
    strength: float = typer.Option(1.0, "--strength", help="3D LUT strength (0..1)."),
    chroma_denoise: bool = typer.Option(False, "--chroma-denoise", help="Apply light chroma-only denoise to lifted cams."),
) -> None:
    """Fast (~20s) A/B visual preview: raw vs. debanded vs. mkl_tone vs. idt_3dlut."""
    import json
    from pathlib import Path

    import cv2
    import numpy as np

    from lab_prep.config import DebandConfig, StaticMaskConfig
    from lab_prep.deband import (
        apply_deband_frame,
        build_camera_deband_model,
        estimate_frame_phase,
    )
    from lab_prep.io_utils import discover_capture, make_contact_sheet
    from lab_prep.look_match import apply_chroma_denoise, fit_look_luts
    from lab_prep.masks import estimate_camera_static_mask
    from lab_prep.undistort import build_undistort_plan, load_intrinsics_json

    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    info = discover_capture(capture_dir)
    frame_dirs = info["frame_dirs"]
    cameras = info["cameras"]
    ext = info["ext"]
    h = info["height"]
    f100_idx = min(99, len(frame_dirs) - 1)
    anchors = [c.strip() for c in neutral_cams.split(",") if c.strip()]
    anchor_set = set(anchors)

    undist_plan = build_undistort_plan(load_intrinsics_json(intrinsics)) if intrinsics else None
    deband_cfg = DebandConfig()
    mask_cfg = StaticMaskConfig(sample_frames=24)

    raw_f1: dict[str, np.ndarray] = {}
    deb_f1: dict[str, np.ndarray] = {}
    banding_metrics: dict[str, dict[str, float]] = {}

    for c in cameras:
        cam_paths = [fd / f"{c}{ext}" for fd in frame_dirs]
        im1 = cv2.imread(str(frame_dirs[0] / f"{c}{ext}"))
        im2 = cv2.imread(str(frame_dirs[f100_idx] / f"{c}{ext}"))
        raw_f1[c] = undist_plan.remap(im1) if undist_plan else im1

        db_model = build_camera_deband_model(cam_paths, deband_cfg)
        ph1 = estimate_frame_phase(im1, db_model)
        ph2 = estimate_frame_phase(im2, db_model)
        d1 = apply_deband_frame(im1, ph1, db_model)
        d2 = apply_deband_frame(im2, ph2, db_model)

        raw_diff_b = float((im2.astype(np.float32).mean(axis=1)[:, 0] - im1.astype(np.float32).mean(axis=1)[:, 0]).std())
        deb_diff_b = float((d2.astype(np.float32).mean(axis=1)[:, 0] - d1.astype(np.float32).mean(axis=1)[:, 0]).std())
        banding_metrics[c] = {"raw_row_diff_B_std": round(raw_diff_b, 2), "debanded_row_diff_B_std": round(deb_diff_b, 2)}

        deb_f1[c] = undist_plan.remap(d1) if undist_plan else d1

    make_contact_sheet(raw_f1, out_path / "01_raw_f1.jpg")
    make_contact_sheet(
        deb_f1,
        out_path / "02_debanded_f1.jpg",
        labels={c: f"{c} bandB:{banding_metrics[c]['raw_row_diff_B_std']:.0f}->{banding_metrics[c]['debanded_row_diff_B_std']:.1f}" for c in cameras},
    )

    summary: dict[str, dict] = {"banding": banding_metrics, "methods": {}}
    for idx_m, method in enumerate(["mkl_tone", "idt_3dlut"], start=3):
        luts = fit_look_luts(deb_f1, neutral_cams=anchors, method=method, strength=strength)
        imgs_out: dict[str, np.ndarray] = {}
        stats: dict[str, dict[str, float]] = {}
        for c in cameras:
            im = luts[c].apply_bgr(deb_f1[c])
            if chroma_denoise and c not in anchor_set:
                im = apply_chroma_denoise(im)
            imgs_out[c] = im
            sm = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
            hsv_s = float(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
            stats[c] = {
                "L_p50": round(float(np.percentile(lab[:, :, 0], 50)), 1),
                "L_mean": round(float(lab[:, :, 0].mean()), 1),
                "HSV_S": round(hsv_s, 1),
            }
        labels = {c: f"{c} L50={stats[c]['L_p50']:.0f} S={stats[c]['HSV_S']:.0f}" for c in cameras}
        make_contact_sheet(imgs_out, out_path / f"0{idx_m}_{method}_f1.jpg", labels=labels)
        summary["methods"][method] = stats

    with open(out_path / "preview_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"Preview contact sheets written to: {out_path}")
