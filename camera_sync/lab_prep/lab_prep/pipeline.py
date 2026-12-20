"""End-to-end reusable preprocessing pipeline for multi-camera lab captures."""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .audit import audit_capture
from .colmap_utils import compute_offsets_from_manifests, find_colmap_executable, run_colmap_sfm
from .config import LabPrepConfig
from .deband import CameraDebandModel, apply_deband_frame, fit_camera_deband_profiles
from .io_utils import (
    compute_poses_bounds,
    discover_capture,
    make_contact_sheet,
    read_points3D_binary,
    write_ply,
)
from .look_match import Lut3D, apply_chroma_denoise, fit_look_luts
from .masks import estimate_camera_static_mask
from .photometric import (
    CrossCameraColorCalibration,
    TemporalGainBias,
    apply_photometric,
    fit_cross_camera_color,
    fit_temporal_deflicker,
)
from .stabilize import (
    FrameTrack,
    apply_drift_policy,
    compute_valid_region_mask,
    estimate_camera_stabilization,
)
from .undistort import (
    CameraIntrinsics,
    UndistortPlan,
    build_undistort_plan,
    intrinsics_from_colmap_cameras_bin,
    intrinsics_from_simple_radial,
    load_intrinsics_json,
    save_intrinsics_json,
)


def _resolve_intrinsics(
    raw_ref_images: dict[str, np.ndarray],
    width: int,
    height: int,
    cfg: LabPrepConfig,
    tmp_dir: Path,
    colmap_exe: str | None,
) -> tuple[CameraIntrinsics, dict[str, Any]]:
    """Resolve SIMPLE_RADIAL / OPENCV intrinsics (from file, COLMAP auto-calib, or prior)."""
    ucfg = cfg.undistort
    if ucfg.intrinsics_file and Path(ucfg.intrinsics_file).is_file():
        p = Path(ucfg.intrinsics_file)
        if p.suffix.lower() == ".json":
            return load_intrinsics_json(p), {"source": "json_file", "path": str(p)}
        return intrinsics_from_colmap_cameras_bin(p), {"source": "colmap_cameras_bin", "path": str(p)}

    if ucfg.intrinsics_source == "colmap_auto" and colmap_exe is not None:
        sfm = run_colmap_sfm(
            raw_ref_images,
            work_dir=tmp_dir / "colmap_intrinsics",
            colmap_exe=colmap_exe,
            camera_model=ucfg.camera_model,
            camera_params=ucfg.prior_params,
            use_clahe=True,
            refine_intrinsics=True,
        )
        intr = intrinsics_from_colmap_cameras_bin(sfm["model_dir"] / "cameras.bin")
        return intr, {
            "source": "colmap_auto",
            "registered_images": sfm["registered_images"],
            "num_points3d": sfm["num_points3d"],
            "mean_reproj_error_px": sfm["mean_reproj_error_px"],
        }

    intr = intrinsics_from_simple_radial(width, height, ucfg.prior_params)
    return intr, {"source": "dahua_default_prior", "params": ucfg.prior_params}


def prepare_capture(
    capture_dir: str | Path,
    out_dir: str | Path,
    cfg: LabPrepConfig | None = None,
    ref_capture_dir: str | Path | None = None,
    skip_colmap: bool = False,
) -> dict[str, Any]:
    """Run the full 7-stage cleaning & 4DGS multipleview export pipeline on one capture."""
    t_start = time.perf_counter()
    cfg = cfg or LabPrepConfig()
    capture_path = Path(capture_dir)
    dst_dir = Path(out_dir)
    qa_dir = dst_dir / "qa"
    tmp_dir = dst_dir / "_prep_tmp"
    dst_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    info = discover_capture(capture_path)
    frame_dirs: list[Path] = info["frame_dirs"]
    cameras: list[str] = info["cameras"]
    ext: str = info["ext"]
    w, h = info["width"], info["height"]
    n_frames = info["num_frames"]

    colmap_exe = None if skip_colmap else find_colmap_executable(cfg.export.colmap_bat)

    # ------------------------------------------------------------------
    # Stage 1: Read-only Audit
    # ------------------------------------------------------------------
    print(f"[lab_prep] Stage 1/7: Auditing {capture_path.name} ({len(cameras)} cams x {n_frames} frames)...", flush=True)
    audit_report = audit_capture(
        capture_path,
        ref_capture_dir=ref_capture_dir,
        out_dir=qa_dir,
        max_shift_fail_px=cfg.stabilize.max_shift_px,
    )

    # Load raw reference frame (frame 1) per camera
    raw_ref_images = {c: cv2.imread(str(frame_dirs[0] / f"{c}{ext}")) for c in cameras}

    # ------------------------------------------------------------------
    # Stage 1.5: Raw-Row Rolling-Shutter Debanding (BEFORE Undistortion!)
    # ------------------------------------------------------------------
    deband_waves: dict[str, np.ndarray] = {}
    deband_models: dict[str, CameraDebandModel] = {}
    if cfg.deband.enabled:
        print("[lab_prep] Stage 1.5/7: Fitting additive rolling-shutter debanding models...", flush=True)
        for c in cameras:
            cam_paths = [fd / f"{c}{ext}" for fd in frame_dirs]
            waves, model = fit_camera_deband_profiles(cam_paths, cfg.deband, workers=cfg.export.workers)
            deband_waves[c] = waves
            deband_models[c] = model
            raw_ref_images[c] = apply_deband_frame(raw_ref_images[c], waves[0], model)

    # ------------------------------------------------------------------
    # Stage 2/3: Intrinsics & Undistortion Plan (before stabilization!)
    # ------------------------------------------------------------------
    undist_plan: UndistortPlan | None = None
    intr_meta: dict[str, Any] = {"enabled": False}
    if cfg.undistort.enabled:
        print(f"[lab_prep] Stage 2/7: Resolving lens intrinsics ({cfg.undistort.intrinsics_source})...", flush=True)
        intr, intr_meta = _resolve_intrinsics(raw_ref_images, w, h, cfg, tmp_dir, colmap_exe)
        save_intrinsics_json(intr, dst_dir / "intrinsics_raw.json")
        undist_plan = build_undistort_plan(intr, alpha=cfg.undistort.alpha)
        print(
            f"           Undistort model={intr.model} k1={intr.dist[0]:.4f} -> "
            f"PINHOLE fx={undist_plan.new_K[0,0]:.1f} fy={undist_plan.new_K[1,1]:.1f}"
        )

    # ------------------------------------------------------------------
    # Stage 3: Static-background masks (on undistorted frames)
    # ------------------------------------------------------------------
    print("[lab_prep] Stage 3/7: Estimating per-camera static-background masks...", flush=True)
    static_masks: dict[str, np.ndarray] = {}
    mask_dir = qa_dir / "static_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for c in cameras:
        cam_paths = [fd / f"{c}{ext}" for fd in frame_dirs]
        mask = estimate_camera_static_mask(
            cam_paths,
            cfg.static_mask,
            preprocess_fn=(undist_plan.remap if undist_plan is not None else None),
        )
        static_masks[c] = mask
        cv2.imwrite(str(mask_dir / f"{c}_static_mask.png"), mask)

    # ------------------------------------------------------------------
    # Stage 4: Per-camera Geometric Stabilization & Drift Policy
    # ------------------------------------------------------------------
    all_tracks: dict[str, list[FrameTrack]] = {}
    if cfg.stabilize.enabled:
        print(f"[lab_prep] Stage 4/7: Stabilizing cameras ({cfg.stabilize.method})...", flush=True)
        for c in cameras:
            cam_paths = [fd / f"{c}{ext}" for fd in frame_dirs]
            tracks = estimate_camera_stabilization(
                cam_paths,
                static_masks[c],
                cfg.stabilize,
                undistort_plan=undist_plan,
                workers=cfg.export.workers,
            )
            all_tracks[c] = tracks
            max_d = max(np.hypot(tr.dx_px, tr.dy_px) for tr in tracks)
            print(f"           {c}: max_disp={max_d:.2f}px (ecc={sum(tr.ecc_refined for tr in tracks)}/{len(tracks)})", flush=True)
    else:
        for c in cameras:
            all_tracks[c] = [
                FrameTrack(i, np.eye(3, dtype=np.float64), 0.0, 0.0, 0.0, 0, False, True)
                for i in range(n_frames)
            ]

    drift_res = apply_drift_policy(all_tracks, cfg.stabilize, w, h)
    start_idx: int = drift_res["start_frame_idx"]
    end_idx: int = drift_res["end_frame_idx"]
    kept_cameras: list[str] = drift_res["kept_cameras"]
    final_tracks: dict[str, list[FrameTrack]] = drift_res["tracks"]
    active_frame_dirs = frame_dirs[start_idx : end_idx + 1]
    n_out_frames = len(active_frame_dirs)
    print(
        f"           Drift policy action={drift_res['action']} "
        f"frames=[{start_idx + 1}..{end_idx + 1}] ({n_out_frames}) cams={len(kept_cameras)}"
    )

    # Save valid-pixel masks per camera
    valid_mask_dir = dst_dir / "valid_masks"
    valid_mask_dir.mkdir(parents=True, exist_ok=True)
    valid_pct: dict[str, float] = {}
    for c in kept_cameras:
        vm = compute_valid_region_mask(final_tracks[c], w, h)
        if cfg.export.scale != 1.0:
            sw, sh = int(round(w * cfg.export.scale)), int(round(h * cfg.export.scale))
            vm = cv2.resize(vm, (sw, sh), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(valid_mask_dir / f"{c}.png"), vm)
        valid_pct[c] = round(float((vm > 127).mean() * 100.0), 2)

    # Build undistorted (+ anchor-aligned + debanded) reference images for Stage 6 & COLMAP
    undist_ref_images: dict[str, np.ndarray] = {}
    for c in kept_cameras:
        im = cv2.imread(str(active_frame_dirs[0] / f"{c}{ext}"))
        if c in deband_waves:
            im = apply_deband_frame(im, deband_waves[c][start_idx], deband_models[c])
        if undist_plan is not None:
            im = undist_plan.remap_with_homography(im, final_tracks[c][0].H)
        else:
            im = cv2.warpPerspective(im, final_tracks[c][0].H, (w, h))
        undist_ref_images[c] = im

    # ------------------------------------------------------------------
    # Stage 5: Temporal Deflickering (skipped when debanding already handles k=0 DC)
    # ------------------------------------------------------------------
    deflickers: dict[str, TemporalGainBias] = {}
    if cfg.deflicker.enabled and not cfg.deband.enabled:
        print("[lab_prep] Stage 5/7: Fitting per-camera temporal deflickering...", flush=True)
        for c in kept_cameras:
            cam_paths = [fd / f"{c}{ext}" for fd in active_frame_dirs]
            hs = [tr.H for tr in final_tracks[c]]
            deflickers[c] = fit_temporal_deflicker(
                cam_paths,
                static_masks[c],
                cfg.deflicker,
                undistort_plan=undist_plan,
                homographies=hs,
                ref_idx=0,
                workers=cfg.export.workers,
            )
    else:
        for c in kept_cameras:
            deflickers[c] = TemporalGainBias(
                gains=np.ones((n_out_frames, 3), dtype=np.float32),
                biases=np.zeros((n_out_frames, 3), dtype=np.float32),
            )

    # ------------------------------------------------------------------
    # Stage 6: Cross-Camera Color & 3D Look Harmonization
    # ------------------------------------------------------------------
    print(f"[lab_prep] Stage 6/7: Cross-camera look matching ({cfg.color_match.method} -> {cfg.color_match.target})...", flush=True)
    use_3dlut = cfg.color_match.enabled and cfg.color_match.method in {"idt_3dlut", "mkl_tone"}
    look_luts: dict[str, Lut3D] = {}
    color_cal: CrossCameraColorCalibration | None = None

    if use_3dlut:
        luts_dir = dst_dir / "luts"
        luts_dir.mkdir(parents=True, exist_ok=True)
        if cfg.color_match.calibration_file and Path(cfg.color_match.calibration_file).is_dir():
            for c in kept_cameras:
                look_luts[c] = Lut3D.load_cube(Path(cfg.color_match.calibration_file) / f"{c}.cube")
        else:
            look_luts = fit_look_luts(
                undist_ref_images,
                neutral_cams=cfg.color_match.neutral_cams,
                method=cfg.color_match.method,
                lut_size=cfg.color_match.lut_size,
                strength=cfg.color_match.strength,
            )
            for c, lut in look_luts.items():
                lut.save_cube(luts_dir / f"{c}.cube", title=f"{capture_path.name}_{c}_{cfg.color_match.method}")
    else:
        pre_color_sparse: Path | None = None
        if not skip_colmap and colmap_exe is not None and cfg.color_match.calibration_file is None:
            pinhole_p = (
                undist_plan.pinhole_params(scale=1.0)["params"]
                if undist_plan is not None
                else None
            )
            sfm_pre = run_colmap_sfm(
                undist_ref_images,
                work_dir=tmp_dir / "colmap_undist_ref",
                colmap_exe=colmap_exe,
                camera_model="PINHOLE",
                camera_params=pinhole_p,
                use_clahe=True,
                refine_intrinsics=False if pinhole_p else True,
            )
            pre_color_sparse = sfm_pre["model_dir"]
            print(
                f"           Undistorted PINHOLE COLMAP: {sfm_pre['registered_images']}/{sfm_pre['expected_images']} cams, "
                f"{sfm_pre['num_points3d']} pts, err={sfm_pre['mean_reproj_error_px']:.3f}px",
                flush=True,
            )

        if cfg.color_match.calibration_file and Path(cfg.color_match.calibration_file).is_file():
            color_cal = CrossCameraColorCalibration.load_json(cfg.color_match.calibration_file)
        else:
            color_cal = fit_cross_camera_color(undist_ref_images, cfg.color_match, sparse_dir=pre_color_sparse)
        color_cal.save_json(dst_dir / "color_calibration.json")

    # Build harmonized reference frames for contact sheet & final COLMAP
    clean_ref_images: dict[str, np.ndarray] = {}
    neutral_set = set(cfg.color_match.neutral_cams)
    for c in kept_cameras:
        if use_3dlut:
            im_clean = look_luts[c].apply_bgr(undist_ref_images[c])
        else:
            assert color_cal is not None
            ce = color_cal.cameras[c]
            im_clean = apply_photometric(
                undist_ref_images[c],
                color_gain=np.array(ce["gain"], dtype=np.float32),
                color_bias=np.array(ce["bias"], dtype=np.float32),
                gamma=color_cal.gamma,
            )
        if cfg.color_match.chroma_denoise and c not in neutral_set:
            im_clean = apply_chroma_denoise(im_clean)
        if cfg.export.scale != 1.0:
            sw, sh = int(round(w * cfg.export.scale)), int(round(h * cfg.export.scale))
            im_clean = cv2.resize(im_clean, (sw, sh), interpolation=cv2.INTER_AREA)
        clean_ref_images[c] = im_clean

    # ------------------------------------------------------------------
    # Stage 7: Fused Single-Pass Frame Export + COLMAP sparse_ + offsets.json
    # ------------------------------------------------------------------
    print(f"[lab_prep] Stage 7/7: Exporting {len(kept_cameras)} x {n_out_frames} cleaned frames to {dst_dir}...", flush=True)
    out_w = int(round(w * cfg.export.scale))
    out_h = int(round(h * cfg.export.scale))

    def _export_camera(cam: str) -> dict[str, Any]:
        cam_out = dst_dir / cam
        cam_out.mkdir(parents=True, exist_ok=True)
        tracks = final_tracks[cam]
        df = deflickers[cam]
        db_phases = deband_waves.get(cam)
        db_model = deband_models.get(cam)
        lut = look_luts.get(cam)
        cg = cb = None
        if not use_3dlut and color_cal is not None:
            ce = color_cal.cameras[cam]
            cg = np.array(ce["gain"], dtype=np.float32)
            cb = np.array(ce["bias"], dtype=np.float32)

        lab_samples = []
        sample_set = set(np.linspace(0, n_out_frames - 1, min(n_out_frames, 12), dtype=int).tolist())

        for out_i, fdir in enumerate(active_frame_dirs):
            src_file = fdir / f"{cam}{ext}"
            im = cv2.imread(str(src_file))
            if im is None:
                raise RuntimeError(f"Missing frame {src_file}")

            # 1. Raw-row rolling-shutter debanding BEFORE undistortion!
            if db_phases is not None and db_model is not None:
                im = apply_deband_frame(im, float(db_phases[start_idx + out_i]), db_model)

            # 2. Single fused geometric resample (undistort + stabilize)
            if undist_plan is not None:
                im = undist_plan.remap_with_homography(im, tracks[out_i].H)
            elif not np.allclose(tracks[out_i].H, np.eye(3), atol=1e-6):
                im = cv2.warpPerspective(im, tracks[out_i].H, (w, h))

            # 3. Color / 3D LUT look matching
            if use_3dlut and lut is not None:
                im = lut.apply_bgr(im)
            elif color_cal is not None:
                im = apply_photometric(
                    im,
                    deflicker_gain=df.gains[out_i],
                    deflicker_bias=df.biases[out_i],
                    color_gain=cg,
                    color_bias=cb,
                    gamma=color_cal.gamma,
                )

            if cfg.color_match.chroma_denoise and cam not in neutral_set:
                im = apply_chroma_denoise(im)

            if cfg.export.scale != 1.0:
                im = cv2.resize(im, (out_w, out_h), interpolation=cv2.INTER_AREA)

            dst_file = cam_out / f"frame_{out_i + 1:05d}.jpg"
            cv2.imwrite(str(dst_file), im, [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg.export.jpeg_quality)])

            if out_i in sample_set:
                sm = cv2.resize(im, (640, int(round(out_h * 640 / out_w))), interpolation=cv2.INTER_AREA)
                lab_samples.append(cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1)))

        lab_arr = np.array(lab_samples, dtype=np.float64)
        return {
            "mean_L": round(float(lab_arr[:, 0].mean()), 2),
            "mean_a": round(float(lab_arr[:, 1].mean()), 2),
            "mean_b": round(float(lab_arr[:, 2].mean()), 2),
            "drift_L": round(float(lab_arr[:, 0].max() - lab_arr[:, 0].min()), 2),
        }

    post_photometric: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(len(kept_cameras), max(1, cfg.export.workers))) as pool:
        futs = {c: pool.submit(_export_camera, c) for c in kept_cameras}
        for c, fut in futs.items():
            post_photometric[c] = fut.result()

    # Final COLMAP sparse_ on cleaned PINHOLE reference frames (or reuse pre_color_sparse if scale == 1.0)
    colmap_summary: dict[str, Any] = {"skipped": True}
    if not skip_colmap and colmap_exe is not None:
        sparse_target = dst_dir / "sparse_"
        sparse_target.mkdir(parents=True, exist_ok=True)

        # Check if we can reuse a baseline rig (only when scale matches and inter-capture shift < threshold)
        reused = False
        if cfg.export.colmap_source_dir:
            src_sparse = Path(cfg.export.colmap_source_dir) / "sparse_"
            inter_shifts = [
                (audit_report["cameras"][c]["geometric"].get("inter_capture_shift") or {}).get("dist_px", 999.0)
                for c in kept_cameras
            ]
            if src_sparse.is_dir() and inter_shifts and max(inter_shifts) < cfg.export.reuse_rig_if_shift_lt_px:
                for fname in ["cameras.bin", "images.bin", "points3D.bin"]:
                    shutil.copyfile(src_sparse / fname, sparse_target / fname)
                reused = True
                pts = read_points3D_binary(sparse_target / "points3D.bin")
                colmap_summary = {
                    "skipped": False,
                    "reused_from": str(src_sparse),
                    "num_points3d": len(pts),
                }

        if not reused:
            pinhole_p = (
                undist_plan.pinhole_params(scale=cfg.export.scale)["params"]
                if undist_plan is not None
                else None
            )
            sfm_final = run_colmap_sfm(
                clean_ref_images,
                work_dir=tmp_dir / "colmap_final",
                colmap_exe=colmap_exe,
                camera_model="PINHOLE",
                camera_params=pinhole_p,
                use_clahe=False,
                refine_intrinsics=False if pinhole_p else True,
            )
            for fname in ["cameras.bin", "images.bin", "points3D.bin"]:
                shutil.copyfile(sfm_final["model_dir"] / fname, sparse_target / fname)
            colmap_summary = {
                "skipped": False,
                "reused_from": None,
                "registered_images": sfm_final["registered_images"],
                "expected_images": sfm_final["expected_images"],
                "num_points3d": sfm_final["num_points3d"],
                "mean_reproj_error_px": sfm_final["mean_reproj_error_px"],
            }

        # Export points3D_multipleview.ply & poses_bounds_multipleview.npy
        pts3d = read_points3D_binary(sparse_target / "points3D.bin")
        xyz = np.array([p["xyz"] for p in pts3d.values()], dtype=np.float32)
        rgb = np.array([p["rgb"] for p in pts3d.values()], dtype=np.float32)
        write_ply(dst_dir / "points3D_multipleview.ply", xyz, rgb)
        poses_bounds = compute_poses_bounds(sparse_target)
        np.save(str(dst_dir / "poses_bounds_multipleview.npy"), poses_bounds)

    # Generate offsets.json
    offsets_written = False
    if cfg.export.compute_offsets and info["sync_manifest"] is not None:
        offsets_doc = compute_offsets_from_manifests(
            scene_name=dst_dir.name,
            sync_manifest_path=info["sync_manifest"],
            recording_manifest_path=info["recording_manifest"],
            start_idx=start_idx,
            end_idx=end_idx,
            kept_cameras=kept_cameras,
        )
        with open(dst_dir / "offsets.json", "w", encoding="utf-8") as f:
            json.dump(offsets_doc, f, indent=2)
        offsets_written = True

    # Save cleaned contact sheet + stabilization tracks + provenance manifest
    clean_labels = {
        c: f"{c} L={post_photometric[c]['mean_L']:.0f} (dL={post_photometric[c]['drift_L']:.1f})"
        for c in kept_cameras
    }
    make_contact_sheet(clean_ref_images, qa_dir / "contact_sheet_clean_f1.jpg", labels=clean_labels)

    tracks_doc = {
        c: [
            {
                "src_frame": tr.frame_idx + 1,
                "dx_px": round(tr.dx_px, 4),
                "dy_px": round(tr.dy_px, 4),
                "rot_deg": round(tr.rot_deg, 5),
                "inliers": tr.inliers,
                "ecc_refined": tr.ecc_refined,
            }
            for tr in final_tracks[c]
        ]
        for c in kept_cameras
    }
    with open(qa_dir / "stabilization_tracks.json", "w", encoding="utf-8") as f:
        json.dump(tracks_doc, f, indent=2)

    # Clean temp dir
    shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed_s = round(time.perf_counter() - t_start, 2)
    post_Ls = [v["mean_L"] for v in post_photometric.values()]
    manifest: dict[str, Any] = {
        "scene": capture_path.name,
        "source_capture_dir": str(capture_path),
        "output_dir": str(dst_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "output_width": out_w,
        "output_height": out_h,
        "num_frames_exported": n_out_frames,
        "kept_cameras": kept_cameras,
        "intrinsics": intr_meta,
        "drift_policy": {
            "action": drift_res["action"],
            "start_frame_idx": start_idx,
            "end_frame_idx": end_idx,
            "excessive_drift_cameras": drift_res["excessive_drift_cameras"],
            "per_cam_raw_max_disp_px": drift_res["per_cam_raw_max_disp_px"],
            "valid_region_pct": valid_pct,
        },
        "photometric_before_after": {
            "raw_cross_cam_L_spread": audit_report["summary"]["cross_camera_L_spread"],
            "clean_cross_cam_L_spread": round(max(post_Ls) - min(post_Ls), 2),
            "raw_max_temporal_L_drift": audit_report["summary"]["max_temporal_L_drift"],
            "clean_max_temporal_L_drift": round(max(v["drift_L"] for v in post_photometric.values()), 2),
            "per_camera_clean": post_photometric,
        },
        "colmap": colmap_summary,
        "offsets_written": offsets_written,
        "config": cfg.to_dict(),
    }
    with open(dst_dir / "prep_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[lab_prep] Done {capture_path.name} in {elapsed_s:.1f}s | "
        f"L_spread: {audit_report['summary']['cross_camera_L_spread']:.1f} -> {manifest['photometric_before_after']['clean_cross_cam_L_spread']:.1f} | "
        f"dL_max: {audit_report['summary']['max_temporal_L_drift']:.1f} -> {manifest['photometric_before_after']['clean_max_temporal_L_drift']:.1f}"
    )
    return manifest
