from pathlib import Path

def patch():
    file_path = Path("scripts/eval_multiview_wobble.py")
    text = file_path.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n")

    # 1. Update evaluate_scene_multiview signature: render_dir: Path | None = None
    old_sig = '''def evaluate_scene_multiview(
    scene_dir: Path,
    render_dir: Path,
    f0: float = DEFAULT_WOBBLE_HZ,'''

    new_sig = '''def evaluate_scene_multiview(
    scene_dir: Path,
    render_dir: Path | None = None,
    f0: float = DEFAULT_WOBBLE_HZ,'''

    assert old_sig in text, "old_sig not found"
    text = text.replace(old_sig, new_sig, 1)

    # 2. Update render_dir resolution and optional camera loop
    old_setup = '''    scene_dir = Path(scene_dir).resolve()
    render_dir = Path(render_dir).resolve()

    # Discover camera directories
    cam_ids = [f"cam{i:02d}" for i in range(1, max_cameras + 1)]
    avail_real_cams = [cid for cid in cam_ids if (scene_dir / cid).is_dir()]
    if not avail_real_cams:
        raise FileNotFoundError(f"No camera folders (cam01..) found in real scene dir: {scene_dir}")

    # Discover render directory layout
    timestamps, time_prov = load_timestamps(scene_dir, avail_real_cams, fps=fps)

    camera_evals: dict[str, CameraEvaluationResult] = {}

    total_cams = len(avail_real_cams)'''

    new_setup = '''    scene_dir = Path(scene_dir).resolve()
    render_dir = Path(render_dir).resolve() if render_dir is not None else None

    camera_evals: dict[str, CameraEvaluationResult] = {}
    time_prov = {}

    if render_dir is not None:
        # Discover camera directories
        cam_ids = [f"cam{i:02d}" for i in range(1, max_cameras + 1)]
        avail_real_cams = [cid for cid in cam_ids if (scene_dir / cid).is_dir()]
        if not avail_real_cams:
            raise FileNotFoundError(f"No camera folders (cam01..) found in real scene dir: {scene_dir}")

        # Discover render directory layout
        timestamps, time_prov = load_timestamps(scene_dir, avail_real_cams, fps=fps)
        total_cams = len(avail_real_cams)
    else:
        avail_real_cams = []
        total_cams = 0'''

    assert old_setup in text, "old_setup not found"
    text = text.replace(old_setup, new_setup, 1)

    # 3. Add video container loading support in camera loop
    old_loader = '''        has_render = render_cam_dir.is_dir()
        render_frame_files = sorted(list(render_cam_dir.glob("*.png")) + list(render_cam_dir.glob("*.jpg"))) if has_render else []

        n_frames = min(len(real_frame_files), len(render_frame_files)) if render_frame_files else len(real_frame_files)
        if n_frames < 10:
            continue

        real_frames_subset = real_frame_files[:n_frames]
        ren_frames_subset = render_frame_files[:n_frames] if render_frame_files else []
        t_arr = timestamps[cid][:n_frames]'''

    new_loader = '''        has_render = render_cam_dir.is_dir()
        render_frame_files = sorted(list(render_cam_dir.glob("*.png")) + list(render_cam_dir.glob("*.jpg"))) if has_render else []

        # Video container fallback
        vid_cap = None
        if not render_frame_files and render_dir is not None:
            vid_candidates = [
                render_dir / f"{cid}.mp4",
                render_dir / f"{cid}_video.mp4",
                render_dir / f"video_{cid}.mp4",
                render_dir / "video_rgb.mp4",
            ]
            for vc in vid_candidates:
                if vc.is_file():
                    vid_cap = cv2.VideoCapture(str(vc))
                    break

        n_vid_frames = int(vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)) if vid_cap is not None else 0
        if render_frame_files:
            n_frames = min(len(real_frame_files), len(render_frame_files))
        elif vid_cap is not None and n_vid_frames > 0:
            n_frames = min(len(real_frame_files), n_vid_frames)
        else:
            n_frames = len(real_frame_files)

        if n_frames < 10:
            if vid_cap is not None:
                vid_cap.release()
            continue

        real_frames_subset = real_frame_files[:n_frames]
        ren_frames_subset = render_frame_files[:n_frames] if render_frame_files else []
        t_arr = timestamps[cid][:n_frames]'''

    assert old_loader in text, "old_loader not found"
    text = text.replace(old_loader, new_loader, 1)

    # 4. In frame loop: read from vid_cap if ren_frames_subset is empty
    old_ren_read = '''            if ren_frames_subset:
                g_raw = cv2.imread(str(ren_frames_subset[fr_idx]), cv2.IMREAD_GRAYSCALE)
                if g_raw is None:
                    raise RuntimeError(f"Failed to read image at {ren_frames_subset[fr_idx]}")
                g_f = g_raw.astype(np.float32) / 255.0
                if r_f.shape != g_f.shape:
                    g_f = cv2.resize(g_f, (r_f.shape[1], r_f.shape[0]), interpolation=cv2.INTER_AREA)'''

    new_ren_read = '''            g_f = None
            if ren_frames_subset:
                g_raw = cv2.imread(str(ren_frames_subset[fr_idx]), cv2.IMREAD_GRAYSCALE)
                if g_raw is None:
                    raise RuntimeError(f"Failed to read image at {ren_frames_subset[fr_idx]}")
                g_f = g_raw.astype(np.float32) / 255.0
                if r_f.shape != g_f.shape:
                    g_f = cv2.resize(g_f, (r_f.shape[1], r_f.shape[0]), interpolation=cv2.INTER_AREA)
            elif vid_cap is not None:
                ret_v, v_frame = vid_cap.read()
                if ret_v and v_frame is not None:
                    g_raw = cv2.cvtColor(v_frame, cv2.COLOR_BGR2GRAY)
                    g_f = g_raw.astype(np.float32) / 255.0
                    if r_f.shape != g_f.shape:
                        g_f = cv2.resize(g_f, (r_f.shape[1], r_f.shape[0]), interpolation=cv2.INTER_AREA)

            if g_f is not None:'''

    assert old_ren_read in text, "old_ren_read not found"
    text = text.replace(old_ren_read, new_ren_read, 1)

    # Clean up vid_cap at end of camera loop
    old_cam_end = '''        dt_cam = (datetime.datetime.now() - t0_cam).total_seconds()'''
    new_cam_end = '''        if vid_cap is not None:
            vid_cap.release()
        dt_cam = (datetime.datetime.now() - t0_cam).total_seconds()'''
    assert old_cam_end in text, "old_cam_end not found"
    text = text.replace(old_cam_end, new_cam_end, 1)

    # 5. Gating tree: handle total_cameras == 0 gracefully
    old_gating = '''    # GATING DECISION TREE
    # 1. Stop condition: Single-camera evaluation is never sufficient for scene pass
    if total_cameras == 1:'''

    new_gating = '''    # GATING DECISION TREE
    if total_cameras == 0:
        if traj_diag is not None:
            if traj_diag.global_drift_detected:
                return (
                    "FAIL_GLOBAL_DRIFT",
                    f"ROI-free 3D diagnostics detected unconstrained scene-wide drift (drift_ratio={traj_diag.drift_ratio:.3f}).",
                    summary_stats,
                )
            return (
                "PASS_3D_TRAJECTORY_ONLY",
                f"3D Trajectory evaluation passed without camera renders (Gini={traj_diag.gini_coefficient:.3f}, Coherence={traj_diag.phase_coherence_r:.3f}, Drift={traj_diag.drift_ratio:.3f}).",
                summary_stats,
            )
        return ("INCONCLUSIVE_NO_DATA", "No cameras or 3D trajectories provided.", summary_stats)

    # 1. Stop condition: Single-camera evaluation is never sufficient for scene pass
    if total_cameras == 1:'''

    assert old_gating in text, "old_gating not found"
    text = text.replace(old_gating, new_gating, 1)

    # 6. Human summary table printer: handle empty cameras dict
    old_summary_print = '''    print(f"\\n{'Camera':<8} | {'Real Amp':<10} | {'Ren Amp':<10} | {'Ratio':<7} | {'Phase Err':<10} | {'Vec Err':<8} | {'R2 Real':<7} | {'PSNR':<6} | {'Status':<15}")
    print("-" * 95)
    for cid, c_data in sorted(payload.cameras.items()):'''

    new_summary_print = '''    if payload.cameras:
        print(f"\\n{'Camera':<8} | {'Real Amp':<10} | {'Ren Amp':<10} | {'Ratio':<7} | {'Phase Err':<10} | {'Vec Err':<8} | {'R2 Real':<7} | {'PSNR':<6} | {'Status':<15}")
        print("-" * 95)
        for cid, c_data in sorted(payload.cameras.items()):'''

    assert old_summary_print in text, "old_summary_print not found"
    text = text.replace(old_summary_print, new_summary_print, 1)

    # Indent the loop inside print_human_summary
    old_loop_block = '''        psnr = f"{c_data.get('psnr_db', 0.0):.1f}" if c_data.get("psnr_db") is not None else "N/A"
        status = c_data.get("status", "UNKNOWN")
        print(f"{cid:<8} | {r_amp:<10} | {g_amp:<10} | {ratio:<7} | {p_err:<10} | {v_err:<8} | {r2:<7} | {psnr:<6} | {status:<15}")

    if payload.trajectory_3d:'''

    new_loop_block = '''        psnr = f"{c_data.get('psnr_db', 0.0):.1f}" if c_data.get("psnr_db") is not None else "N/A"
        status = c_data.get("status", "UNKNOWN")
        print(f"{cid:<8} | {r_amp:<10} | {g_amp:<10} | {ratio:<7} | {p_err:<10} | {v_err:<8} | {r2:<7} | {psnr:<6} | {status:<15}")
    else:
        print("\\nNo camera renders evaluated (3D Trajectory-Only Evaluation Mode).")

    if payload.trajectory_3d:'''

    assert old_loop_block in text, "old_loop_block not found"
    text = text.replace(old_loop_block, new_loop_block, 1)

    # 7. CLI Parser: make --render-dir optional
    old_cli_render = '''    parser.add_argument("--render-dir", type=str, required=True,
                        help="Path to rendered camera series or run root")'''

    new_cli_render = '''    parser.add_argument("--render-dir", type=str, default=None,
                        help="Optional path to rendered camera series or run root")'''

    assert old_cli_render in text, "old_cli_render not found"
    text = text.replace(old_cli_render, new_cli_render, 1)

    # In main(): handle Path(args.render_dir) if args.render_dir else None
    old_main_call = '''    scene_path = Path(args.scene)
    render_path = Path(args.render_dir)

    payload = evaluate_scene_multiview(
        scene_dir=scene_path,
        render_dir=render_path,'''

    new_main_call = '''    scene_path = Path(args.scene)
    render_path = Path(args.render_dir) if args.render_dir else None

    payload = evaluate_scene_multiview(
        scene_dir=scene_path,
        render_dir=render_path,'''

    assert old_main_call in text, "old_main_call not found"
    text = text.replace(old_main_call, new_main_call, 1)

    file_path.write_text(text, encoding="utf-8")
    print(f"Successfully patched {file_path}")

if __name__ == "__main__":
    patch()
