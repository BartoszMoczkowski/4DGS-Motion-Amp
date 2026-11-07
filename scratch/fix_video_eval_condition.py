from pathlib import Path

p = Path("scripts/eval_multiview_wobble.py")
text = p.read_text(encoding="utf-8").replace("\r\n", "\n")

target = """        render_fit = None
        if ren_frames_subset:
            ren_disp_arr = np.array(ren_disp, dtype=np.float64)
            ren_proj, _, _ = project_1d_motion(ren_disp_arr, ref_axis=ref_axis)
            render_fit = fit_harmonic_phasor(ren_proj, t_arr, f0)

        rotor_comp = compare_phasors(
            real_fit=real_fit,
            render_fit=render_fit,
            patch_name="rotor",
            camera_id=cid,
            min_r2=min_r2,
            min_amp_px=min_amp_px,
        )

        psnr_db, ssim, tstd_real, tstd_ren = (None, None, None, None)
        tstd_ratio = None
        if ren_frames_subset and psnr_vals:"""

replacement = """        render_fit = None
        if len(ren_disp) == n_frames:
            ren_disp_arr = np.array(ren_disp, dtype=np.float64)
            ren_proj, _, _ = project_1d_motion(ren_disp_arr, ref_axis=ref_axis)
            render_fit = fit_harmonic_phasor(ren_proj, t_arr, f0)

        rotor_comp = compare_phasors(
            real_fit=real_fit,
            render_fit=render_fit,
            patch_name="rotor",
            camera_id=cid,
            min_r2=min_r2,
            min_amp_px=min_amp_px,
        )

        psnr_db, ssim, tstd_real, tstd_ren = (None, None, None, None)
        tstd_ratio = None
        if psnr_vals:"""

assert target in text, "Target block not found"
text = text.replace(target, replacement, 1)
p.write_text(text, encoding="utf-8")
print("Successfully patched eval_multiview_wobble.py for video-based metrics!")
