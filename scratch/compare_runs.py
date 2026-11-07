import json
import numpy as np
from pathlib import Path

runs = [
    ('E1b Guarded Baseline', 'turbine_r1_missing_6_w1_e1b-5a361a54'),
    ('E2 Soft Loss Weights', 'turbine_r1_missing_6_w3_e2-fda6282c'),
    ('E2 Residual L2 Control', 'turbine_r1_missing_6_w3_e2_residual_l2-10e6ad8b'),
    ('E3 Active Unstable', 'turbine_r1_missing_6_w4_e3_active_unstable-625cdb58'),
    ('E3 Rerun (Stabilized)', 'turbine_r1_missing_6_w4_e3-9b471697'),
]

for label, rid in runs:
    rdir = Path('runs') / rid
    print(f'=== {label} ({rid}) ===')
    
    # 1. PSNR from training_curves.json
    tc_path = rdir / 'train_out' / 'training_curves.json'
    psnr_test = None
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding='utf-8'))['curves']
        for c in reversed(tc):
            if 'test_psnr' in c:
                psnr_test = c['test_psnr']
                break
    print(f'  Test PSNR: {psnr_test}')
    
    # 2. Trajectories
    t_path = rdir / 'trajectories.npz'
    if t_path.is_file():
        td = np.load(t_path)
        xyz = td['traj']
        mean_xyz = xyz.mean(axis=1, keepdims=True)
        disp = np.linalg.norm(xyz - mean_xyz, axis=-1)
        amp = disp.max(axis=-1) * 1000.0 # mm
        p50, p90, p99, pmax = np.percentile(amp, [50, 90, 99, 100])
        sorted_amp = np.sort(amp)
        n = len(sorted_amp)
        idx = np.arange(1, n + 1)
        gini = float((2 * np.sum(idx * sorted_amp)) / (n * np.sum(sorted_amp)) - (n + 1) / n)
        bg_mask = amp <= p50
        drift_ratio = float(amp[bg_mask].mean() / (amp[~bg_mask].mean() + 1e-6))
        print(f'  Displacement (mm): p50={p50:.2f}, p90={p90:.2f}, p99={p99:.2f}, max={pmax:.2f}')
        print(f'  Spatial Gini: {gini:.3f}, Bg Drift Ratio: {drift_ratio:.3f}')
    
    # 3. Component state
    mc_path = rdir / 'train_out' / 'motion_components_state.json'
    if mc_path.is_file():
        mc = json.loads(mc_path.read_text(encoding='utf-8'))
        c0 = mc['components'][0]
        eff_amp = c0.get('effective_amplitude_m')
        if eff_amp is None and 'a_trans' in c0:
            eff_amp = (c0['a_trans'][0]**2 + c0['b_trans'][0]**2)**0.5
        max_amp = c0.get('max_amplitude_m', 0.0)
        print(f'  Component 0 Amp: {eff_amp*1000:.2f} mm (max={max_amp*1000:.1f} mm)')
    
    # 4. Learned offsets
    lo_path = rdir / 'train_out' / 'learned_offsets.json'
    if lo_path.is_file():
        lo = json.loads(lo_path.read_text(encoding='utf-8'))
        deltas = lo.get('delta_offsets_s', {})
        max_delta = max(abs(v) for v in deltas.values()) if deltas else 0.0
        print(f'  Offsets Max Delta: {max_delta*1000:.3f} ms, prior_loss: {lo.get("prior_loss", 0):.6f}')
        
    # 5. W2 Eval
    w2_path = rdir / 'eval_w2.json'
    if w2_path.is_file():
        w2 = json.loads(w2_path.read_text(encoding='utf-8'))
        summary = w2.get('multi_camera_summary', {})
        print(f'  W2 Verdict: {w2.get("overall_verdict")}, Passing Cams: {summary.get("passing_cameras_count")}/{summary.get("valid_cameras_count")}')
        amp_ratio = summary.get("mean_amp_ratio")
        phase_err = summary.get("mean_phase_err_deg")
        amp_str = f"{amp_ratio:.3f}" if amp_ratio is not None else "N/A"
        phase_str = f"{phase_err:.1f} deg" if phase_err is not None else "N/A"
        print(f'  Mean Amp Ratio: {amp_str}, Mean Phase Err: {phase_str}')
