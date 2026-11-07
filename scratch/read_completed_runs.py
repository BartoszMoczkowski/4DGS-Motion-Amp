import json
from pathlib import Path

runs = [
    'turbine_r1_missing_6_w1_e1a-5c67daa2',
    'turbine_r1_missing_6_w1_e1b-5a361a54',
    'turbine_r1_missing_6_w3_e2-fda6282c',
    'turbine_r1_missing_6_w3_e2_residual_l2-10e6ad8b',
    'turbine_r1_missing_6_w4_e3-625cdb58',
]

for r in runs:
    p = Path('runs') / r
    mf_p = p / 'manifest.json'
    if not mf_p.exists():
        continue
    mf = json.loads(mf_p.read_text(encoding='utf-8'))
    t_stage = mf.get('stages', {}).get('train.default', {})
    eval_f = p / 'eval_w2.json'
    eval_data = json.loads(eval_f.read_text(encoding='utf-8')) if eval_f.exists() else {}
    t3d = eval_data.get('trajectory_3d', {})
    psnr = eval_data.get('cameras', {}).get('cam01', {}).get('psnr_db')
    
    # Read config snapshot if exists
    cfg_p = p / 'config_snapshot.json'
    cfg = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.exists() else {}
    optim = cfg.get('optim', {})
    
    print('=' * 80)
    print(f"RUN ID:    {r}")
    print(f"PRESET:    {mf.get('preset')}")
    print(f"STATUS:    {mf.get('status')}")
    print(f"TIMING:    Created {mf.get('created_at')} -> Done {t_stage.get('completed_at')} ({t_stage.get('duration_seconds', 0)/60:.1f} min)")
    print(f"KEY CONFIG:")
    print(f"  - use_camera_offsets:       {optim.get('use_camera_offsets')}")
    print(f"  - learnable_camera_offsets: {optim.get('learnable_camera_offsets')}")
    print(f"  - use_motion_mask:          {optim.get('use_motion_mask')}")
    print(f"  - use_motion_components:    {optim.get('use_motion_components')}")
    print(f"  - lambda_residual:          {optim.get('lambda_residual')}")
    if t3d:
        print(f"METRICS (Physical 3D Trajectories @ 5.69 Hz):")
        print(f"  - Gini Concentration:       {t3d.get('gini_coefficient'):.3f}")
        print(f"  - Phase Coherence (R):      {t3d.get('phase_coherence_r'):.3f}")
        print(f"  - Global Drift Ratio:       {t3d.get('drift_ratio'):.3f}")
        print(f"  - p99 Amplitude (units):    {t3d.get('p99_amplitude'):.5f}")
        print(f"  - Max Amplitude (units):    {t3d.get('max_amplitude'):.5f}")
        print(f"  - Cam01 Held-Out PSNR:      {psnr:.2f} dB" if psnr else "  - Cam01 Held-Out PSNR:      N/A")
