# 23 — ROI background-blur experiment

**Status:** R1 complete — fewer Gaussians but no foreground reallocation and worse raw-image fit; main background-capacity hypothesis not supported

## Scope

Test whether preserving a conservative turbine ROI while heavily blurring only the background reduces wasted 4DGS capacity and improves native motion reconstruction. This differs from the earlier global image-filter and frozen-population filtered-loss experiments.

- Scene: real `turbine_r1_missing_6`, all 261 frames and ten cameras.
- ROI: optical-flow/bandpass-derived, user-reviewed through v3; extra surrounding material was accepted to avoid missing turbine regions.
- Transform: Gaussian background blur σ=32 px, frozen per-camera masks, 32 px feather, raw accepted ROI preserved exactly.
- Training: full native HexPlane, E1a fixed sidecar timestamps, 15,000 iterations, no motion weights/components/trajectory loss/hard deformation gates.
- Baseline: `runs/turbine_r1_missing_6_w1_e1a-5c67daa2` (R0).
- R1: `hex_deform_eval/runs/roi_background_r1_bgblur_s32_full`.
- Evaluation: checkpoint-reloaded rendering against original raw frames, not blurred targets; 504 frames sampled consistently across all ten cameras.

All 2,610 derived PNGs validated with zero protected-foreground pixel changes. Background high-frequency energy reduction exceeds 99% in every camera. Actual progress-log training times were R0 30:03 and R1 34:04; `training_curves.json` elapsed sums are not wall-clock durations and were not used.

## Raw-image and allocation comparison

| Metric | R0 raw | R1 σ32 background blur | Delta |
|---|---:|---:|---:|
| Gaussians | 39,402 | 32,760 | −16.86% |
| Multi-view projected ROI share | 49.996% | 48.697% | −1.299 pp |
| Raw full L1 | 0.050923 | 0.069159 | +35.81% |
| Raw ROI L1 | 0.055104 | 0.057913 | +5.10% |
| Raw background L1 | 0.049567 | 0.074243 | +49.78% |
| Raw full PSNR | 20.261 dB | 18.877 dB | −1.384 dB |
| Raw full SSIM | 0.62660 | 0.60254 | −0.02406 |
| Training time | 30:03 | 34:04 | +13.37% |

The Gaussian population shrank, but projected ownership did not move toward the turbine. Both raw foreground and background errors increased, with the dominant regression in the background. The central hypothesis that blur would redirect capacity toward the moving object is therefore not supported by this run. Projected ownership is not occlusion-aware semantic labeling.

## Motion diagnostics

The same physical-time trajectory evaluator was applied to both models:

| Diagnostic | R0 | R1 |
|---|---:|---:|
| Displacement p50 | 0.00287 | 0.00352 |
| Displacement p90 | 0.00816 | 0.01133 |
| Displacement p99 | 0.02257 | 0.03522 |
| Gini concentration | 0.459 | 0.494 |
| Phase coherence R | 0.953 | 0.909 |
| Background drift ratio | 0.352 | 0.310 |
| Global drift gate | FAIL | FAIL |

R1 has larger trajectory excursions and slightly greater concentration, but lower phase coherence and continued scene-wide drift. These differences do not establish improved physical motion. R0's existing optical W2 evaluation had zero valid cameras. R1's motion verdict remains `INCONCLUSIVE`, not a pass based on larger amplitudes or visually plausible movement.

## Decision

- Do not promote σ32 background blur to production training.
- The useful finding is narrower: background-only blur reduces total Gaussian count, but does not select where capacity goes and costs raw-image fidelity.
- DoG was not run in this stage. A follow-up should be justified as an independent foreground-supervision experiment, not as a rescue of a demonstrated capacity reallocation.
- A promising future arm would need genuinely held-out-camera and second-seed confirmation before any adoption claim.

## Artifacts

- Accepted ROI: `hex_deform_eval/data/turbine_r1_missing_6_roi_v3/`
- Blurred scene: `hex_deform_eval/data/turbine_r1_missing_6_bgblur_s32_v1/`
- R0 raw evaluation: `hex_deform_eval/runs/roi_background_r0_eval_v2/`
- R1 raw evaluation and baseline comparison: `hex_deform_eval/runs/roi_background_r1_eval/`
- R1 trajectories: `hex_deform_eval/runs/roi_background_r1_bgblur_s32_full/trajectories.npz`
- Motion diagnostics: `motion_w2.json` in both evaluation directories.
