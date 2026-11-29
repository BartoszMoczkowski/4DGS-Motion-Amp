# 24 — ROI/background filtering: findings and next steps

**Status:** R0/R1 analysis complete; second iteration proposed, not yet run

## 1. Objective

Evaluate whether simplifying the static-looking but highly detailed background of the real turbine capture would let native 4D Gaussian Splatting spend less capacity on background fitting and improve reconstruction of the turbine and its motion.

The first iteration used a conservative, user-reviewed turbine ROI and strong background-only spatial blur. It did not establish that background complexity was the binding constraint.

## 2. First-iteration setup

- Scene: `turbine_r1_missing_6`, ten cameras and 261 frames per camera.
- ROI: optical-flow/bandpass-derived masks, reviewed and revised through v3. Extra surrounding material was deliberately accepted to avoid missing turbine parts.
- Important ROI property: **the masks are frozen in time**, one fixed mask per camera. The turbine itself is not motion-clamped.
- Preprocessing: Gaussian background blur σ=32 px with a 32 px transition feather; accepted ROI pixels remain raw.
- Dataset validation: all 2,610 derived PNGs have zero protected-foreground pixel changes and >99% background high-frequency-energy reduction.
- Training: full native HexPlane, E1a fixed sidecar timestamps, 15,000 iterations, no motion weights/components/trajectory loss/hard deformation gates.
- R0: `runs/turbine_r1_missing_6_w1_e1a-5c67daa2`.
- R1: `hex_deform_eval/runs/roi_background_r1_bgblur_s32_full`.
- Evaluation: checkpoint-reloaded rendering against the original raw images, with 504 consistently sampled frames across all cameras.

The evaluation is diagnostic, not an independent camera holdout. Projected Gaussian ownership is not occlusion-aware semantic labeling.

## 3. Quantitative findings

### 3.1 Raw-image fit and capacity

| Metric | R0 raw baseline | R1 σ32 background blur | Change |
|---|---:|---:|---:|
| Gaussians | 39,402 | 32,760 | −16.86% |
| Multi-view projected ROI share | 49.996% | 48.697% | −1.299 percentage points |
| Raw full L1 | 0.050923 | 0.069159 | +35.81% |
| Raw ROI L1 | 0.055104 | 0.057913 | +5.10% |
| Raw background L1 | 0.049567 | 0.074243 | +49.78% |
| Raw full PSNR | 20.261 dB | 18.877 dB | −1.384 dB |
| Raw full SSIM | 0.62660 | 0.60254 | −0.02406 |
| Raw ROI PSNR | 19.748 dB | 19.399 dB | −0.349 dB |
| Raw ROI SSIM | 0.62267 | 0.61964 | −0.00303 |
| Raw background PSNR | 20.490 dB | 18.670 dB | −1.820 dB |
| Raw background SSIM | 0.62559 | 0.59325 | −0.03233 |
| Training time from actual progress logs | 30:03 | 34:04 | +13.37% |

The Gaussian population decreased, but ownership did not shift toward the turbine. Foreground error increased modestly, while background error increased substantially. The best interpretation is **approximately the same unresolved reconstruction problem with an intentionally blurred background**, not a useful capacity trade.

### 3.2 Motion diagnostics

| Diagnostic | R0 | R1 |
|---|---:|---:|
| Displacement p50 | 0.00287 | 0.00352 |
| Displacement p90 | 0.00816 | 0.01133 |
| Displacement p99 | 0.02257 | 0.03522 |
| Gini concentration | 0.459 | 0.494 |
| Phase coherence R | 0.953 | 0.909 |
| Background drift ratio | 0.352 | 0.310 |
| Global drift gate | FAIL | FAIL |

R1 produces larger excursions and slightly greater spatial concentration, but lower phase coherence. Background drift is slightly lower, not eliminated and not evidence of physical recovery. R0's existing optical W2 evaluation had zero valid cameras. R1's motion verdict remains `INCONCLUSIVE`.

### 3.3 Runtime correction

The actual progress-log training times were **R0 30:03** and **R1 34:04**. The earlier 24.8-hour figure came from summing `elapsed` fields in `training_curves.json`; those values are not wall-clock durations and must not be used for runtime estimates.

## 4. Interpretation

1. **Spatial blur is not temporal stabilization.** Each frame was blurred independently. Low-frequency changes from people, illumination, exposure, compression, and camera noise remain available for the deformation field to fit.
2. **Raw ROI pixels do not isolate ROI optimization.** Masks differ by camera, so the same 3D structure may be sharp in one view and blurred in another. Blur also creates transition halos and changes occlusion/boundary supervision.
3. **Densification remains global.** R1 lost 6,642 Gaussians without redirecting them toward the turbine. The model can still allocate deformation and fitting effort to the background.
4. **Static detail also carries useful constraints.** Background geometry, texture, and occlusion can support reconstruction. Removing them can degrade rather than merely cheapen fitting.
5. **The central capacity hypothesis is not supported.** More aggressive spatial filtering, including an immediate DoG follow-up, is not the preferred next step.

## 5. Second iteration

The second iteration separates background temporal filtering from longer geometry initialization. These factors must not be changed together without controls.

### 5.1 Background spatial + temporal filtering

Use the accepted frozen ROI v3 without limiting turbine motion. The ROI boundary does not need per-frame stabilization because it is already constant in time.

Candidate preprocessing:

- raw pixels inside the accepted ROI;
- spatial Gaussian background blur comparable to R1 (σ=32 px);
- robust temporal background filtering, starting with a **five-frame temporal median** outside the ROI;
- the same frozen masks and feather rules across all frames;
- explicit inspection for foreground ghosts crossing the ROI boundary and for unintended attenuation of target-band evidence.

The expected effect is reduced temporal background variation, not a required perfectly static background. A temporal median is preferred initially over another spatial-only increase because it directly addresses temporal noise and is robust to outliers.

**Pre-training gate:** provide all-camera raw/processed previews, temporal-extrema comparisons, boundary crops, and a comparison video. Measure foreground identity and foreground/background high-frequency and target-band attenuation. Training requires explicit visual acceptance of the exact candidate frames.

### 5.2 Longer geometry-first initialization

Test whether allowing the scene to become more detailed before motion optimization improves the final result. Compare the existing 500-iteration coarse stage with a longer 3,000-iteration stage, without assuming that longer is necessarily better.

Save and inspect geometry checkpoints at 500, 1,500, and 3,000 iterations before enabling deformation. Watch for time-averaged geometry and biased densification; previous project evidence identifies the static coarse stage as a possible cause of the temporal-mean pose problem.

### 5.3 Experiment matrix

| Arm | Background preprocessing | Coarse stage | Purpose |
|---|---|---:|---|
| R0 | Raw | 500 | Existing baseline |
| R1 | Spatial σ32 | 500 | Completed spatial-blur arm |
| G1 | Raw | 3,000 | Isolate longer geometry initialization |
| T1 | Spatial σ32 + temporal median 5 | 500 | Isolate temporal filtering relative to R1 |
| T2 | Spatial σ32 + temporal median 5 | 3,000 | Combined second iteration |

G1 versus R0 isolates geometry initialization. T1 versus R1 isolates temporal filtering. T2 versus T1 isolates the combined geometry effect. T2 versus G1 isolates filtering under the longer schedule.

All arms must retain identical optimization, timestamps, deformation settings, evaluation frames, and final 15,000-iteration budget. Do not infer success from transformed-image loss.

## 6. Evaluation and stop rules

Repeat the existing raw-scene comparison:

- full/ROI/background L1, PSNR, and SSIM against original raw frames;
- total Gaussians and projected multi-view ROI ownership;
- physical-time displacement percentiles, phase coherence, and background drift;
- raw/render videos and boundary-artifact inspection;
- actual progress-log runtime, never `training_curves.json` elapsed sums.

A promising arm must improve foreground allocation or raw ROI fit without increasing static leakage or producing unacceptable raw-image regression. Larger excursions or a frequency peak alone are not physical recovery. Any promising result requires a second seed and genuinely held-out-camera confirmation before adoption.

Stop a line of investigation when it produces another ambiguous reconstruction with only cosmetic differences. Do not promote it simply because the Gaussian count falls.

## 7. Subsequent model-side work

If the second iteration does not help, move from input filtering to 4DGS itself:

1. motion-weighted loss on raw images without a blur confound;
2. spatially selective deformation regularization rather than globally strong smoothing;
3. Gaussian scale, opacity, pruning, and densification constraints;
4. multi-view-consistent 3D ROI ownership rather than independent 2D masks;
5. shared low-dimensional motion supervision or deformation parameterization;
6. alternative geometry initialization and deformation schedules.

These changes should be evaluated as separate interventions. DoG is not the immediate next recommendation because it again changes the observation without addressing model-side background deformation or motion supervision.

## 8. Existing artifacts

- R0 raw evaluation: `hex_deform_eval/runs/roi_background_r0_eval_v2/`
- R1 raw evaluation: `hex_deform_eval/runs/roi_background_r1_eval/`
- Raw/R0/R1 comparison video: `hex_deform_eval/runs/roi_background_r1_eval/previews/r0_r1_comparison.mp4`
- R1 training and trajectories: `hex_deform_eval/runs/roi_background_r1_bgblur_s32_full/`
- Accepted ROI: `hex_deform_eval/data/turbine_r1_missing_6_roi_v3/`
- Blurred scene: `hex_deform_eval/data/turbine_r1_missing_6_bgblur_s32_v1/`
- First-iteration result: `docs/proposals/hex_deform_eval/23-roi-background-filter-result.md`
