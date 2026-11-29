# 21 — Motion/segmentation image-filter benchmark

**Status:** complete — no image filter passes synthetic motion recovery or the real per-track gate; dense modal analysis remains the justified next direction

## Objective and scope

Test whether deterministic image transformations improve **motion recovery and moving/static segmentation**, without using color, contrast, PSNR, or visual quality as acceptance criteria. Evaluate the accepted synthetic scene and real `turbine_r1_missing_6` independently, then add an H.265-degraded synthetic control matching the real encoding regime.

This is an observation/measurement benchmark, not a 4DGS retraining result. No filter is promoted to production training.

## Fixed filter arms

Implemented in `hex_deform_eval/image_filters.py`:

- `raw`: grayscale identity;
- `gaussian1` / `gaussian2`: Gaussian spatial low-pass, σ = 1 / 2 px;
- `median5`: 5×5 median;
- `bilateral`: 9 px diameter, color σ = 25, spatial σ = 5;
- `dog`: fixed difference of Gaussian σ = 1 and 2, scaled and offset without per-frame normalization;
- `clahe`: clip limit 2, 8×8 tiles;
- `gradient`: Sobel gradient magnitude with fixed scaling.

The same parameters and frames are used for every camera and scene. No temporal band-pass is applied before R² scoring, because doing so would inflate the target-frequency fit by construction.

## Shared protocol

`hex_deform_eval/filter_benchmark.py` runs fixed-template tracking and the existing exact-time, full-sequence/split-window analysis through `real_observability.py`.

- Real views: cam01, cam05, cam09, 261 frames, 40 moving-ROI and 40 static candidates per view.
- Synthetic views: cam03, cam05, cam09, cam10, 164 frames, spanning different projected amplitudes and viewing directions.
- Synthetic tracking starts from 40 randomly selected but fixed GT housing and 40 static dense-reference tracks per view. Each measured track is compared with its **own exact GT projected complex phasor**, avoiding center-projection and PCA-sign approximations.
- Synthetic recovery uses complex gain amplitude, phase, and static leakage. Sparse moving/static segmentation is scored by sensitivity, specificity, and balanced accuracy.
- Real evaluation uses moving-track repeatability, static stability/leakage, and multi-patch phase coherence; it makes no GT physical claim.

An exact-input GT control passes with amplitude ratio 1.0 and zero phase error. The full local suite passes after the benchmark changes.

## Original synthetic results

| Filter | Median amplitude ratio | Median phase error | Median GT R² | Recovery cameras | Moving valid / 160 | Static valid / 160 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.430 | 38.20° | 0.094 | 0 | 15 | 100 | 0.359 |
| gaussian1 | 0.290 | 47.75° | 0.048 | 0 | 11 | 105 | 0.362 |
| gaussian2 | 0.217 | 54.18° | 0.045 | 0 | 8 | 111 | 0.372 |
| median5 | 0.435 | 33.64° | 0.065 | 0 | 14 | 108 | **0.381** |
| bilateral | 0.304 | 53.59° | 0.042 | 0 | 13 | 108 | 0.378 |
| dog | 0.388 | 40.54° | 0.071 | 0 | **19** | 55 | 0.231 |
| clahe | 0.216 | 49.32° | 0.086 | 0 | 14 | 83 | 0.303 |
| gradient | 0.434 | 45.90° | 0.106 | 0 | **33** | 55 | 0.275 |

No arm passes recovery in any view. Gradient increases moving detections but causes severe static rejection/leakage and lower balanced accuracy. Median has the best balanced accuracy and slightly lower phase error than raw, but its R² and amplitude recovery do not support physical supervision.

## Real results

| Filter | Moving valid / 120 | Static valid / 120 | Static leakage | Median R² | Median amplitude | Passing cameras |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0 | 120 | 0 | 0.321 | 0.846 px | 0 |
| gaussian1 | 0 | 120 | 0 | 0.395 | 1.044 px | 0 |
| gaussian2 | 0 | 120 | 0 | **0.440** | 1.661 px | 0 |
| median5 | 0 | 120 | 0 | 0.389 | 0.976 px | 0 |
| bilateral | 0 | 120 | 0 | 0.323 | 0.846 px | 0 |
| dog | 0 | 120 | 0 | 0.174 | 0.416 px | 0 |
| clahe | 0 | 120 | 0 | 0.249 | 0.801 px | 0 |
| gradient | 0 | 120 | 0 | 0.354 | 0.877 px | 0 |

Gaussian2 raises the median R², especially in cam09 (0.105 → 0.445), but maximum per-camera R² remains below 0.50 and no full/split-window track passes. Increased fitted amplitude is not interpreted as improvement without GT.

A separate all-patch diagnostic, not a gate, computes phase coherence from fixed image-axis phasors rather than sign-ambiguous PCA axes. Mean x/y coherence changes from **0.732/0.153 (raw)** to **0.891/0.330 (Gaussian2)**. This is evidence that smoothing can improve collective real-signal consistency while individual tracks remain inadequate. It motivates dense modal aggregation, not threshold relaxation.

## Matched H.265-degraded synthetic control

`hex_deform_eval/synthetic_degradation.py` encodes the accepted synthetic images as H.265 Main, 3200×1800, YUV 4:2:0, approximately 4.24 Mbps, GOP 40 at the original FPS, then decodes to lossless PNG. This matches the real stream's main compression parameters while preserving the GT track identities.

| Filter | Median amplitude ratio | Median phase error | Median GT R² | Recovery cameras | Moving valid / 160 | Static valid / 160 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.315 | 45.97° | 0.089 | 0 | 15 | 107 | **0.381** |
| gaussian1 | 0.309 | 42.70° | 0.087 | 0 | 10 | 108 | 0.369 |
| gaussian2 | 0.255 | 44.25° | 0.063 | 0 | 5 | 109 | 0.356 |
| median5 | 0.311 | 44.54° | 0.090 | 0 | 14 | 107 | 0.378 |
| gradient | **0.397** | **21.03°** | **0.108** | 0 | **21** | 67 | 0.275 |

Gradient improves several motion statistics under H.265 but still passes no recovery gate and substantially reduces static specificity. Gaussian and median filtering do not repair compression-related discovery. Real and synthetic scenes therefore do show different local responses, but neither supports a generic preprocessing winner.

## Decision

1. **Do not replace the pipeline input with any tested filter.** None improves motion and segmentation together to an accepted level.
2. **Do not train C4 on filtered tracks from this sweep.** Real moving-track count remains zero and synthetic recovery fails throughout.
3. **Keep tracking optional.** The next experiment should extract dense complex phase/phasor maps and evaluate spatially coherent modal segmentation, with Gaussian2 retained only as a candidate preprocessing arm for comparison.
4. Preserve raw captures and exact timestamps. Evaluate any future temporal filter on independent raw/held-out evidence and static/off-band controls, not on its own band-passed R².
5. Compression capture improvements (8192 kbps, standard codec, lossless PNG extraction) remain independently justified even though post-hoc spatial filtering did not solve recovery.

## Artifacts

- Original synthetic: `hex_deform_eval/runs/filter_benchmark_synthetic/`
- Real: `hex_deform_eval/runs/filter_benchmark_real/`
- H.265 derivative: `hex_deform_eval/runs/w11_s1_v4_h265_4240k/`
- H.265 synthetic benchmark: `hex_deform_eval/runs/filter_benchmark_synthetic_h265/`
