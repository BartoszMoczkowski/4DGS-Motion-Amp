# 24 — Real-turbine segmentation findings and next steps

**Status:** Post-calibration 4DGS baseline validated (`24.78 dB`); segmentation-improvement roadmap drafted  
**Scope:** Canonical post-Stage-0 `turbine_r1_missing_6_undistorted` pipeline (`train.default` → `seg_extract` → `segment.*` → `render.cluster`) and follow-up segmentation/filtering/training experiments

---

## 1. Objective

The original version of this document assumed that native 4D Gaussian Splatting (`~20.3 dB`) could not cleanly reconstruct the real turbine capture and asked whether background blur could rescue a failing 4DGS fit. Stage 0 fixes (lens undistortion, true 360° COLMAP calibration, and strict `offsets.json` synchronization) resolved the underlying 3D/4D reconstruction failure: **the scene now reconstructs cleanly (`24.78 dB` PSNR, `0.753` SSIM) and the physical `5.69 Hz` turbine signal is measurably present in the learned Gaussian trajectories**.

The objective now shifts to **improving motion segmentation and per-part isolation** so that moving turbine components (rotor/housing vs stationary mounting stand, pillow, and room background) separate cleanly for downstream per-part motion amplification.

---

## 2. Pre-calibration context and Stage 0 resolution

Legacy runs R0 (`20.261 dB`) and R1 (`18.877 dB`, documented in full in [`23-roi-background-filter-result.md`](23-roi-background-filter-result.md)) were confounded by three geometric and configuration bugs uncovered after R1:

1. **Copied flat wall-rig poses:** `scripts/prep_real_multipleview.py` defaulted `--colmap-source` to `hand_test_002`, so `turbine_r1_missing_6` inherited `hand_test_002`'s 2×5 wall-rig `sparse_/` poses instead of a 360° camera ring.
2. **Unmodeled radial lens distortion:** Raw `1846.10 px` frames had radial distortion `k1 = -0.2383` that the pinhole 3DGS rasterizer ignored (`_check_intrinsics_distortion` warning added in Stage 0).
3. **Training/eval defaults:** `white_background: true`, `aabb_percentile: 0.0`, and `lambda_dssim: 0.0` distorted regularization, HexPlane normalization, and static opacity convergence.

After undistorting all 2,610 frames to exact `PINHOLE 3200×1800` (`f = 1846.1048 px`), regenerating a 10/10 coplanar 360° COLMAP 4.2.1 `LOMA_B + SIFT/ALIKED` model (`7,329` 3D points, reprojection `p50 = 1.11 px`, ring order `3-2-10-1-4-7-5-6-8-9`, floor-plane `s3/s2 = 0.0131`, `max|h| = 0.0653`), and enabling `white_background: false`, `aabb_percentile: 2.0`, and `lambda_dssim: 0.2`, reconstruction quality jumped by **`+4.52 dB` PSNR** and **`+0.126` SSIM**:

| Stage / Run | Conditions | Eval frames | Gaussians | Mean PSNR | Mean SSIM | Mean L1 | Progress-log wall time |
|---|---|---:|---:|---:|---:|---:|---:|
| **Legacy R0** (`runs/turbine_r1_missing_6_w1_e1a-5c67daa2`) | Raw distorted, `hand_test_002` poses, 15k 4DGS | 504 | 39,402 | 20.261 dB | 0.62660 | 0.050923 | 30:03 |
| **Legacy R1** (`hex_deform_eval/runs/roi_background_r1_bgblur_s32_full`) | σ32 bg blur on distorted frames, `hand_test_002` poses, 15k 4DGS | 504 | 32,760 | 18.877 dB | 0.60254 | 0.069159 | 34:04 |
| **Static v2** (`hex_deform_eval/runs/stage0_static_undistorted_v2`) | PINHOLE undistorted, old poses, 7k static 3DGS | 30 | 159,220 | 20.474 dB | 0.69699 | 0.044952 | 14:43 (`883 s`) |
| **Static v3** (`hex_deform_eval/runs/stage0_static_undistorted_v3`) | PINHOLE undistorted, regenerated 360° poses, 7k static 3DGS | 30 | 159,205 | 24.023 dB | 0.74469 | 0.028546 | 15:24 (`924 s`) |
| **New 4DGS Baseline `B0_u`** (`runs/turbine_r1_missing_6_undistorted_baseline-abe243ce`) | PINHOLE undistorted, regenerated 360° poses, strict `offsets.json`, `white_bg=false`, `aabb_p=2.0`, `lambda_dssim=0.2`, 15k 4DGS | 30 | 162,728 | **24.783 dB** | **0.75251** | **0.026143** | 35:39 (`2139 s` loop / `2232 s` stage) |

Every individual camera improved from Static v3 (7k) to `B0_u` (15k 4DGS), from `+0.03 dB` (`cam08`: `23.12 → 23.15`) up to `+1.85 dB` (`cam07`: `25.01 → 26.86`), with `opacity p50 = 0.993`. Remaining visual error in `eval_15k` sheets concentrates primarily on the spinning fan blades inside the turbine intake (`cam01`, `cam09`) and fine cabinet-mesh moire rather than global scene geometry.

---

## 3. New baseline segmentation and spectral-spatial diagnosis (`B0_u`)

Running `seg_extract.default` (`n_times = 261`, matching the 261-frame clip), `segment.rigid`, `segment.rigid2`, and `render.cluster` on `B0_u` reveals why default segmentation still fails despite clean reconstruction:

### 3.1 Spatial & spectral breakdown of learned trajectories

Over all `162,728` Gaussians (`150,754` active with `opacity >= 0.1`, `92.6%`), global statistics look slow and incoherent (`max_disp p50 = 0.00187`, `p90 = 0.01150`, `p99 = 0.05252`; global dominant FFT bin `1` ≈ `0.077 Hz`; top-10% mover phase coherence `R = 0.275`). Partitioning active Gaussians by distance from the camera-ring center (`r_ring ≈ 3.516`) shows **two completely different regimes**:

| 3D Zone (distance from ring center) | Active Gaussians | Share | `max_disp` (`p50` / `p90` / `p99`) | `< 1 Hz` energy | `1–4 Hz` energy | `>= 4 Hz` energy | Top FFT peaks | `segment.rigid` clusters present |
|---|---:|---:|---|---:|---:|---:|---|---:|
| **Inner** (`< 2.2 u`, turbine + pillow) | 29,483 | 19.6% | 0.00203 / 0.00605 / 0.00976 | 5.8% | 10.3% | **83.9%** | **5.67 Hz (40.2%), 5.75 Hz (24.0%), 5.82 Hz (5.3%)** | 6 (`29,280` = 99.3% in `label=0`) |
| **Mid** (`2.2–4.5 u`, floor + cameras) | 15,203 | 10.1% | 0.00090 / 0.00615 / 0.01859 | 30.5% | 32.0% | 37.5% | 5.67 Hz (13.7%), 0.08 Hz (11.0%), 5.75 Hz (8.7%) | 22 (`13,712` in `label=0`) |
| **Outer** (`>= 4.5 u`, room walls/desk) | 106,068 | **70.4%** | 0.00200 / **0.01469 / 0.05933** | **58.5%** | 30.5% | 10.9% | **0.08 Hz (29.9%), 0.15 Hz (7.6%), 0.23 Hz (4.9%)** | **306** (`label=11`: 20,479; `label=16`: 8,469; ...) |

### 3.2 Baseline segmentation outcomes (`B0_u`)

- **`segment.rigid`:** Produced `322` clusters (`150,754` kept points, `11,974` floaters dropped, `739,915 / 1,166,250` edges kept, threshold `0.000389`). In `runs/turbine_r1_missing_6_undistorted_baseline-abe243ce/cluster_video.mp4`, virtually the entire turbine + base + pillow + foreground floor merged into **one blue blob (`label=0`, `43,040` points = 28.55%, `disp_p50 = 0.00149`)**, while the outer room fractured into **306+ background shards**.
- **`segment.rigid2`:** Produced `230` clusters (`label=0` merged `75,389` points = 50.01%), with `drive_freq_used = 1` (`0.08 Hz` slow background drift instead of bin `74` ≈ `5.69 Hz`).
- **`segment.kabsch`:** Default `fps_subsample = 0` performs un-subsampled BIC sweeps over `k_range = [2, 200]` on `(150754, 261, 3)` trajectories, which timed out/exceeded `> 7 min` on CPU; requires either ROI pruning or `fps_subsample` before use at this scale.

### 3.3 Root bottlenecks limiting segmentation now

1. **Global threshold & auto-frequency poisoning:** Because `70.4%` of active Gaussians lie in the outer room with `~6×` higher `p99` drift concentrated at `0.08–0.31 Hz`, global Otsu/rigidity thresholds calibrate to room drift (`segment.rigid`) and global dominant-frequency selection locks onto bin `1` (`0.08 Hz` in `segment.rigid2`), filtering *out* the real `5.69 Hz` signal inside the turbine.
2. **HexPlane spatial voxel starvation:** Even with `aabb_percentile: 2.0`, outer walls stretch the `2–98%` bounding box to `13.77 × 9.17 × 18.30 u` (`[-8.93, -8.39, -9.27]` to `[4.84, 0.78, 9.03]`). At `64³` spatial resolution, each HexPlane voxel is `~0.215 × 0.143 × 0.286 u`, leaving the turbine spanned by too few spatial grid cells to cleanly separate moving blades/shroud from the stationary stand and pillow.
3. **Unfiltered background temporal noise:** Low-frequency background variation (person movement in `cam01`/`cam04`, lighting/exposure shifts, cabinet mesh moire) drives outer-room deformation and consumes both Gaussian capacity (`70.4%`) and regularizer slack.
4. **15k training budget & 500-iter coarse stage:** `15,000` iterations across `2,610` camera-frame pairs visits each view `~5.7` times total (`~3.8` times after annealing at iter 3,000), limiting both high-frequency foreground motion amplitude and fine background convergence.

---

## 4. Segmentation-improvement roadmap

```mermaid
flowchart LR
    B0["B0_u: New 15k 4DGS Baseline<br/>(24.78 dB, 5.69 Hz signal inside turbine)"]
    PA["Phase A: Zero-Retrain 3D ROI & Freq Segmentation<br/>(S1: motion_gate @ bin 74 / mask_lift,<br/>S2: rigid2 @ drive_freq=74 + ROI,<br/>S3: ROI-scoped rigid / multicut / kabsch-FPS)"]
    PB["Phase B: Undistorted ROI Input Filtering<br/>(ROI v3 PINHOLE remap + QA -> T1_u:<br/>sigma32 spatial blur + 5-frame temporal median)"]
    PC["Phase C: Training Budget & HexPlane Focus<br/>(G1_u: 3k coarse init, L1_u: 30k iters,<br/>H1_u: 3D ROI HexPlane AABB, T2_u: combined)"]
    AMP["Per-Part Motion Amplification<br/>(amp.default on isolated turbine parts)"]

    B0 --> PA
    PA --> PB
    PA --> PC
    PB --> PC
    PC --> AMP
```

Because segmentation + `render.cluster` runs in seconds/minutes compared to 35–70 min 4DGS training, **Phase A runs first with zero retraining to establish clean segmentation baselines on `B0_u`, and the same segmentation suite (`S1–S3`) is then applied uniformly to every Phase B/C training arm**.

### 4.1 Phase A — Zero-retrain 3D ROI & frequency-targeted segmentation on `B0_u`

Isolate what can be solved purely in the segmentation stage using the existing `B0_u` checkpoint and `trajectories.npz`:

- **`S1` — 3D ROI isolation (`roi.motion_gate` vs `roi.mask_lift`):**
  - Test `roi.motion_gate` with `drive_freq = 74` (cycles/clip corresponding to `~5.69 Hz` over `261` frames at `20.004 Hz`, `harmonics = 3`, plus k-NN dilation & rigidity readmission) to strip outer-room `-2` static background (`70.4%` of Gaussians).
  - Compare against `roi.mask_lift` using an **undistorted** copy of `turbine_r1_missing_6_roi_v3` masks (warped into PINHOLE pixel coordinates).
- **`S2` — Frequency-targeted calibrated rigidity (`segment.rigid2`):**
  - Run `segment.rigid2` restricted to the 3D ROI with `drive_freq = 74` and `denoise = true`, eliminating the bin-1 (`0.08 Hz`) lock so rigidity edge cutting acts on the `5.69 Hz` turbine band rather than room drift.
  - Evaluate both `partition = components` and `partition = spectral`, tuning `z_thresh` and `k` against multi-view `render.cluster` overlays (`cam01`, `cam05`, `cam09`).
- **`S3` — Alternative ROI-scoped segmenters (`rigid`, `multicut`, `kabsch`):**
  - Run `segment.rigid` strictly inside the 3D ROI so edge thresholds calibrate to foreground variance rather than outer walls.
  - Run `segment.multicut` (motion + appearance fusion) and `segment.kabsch` with `fps_subsample` enabled (`4,000–8,000` points, propagated via q-NN inside the ROI so BIC search runs quickly on CPU).

### 4.2 Phase B — Undistorted ROI background blur + temporal filtering (`T1_u`)

Re-test background simplification now that 360° poses and PINHOLE geometry are exact:

- **Pre-training ROI undistortion & visual gate (mandatory):**
  - `turbine_r1_missing_6_roi_v3` masks were authored on the *distorted* `k1 = -0.2383` frames. Warp all 10 frozen masks through the exact PINHOLE remap in `hex_deform_eval/undistort_scene.py`, generate overlay previews across `cam01..cam10`, and obtain visual acceptance confirming zero turbine clipping before generating filtered frames.
- **`T1_u` — Spatial σ32 + 5-frame temporal median outside ROI (15k):**
  - Inside the undistorted frozen ROI: raw PINHOLE undistorted pixels (`frame_XXXXX.jpg`).
  - Outside the ROI: Gaussian blur `σ = 32 px` + five-frame temporal median filter (32 px feather), preserving `offsets.json` and the regenerated 360° `sparse_/`.
  - Include pre-training visual inspection (raw vs processed frames, temporal extrema, boundary crops, comparison video, and target-band attenuation check) so background artifacts are caught prior to GPU training.

### 4.3 Phase C — Training budget, geometry-first coarse init & HexPlane AABB focusing

Separate training-side bottlenecks one factor at a time under the same undistorted scene, `offsets.json`, `white_background: false`, and `lambda_dssim: 0.2`:

- **`G1_u` — Longer geometry-first coarse initialization (`coarse_iterations: 3000`, `15k` total):**
  - Save and inspect geometry checkpoints at `500`, `1,500`, `3,000`, and `15,000` iterations to verify whether sharper initial canonical turbine geometry improves fine-stage part separation without baking a blurred temporal mean.
- **`L1_u` — Longer training (`iterations: 30000`, saving `15k` and `30k`):**
  - Test a `30,000`-iteration budget (~70 min on RTX 3090, with scaled `densify_until_iter`, `position_lr_max_steps`, and regularizer anneal window) to measure whether doubling per-frame visits (`~5.7 → ~11.5`) raises `5.69 Hz` turbine displacement amplitude, sharpens rotating blade geometry, and yields cleaner segmentation at `30k` vs `15k`.
- **`H1_u` — 3D ROI-focused HexPlane AABB (15k):**
  - Use the lifted/gated 3D turbine bounding box (`roi_bbox` / `use_roi_voxels` with dilated turbine bounds instead of the `13.8 × 9.2 × 18.3 u` room box) so the `64³` HexPlane spatial grid focuses on the turbine (`~0.03–0.05 u/voxel` instead of `~0.22 u/voxel`) while keeping outer-room Gaussians static (`no deformation` outside ROI). Directly tests the spatial resolution starvation bottleneck without any blur confound.
- **`T2_u` — Combined winner (best Phase B filter + best Phase C schedule/AABB):**
  - Run only if Phase B and Phase C identify genuine, complementary gains over `B0_u`.

### 4.4 Experiment matrix

| Arm | Input data | Coarse / Total iters | Deformation / HexPlane | Segmentation | Factor isolated | Est. GPU time |
|---|---|---:|---|---|---|---|
| **`B0_u`** | Raw undistorted | 500 / 15k | Full room (`aabb_p=2.0`) | Default `rigid` / `rigid2` | Completed canonical baseline (`24.78 dB`) | Done (`35m39s`) |
| **`S1–S3`** | Reuses `B0_u` | — | Reuses `B0_u` | `motion_gate` / `mask_lift` (`74` cyc) + `rigid2`/`rigid`/`multicut`/`kabsch` | Pure segmentation + frequency + ROI gating | `< 2 min` CPU |
| **`T1_u`** | Undistorted ROI + σ32 blur + 5-frame temporal median | 500 / 15k | Full room (`aabb_p=2.0`) | Full suite `S1–S3` | Background spatial+temporal stabilization on 360° poses | ~36 min |
| **`G1_u`** | Raw undistorted | **3,000** / 15k | Full room (`aabb_p=2.0`) | Full suite `S1–S3` | Longer coarse geometry initialization | ~36 min |
| **`L1_u`** | Raw undistorted | 500 / **30k** | Full room (`aabb_p=2.0`) | Full suite `S1–S3` @ 15k & 30k | Doubled training budget (~11.5 passes/frame) | ~70 min |
| **`H1_u`** | Raw undistorted | 500 / 15k | **3D turbine ROI AABB** (`roi_bbox` / `use_roi_voxels`) | Full suite `S1–S3` | HexPlane spatial resolution (~5× finer voxels on turbine) | ~35 min |
| **`T2_u`** | Best filtered (if `T1_u` wins) | Best of `G1_u`/`L1_u` | Best of `B0_u`/`H1_u` | Full suite `S1–S3` | Combined filter + training/HexPlane winner | ~36–70 min |

---

## 5. Evaluation contract and stop rules

Every arm must be evaluated against the **original raw undistorted frames** (never solely on blurred/filtered targets) and checked on **segmentation & motion quality first, plus image-fit non-regression**:

1. **Spatial motion isolation:** Inner (`< 2.2 u`) vs outer (`>= 4.5 u`) active Gaussian share, `< 1 Hz` drift ratio (`outer p90 / inner p90`), and background cluster count / background leakage in multi-view `render.cluster`.
2. **Target-band (`5.69 Hz`) signal quality:** Band energy share (`>= 4 Hz` and bins around `5.69 Hz`), inner `max_disp` percentiles (`p50`, `p90`, `p99`), and top-mover phase coherence `R`.
3. **Foreground part separation (visual + structural):** Multi-view `cluster_video.mp4` / keyframes across `cam01`, `cam05`, and `cam09` verifying whether static stand/pillow, housing/shroud, and rotor separate into coherent rigid components rather than collapsing into 1 merged blob or fracturing into noisy shards.
4. **Raw undistorted image fit:** Full and ROI L1, PSNR, and SSIM (including per-camera deltas vs `B0_u`'s `24.78 dB` / `0.753` SSIM). Any promising arm must maintain or improve ROI fidelity without severe regression or floating artifacts.
5. **Runtime accounting:** Always record actual progress-log / `logs/train.log` wall-clock duration, never `training_curves.json` summed `elapsed` fields.

**Validation & stop rules:**
- Any arm with filtered input (`T1_u`, `T2_u`) requires explicit visual acceptance of the undistorted ROI masks and candidate filtered frames before GPU training begins.
- Promote a training/HexPlane change only after confirming consistency across a second seed and held-out camera views.
- Abandon an intervention if it produces only cosmetic Gaussian-count or L1 trade-offs without improving foreground part separation or `5.69 Hz` motion localization.

---

## 6. Existing artifacts

- **Calibrated undistorted dataset:** `data/multipleview/turbine_r1_missing_6_undistorted/` (2,610 PINHOLE frames, `offsets.json`, regenerated 360° `sparse_/`, `points3D_multipleview.ply`, `poses_bounds_multipleview.npy`)
- **COLMAP 4.2.1 `LOMA_B + SIFT/ALIKED` calibration:** `hex_deform_eval/runs/stage0_colmap_regen/sparse_final/` and `previews/camera_ring_topdown_final.png`
- **Static undistorted sanity baselines:** `hex_deform_eval/runs/stage0_static_undistorted_v2_eval/` (`20.47 dB`, old poses) and `hex_deform_eval/runs/stage0_static_undistorted_v3_eval/` (`24.02 dB`, 360° poses)
- **New canonical 15k 4DGS + segmentation baseline (`B0_u`):**
  - Preset: `orchestrator/pipeline/config/presets/turbine_r1_missing_6_undistorted_baseline.yaml`
  - Run tree: `runs/turbine_r1_missing_6_undistorted_baseline-abe243ce/` (`manifest.json`, `trajectories.npz`, `segmentation_rigid.npz`, `segmentation_rigid2.npz`, `cluster_video.mp4`, `eval_15k/eval_summary.json`, `eval_15k/previews/`)
- **Preserved legacy R0/R1 & ROI v3 artifacts:**
  - R0/R1 report: `docs/proposals/hex_deform_eval/23-roi-background-filter-result.md`
  - R0 evaluation: `hex_deform_eval/runs/roi_background_r0_eval_v2/` (`runs/turbine_r1_missing_6_w1_e1a-5c67daa2/`)
  - R1 training & eval: `hex_deform_eval/runs/roi_background_r1_bgblur_s32_full/`, `hex_deform_eval/runs/roi_background_r1_eval/`
  - Distorted ROI v3 masks: `hex_deform_eval/data/turbine_r1_missing_6_roi_v3/`
