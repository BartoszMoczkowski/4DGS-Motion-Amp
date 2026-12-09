# 25 — Post-calibration DoG/Sobel filter retest & L1_u Step 3 validation

**Status:** COMPLETE — DoG/Sobel auxiliary losses rejected on post-calibration 4DGS; `L1_u` (`30k` + `deform_roi_bbox`) confirmed across seeds (`6666`/`6667`); held-out camera test (`cam04`/`cam09`) confirms 3D motion stability and documents sparse-ring novel-view limits.  
**Scope:** Real-turbine post-calibration `turbine_r1_missing_6_undistorted` pipeline (`train.default → seg_extract.default → segment.rigid → eval_undistorted_arm.py`).

---

## 1. Objective

Following the post-calibration Stage 0 fix (`24.78 dB` baseline `B0_u`) and Phase C's `H1_u` (`deform_roi_bbox`, 15k) and `L1_u` (`deform_roi_bbox`, 30k) gains, this campaign ran two parallel evaluations:

1. **Post-calibration DoG & Sobel filter-loss retest:** Re-test whether differentiable image-space Difference-of-Gaussians (`dog`) or Sobel gradient (`sobel`) auxiliary losses (`lambda_filter = 0.2`, fine stage only, target-detached per-channel RMS normalization) improve raw/ROI reconstruction or `5.69 Hz` turbine motion recovery once 360° poses and lens distortion are fixed.
2. **Step 3 promotion validation for `L1_u` (per doc 24 §5):**
   - **Second-seed confirmation:** `L1_u` (`30k` + `deform_roi_bbox`) with `train.seed = 6667`.
   - **Held-out camera confirmation:** `L1_u` (`30k` + `deform_roi_bbox`) with `model.holdout_cameras = ["cam04", "cam09"]` excluded from `split="train"` and evaluated across all 10 cameras.

---

## 2. Implementation summary

- Added differentiable filter-loss module [`core/utils/filter_loss.py`](../../../core/utils/filter_loss.py) (`dog`, `sobel`/`gradient`, `filterbank`, `gaussian1`, `gaussian2`) with target-detached per-channel RMS normalization.
- Wired `optim.filter_loss_arm`, `optim.lambda_filter`, `optim.filter_loss_fine_only`, `train.seed` (`--seed`, default `6666`), and `model.holdout_cameras` across `core/` and `orchestrator/` (both `core/train.py` and `orchestrator/pipeline/vendored/cuda/train.py` kept in sync).
- Added unit tests in [`hex_deform_eval/tests/test_filter_loss_and_controls.py`](../../../hex_deform_eval/tests/test_filter_loss_and_controls.py) (23 tests + 12 orchestrator config tests passing).
- Added unified raw/ROI/held-out + `5.69 Hz` motion evaluator [`hex_deform_eval/eval_undistorted_arm.py`](../../../hex_deform_eval/eval_undistorted_arm.py).
- Created 4 presets under `orchestrator/pipeline/config/presets/`:
  - `turbine_r1_missing_6_undistorted_h1u_dog.yaml`
  - `turbine_r1_missing_6_undistorted_h1u_sobel.yaml`
  - `turbine_r1_missing_6_undistorted_l1u_seed6667.yaml`
  - `turbine_r1_missing_6_undistorted_l1u_holdout.yaml`

---

## 3. Results

All arms were evaluated on the same 30 raw undistorted frames (`frame_indices = (0, 130, 260)` across `cam01..cam10`) using the undistorted ROI v3 masks (`hex_deform_eval/data/turbine_r1_missing_6_undistorted_roi_v3/roi_masks/`).

| Arm | Run ID | Iters | Wall time | Gaussians | Full PSNR | ROI PSNR | ROI SSIM | Inner `5.69 Hz` share | Inner `rms569 p90` | Outer drift ratio | Phase `R` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0_u` baseline** | `...baseline-abe243ce` | 15k | 35m39s | 162,728 | 24.78 dB | 23.71 dB | 0.7305 | 0.736 | 0.00208 | 2.430 | 0.966 |
| **`H1_u` baseline** | `...h1u-5e55e25b` | 15k | 34m34s | 154,521 | 24.84 dB | 23.73 dB | 0.7296 | 0.532 | 0.00225 | 0.000 | — |
| **`H1_u + DoG`** (`λ=0.2`) | `...h1u_dog-52f793ca` | 15k | 37m54s | 157,011 | 24.33 dB (`-0.51`) | 23.26 dB (`-0.47`) | 0.7250 | 0.374 | 0.00221 | 0.003 | 0.868 |
| **`H1_u + Sobel`** (`λ=0.2`) | `...h1u_sobel-29b53ea1` | 15k | 34m49s | 159,685 | 24.35 dB (`-0.49`) | 23.33 dB (`-0.40`) | 0.7264 | 0.401 | 0.00215 | 0.003 | 0.896 |
| **`L1_u` (seed 6666)** | `...l1u-98675757` | 30k | ~60m | 160,696 | **25.82 dB** | **24.72 dB** | **0.7413** | 0.532 | 0.00246 | 0.000 | — |
| **`L1_u` (seed 6667)** | `...l1u_seed6667-12435a05` | 30k | 59m59s | 159,051 | **25.60 dB** | **24.54 dB** | **0.7403** | 0.454 | 0.00238 | 0.003 | **0.901** |
| **`L1_u` holdout (all 10)** | `...l1u_holdout-f5b75dd0` | 30k | 59m59s | 153,539 | 23.06 dB | 22.09 dB | 0.6815 | 0.402 | **0.00266** | 0.003 | 0.872 |

### Held-out camera split (`L1_u holdout`, `cam04` & `cam09` excluded from train)

| Subset | Full L1 | Full PSNR | Full SSIM | ROI L1 | ROI PSNR | ROI SSIM |
|---|---:|---:|---:|---:|---:|---:|
| **Seen 8 train cameras** | 0.02238 | **26.22 dB** | 0.7678 | 0.02635 | **25.24 dB** | 0.7513 |
| **Held-out 2 cameras (`cam04`, `cam09`)** | 0.22639 | 10.40 dB | 0.4603 | 0.25177 | 9.50 dB | 0.4023 |
| — `cam04` (held out) | 0.27004 | 8.80 dB | 0.4528 | 0.29411 | 7.94 dB | 0.3882 |
| — `cam09` (held out) | 0.18275 | 12.00 dB | 0.4678 | 0.20944 | 11.05 dB | 0.4163 |

---

## 4. Verdicts & practical takeaways

1. **DoG & Sobel filter-loss retest — REJECTED:**
   - Even after fixing 360° COLMAP calibration, PINHOLE undistortion, and focusing HexPlane on the turbine (`deform_roi_bbox`), adding auxiliary DoG or Sobel loss (`λ=0.2`) **degrades raw/ROI PSNR by `0.40–0.51 dB`** and **reduces `5.69 Hz` inner band energy share** (`0.532 → 0.374` for DoG, `0.401` for Sobel) and `rms569_p90` (`0.00225 → 0.00221 / 0.00215`).
   - Sobel outperforms DoG slightly (`+0.07 dB` ROI, higher `5.69 Hz` share and phase coherence `0.896 vs 0.868`), but neither improves over plain `L1 + 0.2 DSSIM`. Do not adopt into production.

2. **`L1_u` (`30k` + `deform_roi_bbox`) second-seed confirmation — PASS:**
   - `seed=6667` cleanly replicates `seed=6666`: `25.60 dB` full / `24.54 dB` ROI PSNR (`+0.82 / +0.83 dB` over `B0_u`), `0.7403` ROI SSIM, near-zero outer-room drift (`0.003`), elevated `5.69 Hz` inner displacement (`rms569_p90 = 0.00238`), and strong phase coherence (`R = 0.901`).

3. **`L1_u` held-out camera confirmation — 3D motion robust, sparse-ring novel view limited:**
   - Dropping `cam04` and `cam09` from the 10-camera 360° ring leaves ~72° angular gaps, causing novel-view synthesis on the 2 unseen cameras to drop to `10.40 dB` (`cam04: 8.80 dB`, `cam09: 12.00 dB`) while seen cameras overfit slightly higher (`26.22 dB`).
   - Crucially, **3D `5.69 Hz` motion localization remains robust even with 8 cameras** (`rms569_p90 = 0.00266`, `outer_drift_ratio = 0.003`, `R = 0.872`).
   - **Operational takeaway:** Train production `L1_u` models on all 10 cameras, and render downstream per-part motion-amplified videos from calibrated camera viewpoints (or small baselines near them).

---

## 5. Artifacts

- `runs/turbine_r1_missing_6_undistorted_h1u_dog-52f793ca/eval_15k/eval_arm_summary.json`
- `runs/turbine_r1_missing_6_undistorted_h1u_sobel-29b53ea1/eval_15k/eval_arm_summary.json`
- `runs/turbine_r1_missing_6_undistorted_l1u_seed6667-12435a05/eval_30k/eval_arm_summary.json`
- `runs/turbine_r1_missing_6_undistorted_l1u_holdout-f5b75dd0/eval_30k/eval_arm_summary.json`
