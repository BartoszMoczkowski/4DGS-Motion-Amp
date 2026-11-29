# 22 — End-to-end filtered-loss experiment

**Status:** COMPLETE — no production filter adopted; only weak held-out improvement from filterbank, insufficient for physical recovery

## Scope

This experiment tests whether image-space filtering improves **4DGS motion recovery and soft Gaussian segmentation**. It does not use a sparse-track gate, GT motion supervision, GT membership supervision, or trajectory reprojection supervision.

The same transform is applied to the rendered and observed image:

\[
\mathcal L_F = \lVert F(R_\theta)-F(I)\rVert_1.
\]

Arms: raw grayscale, Gaussian σ=1, Gaussian σ=2, difference-of-Gaussians, signed Sobel-x/y, and a Gaussian/DoG/Sobel filter bank. Per-camera channel scales are computed once from observed images and frozen before training.

## Controlled model

- One shared Fourier translation at 5.690745 Hz, one harmonic, fixed frequency.
- One soft Gaussian responsibility plus null.
- Frozen canonical population, appearance, timing, and deformation weights.
- No densification, pruning, higher harmonics, split/merge, or learnable offsets.
- GT files are read only after training by the evaluator.

## Baseline correction found during smoke

The initial component-only path reproduced the synthetic C2 baseline but discarded a necessary real E1a observation correction, producing 7.8 dB real rendering. The corrected controlled path retains the baseline residual **frozen** as a fixed observation term and optimizes only the new shared component and responsibilities. Evaluation exports the combined baseline-plus-component trajectory.

The corrected smoke reproduces:

- C2 synthetic amplitude ratio approximately 0.763 before meaningful fine-tuning;
- real rendering approximately 20.4 dB rather than 7.8 dB;
- finite, nonzero motion/responsibility updates and successful checkpoint reload on synthetic and real scenes.

This correction is identical across every arm and is recorded in each resolved run configuration.

## Data

- Original accepted W11 v4 full 164-frame, ten-camera synthetic scene.
- Matched full ten-camera H.265 Main derivative at approximately 4.24 Mbps, GOP 40, YUV 4:2:0, decoded to PNG.
- Real `turbine_r1_missing_6`, all 261 frames and ten cameras, fixed-sidecar-time E1a baseline.

## Verification status

- 33 isolated `hex_deform_eval` tests pass.
- 50 combined relevant tests pass after the loss, trainer, evaluator, and JPG/PNG loader changes.
- Lazy frame indexing avoids materializing all full-resolution images in host memory.
- Evaluation is self-contained in the CUDA image and checks checkpoint-reloaded rendering.

## Primary results (seed 6666)

All 18 primary runs and evaluations completed. No synthetic arm passes recovery or segmentation, and every real arm slightly worsens the raw-image fit relative to the frozen baseline.

| Arm | Original amplitude / ARI | H.265 amplitude / ARI | Real support / static leakage / raw-fit delta |
|---|---|---|---|
| raw | 0.752 / 0.003 | 0.745 / 0.004 | 477 / 0.194 / -6.4e-6 |
| gaussian1 | 0.746 / 0.004 | 0.748 / 0.003 | 424 / 0.215 / -5.8e-6 |
| gaussian2 | 0.750 / 0.004 | 0.747 / 0.004 | 424 / 0.202 / -6.8e-6 |
| dog | 0.753 / 0.024 | 0.752 / 0.025 | 1097 / 0.192 / -5.33e-5 |
| gradient | 0.749 / 0.023 | 0.745 / 0.023 | 704 / 0.193 / -8.0e-6 |
| filterbank | 0.750 / 0.017 | 0.753 / 0.021 | 886 / 0.186 / -6.7e-6 |

`dog` has the strongest sparse segmentation/support statistics; `filterbank` has the best real static-leakage balance. These are weak relative candidates only, not successful results. Seed-6667 and held-out-camera confirmations use `raw`, `dog`, and `filterbank` to avoid selecting an arm solely from one seed.

## Cross-seed results (seed 6667)

All nine cross-seed runs completed after one CUDA interruption and checkpoint resume.

| Arm | Original amplitude / ARI | H.265 amplitude / ARI | Real support / static leakage / raw-fit delta |
|---|---|---|---|
| raw | 0.743 / 0.004 | 0.741 / 0.004 | 383 / 0.194 / -4.2e-6 |
| dog | 0.741 / 0.027 | 0.742 / 0.026 | 1108 / 0.183 / -6.35e-5 |
| filterbank | 0.751 / 0.021 | 0.749 / 0.022 | 1026 / 0.175 / -1.98e-5 |

No arm passes motion recovery or segmentation in either seed. `filterbank` improves real support and leakage relative to raw but still worsens image fit. `dog` remains highly unstable in image fit. These results confirm the primary negative outcome rather than supporting a production filter.

## Held-out-camera results (cam04/cam09 excluded)

| Arm | Original amplitude / ARI | H.265 amplitude / ARI | Real support / leakage / held-out fit delta |
|---|---|---|---|
| raw | 0.745 / 0.005 | 0.733 / 0.004 | 669 / 0.127 / -4.68e-5 |
| dog | 0.742 / 0.029 | 0.743 / 0.030 | 1013 / 0.193 / -2.49e-5 |
| filterbank | 0.743 / 0.025 | 0.737 / 0.025 | 848 / 0.188 / **+1.48e-5** |

Synthetic recovery and segmentation still fail for all arms. `filterbank` produces a small positive real held-out-camera image-fit improvement, but the effect is only 1.48e-5 and its global real fit delta is -9.8e-6. This is not enough evidence for physical motion recovery or automatic segmentation and is not a production success.

## Final decision

- Do not adopt any tested filter into production training.
- Do not use sparse tracking or its quality gate as a prerequisite for these models; the negative outcome comes from full end-to-end 4DGS evaluation instead.
- The filter bank is the only arm worth retaining as a research candidate because it shows a small real held-out benefit. Any follow-up should test direct dense temporal-phase/phasor supervision and stronger independent validation, not claim success from this experiment.
- All primary, cross-seed, and held-out artifacts, resolved configurations, checkpoints, trajectories, responsibilities, render evaluations, and reports are preserved under `hex_deform_eval/runs/filtered_loss*`.

## Real-only 15,000-iteration follow-up

**Status:** COMPLETE — filterbank does not improve real held-out recovery and is less stable across seeds.

| Arm | Seed | Support | Model phase | Static leakage | Held-out raw-fit delta |
|---|---:|---:|---:|---:|---:|
| raw | 6666 | 1461 | 121.3° | 0.1055 | -1.12e-4 |
| raw | 6667 | 1567 | 122.4° | 0.1049 | -1.08e-4 |
| filterbank | 6666 | 2296 | -75.2° | 0.1494 | -1.33e-4 |
| filterbank | 6667 | 2100 | 119.5° | 0.1037 | -2.85e-4 |

Both raw seeds have similar phase and static leakage but still worsen held-out image fit. Filterbank worsens held-out fit in both seeds and has a roughly 194° phase difference between seeds. Longer training therefore does not turn the small five-thousand-iteration held-out benefit into a robust result. No real production filter is adopted.

Artifacts: `hex_deform_eval/runs/real_filtered_loss_15k/`.
