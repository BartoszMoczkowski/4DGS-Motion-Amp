# 03 — Known-motion 4DGS oracle

**Status:** complete — controlled known-motion fit FAILS the housing/photometric gate

## Purpose

Test whether Gaussian splatting and the available canonical population can represent the input images when motion discovery is removed.

## Method

Start from the frozen, GT-labeled canonical population used by the controlled end-to-end arm. Impose the exact housing translation at each camera's physical timestamp. Keep the background static and disable non-position deformation and population changes.

Optimize canonical Gaussian appearance/geometry under this known motion. Compare renders at zero, partial, and full GT amplitude using identical canonical parameters. Report per-camera housing and background errors independently of full-frame PSNR.

If the first known-motion fit fails, repeat with the cleanest GT-derived canonical geometry available. This separates a poor learned/densified canonical population from a deeper renderer, visibility, camera/image-alignment, or exposure-model problem.

## Gate and stop rule

Full GT motion must reduce housing error relative to zero motion and support a photometric fit comparable to the matched collapsed baseline. Background error must not materially regress.

If known motion fails even with GT-derived geometry, stop deformation-architecture comparisons. Investigate canonical geometry, visibility, observation modeling, and rasterization before W12-style work. Do not infer this outcome from stock-training collapse.

## Results

### Existing collapsed S1b checkpoint

Artifact: `hex_deform_eval/runs/known_motion_s1b_eval/result.json`.

- Population: 268,143 Gaussians; 78,250 selected by the diagnostic housing bounding region.
- Zero-motion housing L1: 0.02963714.
- Full-GT-motion housing L1: 0.02964661.
- Housing error ratio: **1.0003197** (no aggregate improvement).
- Full-image PSNR: 26.1831 dB at zero motion versus 26.1823 dB at full GT motion.

Effects are tiny and view-dependent: higher-signal cam10 and cam04 improve slightly, while several other views worsen. This checkpoint has already adapted to the collapsed solution, so it cannot distinguish representation failure from a weak photometric objective. The controlled frozen-population fit is required.

### Controlled known-motion fit

Artifact: `hex_deform_eval/runs/known_motion_train15k_seed0/result.json`. The run completed 15,000 iterations from the GT-labeled 150,000-point population, with all 30,001 housing identities preserved.

| Motion | Housing L1 | Background L1 | Full-image PSNR |
|---|---:|---:|---:|
| Zero | 0.00991063 | 0.00455265 | 36.4535 dB |
| Half GT | 0.00985329 | 0.00454986 | 36.4883 dB |
| Full GT | 0.01002385 | 0.00455272 | 36.4340 dB |

Full GT motion increased housing error by **1.142%** and slightly reduced PSNR, despite the model achieving a high-quality overall image fit. Half motion improved housing error slightly. The controlled known-motion gate therefore **FAILS**: the photometric objective does not reliably prefer the true full amplitude.

This is evidence for a 4DGS/observation/objective-level problem, not proof of a fundamental rasterizer limitation. It also does not alter the direct-oracle finding that HexPlane itself can fit the trajectory. E0/E1 remain useful as diagnostics of what the unconstrained and controlled trainers discover against this objective.
