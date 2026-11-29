# 05 — Verification and verdict

**Status:** screening verdict complete; second-seed confirmation remains future work

## Required checks

- isolated CPU tests: `uv run --group test pytest -q hex_deform_eval/tests`;
- production regression suite: `uv run --group test pytest -q` from `orchestrator/`;
- subset count, timing, source-hash, and GT-membership validation;
- zero/partial/full imposed-amplitude behavior;
- direct deformation fits on actual W11 points and timestamps;
- known-motion rendering/training on actual W11 images;
- end-to-end GPU runs and trajectory-based evaluation of actual checkpoints;
- all-camera visual comparisons of zero-motion, GT-oracle, and learned-motion renders.

Every run records its resolved config, seed, source/checkpoint hashes, Gaussian population, physical-time convention, deformation branch, loss terms, and logs under `hex_deform_eval/runs/`.

## Checks completed

- Isolated tests: **12 passed** (`hex_deform_eval/tests/`).
- Existing orchestrator suite: **657 passed, 9 skipped** in 138.39 s.
- Subset: 200 images, 150,000 initial points, 30,001 GT housing points, non-empty masks, and loader-equivalent physical timestamps verified.
- Direct-oracle fits and full/normalization/seed/budget controls completed on real W11 data.
- Known-motion evaluation of the existing S1b checkpoint completed on all 200 short-clip images.
- Two-step resolved-config E1 trainer smoke passed, including checkpoint save.

## Artifact index

- Direct fits: `hex_deform_eval/runs/direct_*/result.json`.
- Collapsed-checkpoint known-motion evaluation: `hex_deform_eval/runs/known_motion_s1b_eval/result.json`.
- Current machine-readable report: `hex_deform_eval/runs/attribution_report/report.{json,md}`.
- Known-motion controlled fit: 15,000 iterations completed after checkpoint resume; actual zero/half/full-motion evaluation saved.
- E1 controlled native training: 15,000 iterations, 150,000 stable points, trajectory export, and physical-time metrics completed.
- E0 stock short training: 3,000 coarse + 15,000 fine iterations, 261,796 final points, trajectory export, and physical-time metrics completed.
- All-camera visual sheets: frames 1/10/20 for input, known zero, known GT, E0, and E1 under `hex_deform_eval/runs/comparisons/`.
- Final report: `hex_deform_eval/runs/attribution_report/report.{json,md}`.

The E1-pass restoration ladder was not triggered. Second-seed confirmation of the decisive GPU screening failures remains future work.

## Final attribution

**Primary layer: Gaussian canonical optimization and photometric motion discovery.** HexPlane/grid capacity is exonerated by the direct fit. Camera conversion, point-cloud scale, and production projection pass the verified alignment audit. The corrected 12,000-step known-motion checkpoint uses +5 ms timing and exact five-sample exposure integration but still fails its gate: full GT motion increases housing error by 1.010%. Timing and exposure corrections are therefore not sufficient.

This is not yet evidence requiring replacement of the low-level Gaussian rasterizer. Remaining work should target canonical Gaussian geometry/scale/opacity optimization and supervision that measures moving-surface correspondence. Large opaque Gaussians and extreme scale outliers also explain the increasing rendering cost and may contribute to the poor photometric minimum. Do not unblock W12 or claim a fundamental renderer failure solely from these results. The corrected result is a user-selected single-seed checkpoint at 12,000 rather than 15,000 iterations.
