# 14 — Trajectory and reprojection supervision

**Status:** complete — both C1 direct trajectory and C2 reprojection supervision pass synthetic recovery gates

## Method

Use the corrected E1 controlled native setup on the 20-frame clip:

- frozen 150,000-point population with stable GT identities;
- position-only HexPlane deformation;
- no coarse stage, densification/pruning, or temporal regularizers;
- +5 ms corrected physical timestamps;
- instantaneous training and exact five-sample exposure evaluation;
- expandable CUDA memory segments.

C0 is the no-motion-supervision control. C1 adds normalized direct 3D displacement supervision with weight 0.01. C2 adds only 2D projected-displacement supervision with weight 0.05, restricted to positive-depth, in-frame GT points. Both losses supervise displacement relative to current canonical positions rather than anchoring canonical geometry to initialization.

C2 was paused at checkpoint 8,000 and later resumed to 15,000. All three arms use the same nominal optimization budget and evaluation population.

## Physical recovery

| Run | Amplitude ratio | Absolute phase error | Direction cosine | Waveform NRMSE | Static leakage | Gate |
|---|---:|---:|---:|---:|---:|---|
| C0 control | 14.345 | 126.38° | 0.3072 | 192.61 | 0.6478 | FAIL — unstable over-motion |
| C1 3D trajectory | 0.9953 | 0.253° | 0.99924 | 0.0499 | 0.0052 | PASS |
| C2 2D reprojection | 0.9731 | 0.117° | 0.99993 | 0.0625 | 0.0696 | PASS |

C1 recovers the trajectory essentially exactly. C2 remains slightly less accurate and has more static leakage, but still passes every preregistered physical gate without using 3D trajectory supervision.

## Rendering guardrails

| Run | Housing L1 | Background L1 | Full-image L1 | Full-image PSNR |
|---|---:|---:|---:|---:|
| C0 | 0.034066 | 0.004997 | 0.007823 | 30.170 dB |
| C1 | 0.014440 | 0.005959 | 0.006777 | **33.103 dB** |
| C2 | 0.016150 | 0.006046 | 0.007025 | **32.559 dB** |

C1 improves PSNR by **2.93 dB** over C0. C2 improves it by **2.39 dB**. Motion supervision therefore does not trade physical recovery for a worse global fit in this fixture.

## Conclusion

The original synthetic failure is caused by inadequate motion discovery from the photometric objective, not an inability of HexPlanes or Gaussian splatting to represent the motion. Direct and projected trajectory supervision both resolve it.

The immediate follow-up was paired-seed confirmation and validation on the full 164-frame clip. That validation is now complete: C1 passes, while C2 fails full-sequence amplitude recovery. See `15-final-validation.md` before any production integration.

Artifacts: `hex_deform_eval/runs/C0_corrected/`, `C1_trajectory_supervised/`, and `C2_reprojection_supervised/`, each containing checkpoints, `metrics.json`, `render_eval.json`, `result.json`, and training history.

These are single-seed decisive screening passes. Paired-seed and full-sequence validation remain required before broader physical claims.
