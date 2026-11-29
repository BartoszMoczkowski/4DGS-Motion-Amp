# 15 — Paired-seed and full-clip validation

**Status:** complete — C1 validated across seeds and full sequence; C2 fails full-sequence recovery

## Validation design

Repeat C1 direct 3D trajectory supervision and C2 2D reprojection supervision with seed 6667 on the 20-frame clip. Then evaluate both on all 164 frames of the accepted W11 fixture with corrected +5 ms timestamps, the original 150,000-point GT-labeled population, and evenly sampled all-camera exact-exposure rendering evaluation.

The full scene contains 1,640 images and 1,640 housing masks. No new capture or production-code modification was used.

## Recovery across seeds and sequence lengths

| Method / run | Amplitude ratio | Abs. phase error | Direction cosine | Waveform NRMSE | Static leakage | Verdict |
|---|---:|---:|---:|---:|---:|---|
| C1, seed 6666, 20 frames | 0.9953 | 0.253° | 0.99924 | 0.0499 | 0.0052 | PASS |
| C1, seed 6667, 20 frames | 1.0217 | 0.492° | 0.99994 | 0.0724 | 0.0021 | PASS |
| C1, seed 6666, 164 frames | 0.9300 | 0.311° | 0.99973 | 0.3037 | 0.0050 | PASS |
| C2, seed 6666, 20 frames | 0.9731 | 0.117° | 0.99993 | 0.0625 | 0.0696 | PASS |
| C2, seed 6667, 20 frames | 0.9268 | 1.695° | 0.99945 | 0.1158 | 0.0532 | PASS |
| C2, seed 6666, 164 frames | **0.2120** | 5.476° | 0.98715 | 0.8448 | 0.0360 | **FAIL** |

C1 remains accurate on the complete sequence: 93.0% amplitude, 0.311° phase error, and only 0.50% static leakage. C2's full-sequence trajectory collapses substantially despite correct direction and low static leakage.

## Rendering guardrails

| Run | Housing L1 | Background L1 | Full-image L1 | Full-image PSNR |
|---|---:|---:|---:|---:|
| C1, seed 6667, 20 frames | 0.014565 | 0.006101 | 0.006919 | 32.805 dB |
| C2, seed 6667, 20 frames | 0.016267 | 0.006390 | 0.007343 | 32.420 dB |
| C1, 164 frames | 0.014984 | 0.005776 | 0.006666 | **32.912 dB** |
| C2, 164 frames | 0.016684 | 0.005797 | 0.006851 | **32.640 dB** |

Both full-clip models preserve image quality, including C2 while its trajectory recovery fails. This again demonstrates that PSNR alone is not a motion-recovery metric.

## Final verdict

**Direct 3D trajectory supervision is validated on this synthetic fixture across two short-clip seeds and the full 164-frame sequence.** It confirms that native HexPlane/4DGS can represent and optimize the motion.

**2D reprojection supervision is not yet validated for production use.** It works on the 20-frame diagnostic across two seeds but fails full-sequence amplitude recovery. The next work must diagnose full-clip reprojection sampling, loss normalization, temporal-grid behavior, or correspondence identifiability before integration. No production integration or broad physical claim is authorized by C2's short-clip passes.

Artifacts: `hex_deform_eval/runs/C1_seed6667/`, `C2_seed6667/`, `C1_full164/`, and `C2_full164/`.
