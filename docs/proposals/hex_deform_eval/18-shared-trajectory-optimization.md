# 18 — Dense shared multi-view trajectory optimization

**Status:** VALIDATED — C4 passes full-sequence recovery gates across two seeds

## Dense measurement and shared fit

The dense track set uses **GT-projected oracle 2D observations** and calibrated cameras, with NDC-consistent DLT, reprojection-outlier rejection, nonlinear float64 refinement, visibility selection, and interpolation. Ground-truth 3D trajectories are projected into the cameras to create these observations; no optical tracker is run on the synthetic images. C4 is therefore a shared-motion optimization positive control, not an end-to-end optical tracking validation.

Artifacts: `hex_deform_eval/runs/triangulated_tracks_dense/` and `shared_fit_dense/`.

- Supported tracks: **1,183** — 1,000 housing and 183 static
- Amplitude ratio: **0.9999997**
- Absolute phase error: **0.000032°**
- Median triangulation error: **0.000030 mm**
- Measurement gate: **PASS**
- Shared trajectory fit NRMSE: **0.0000107**
- Shared-fit gate: **PASS**

One fundamental-only shared translation is initialized from these tracks. The phase convention is explicitly `atan2(cos_coeff, sin_coeff)` for the Fourier head.

## C4 model

C4 starts from C2's best 30k canonical checkpoint and fine-tunes for 5,000 iterations. Housing motion is one shared fundamental translation with no independent housing HexPlane residual. Appearance and background continue through the normal reconstruction path. Training uses corrected +5 ms timestamps, instantaneous optimization, expandable memory segments, and exact exposure evaluation.

The initial smoke exposed and corrected the phase-convention mismatch. A separate PLY-loading issue that zeroed deformation learning rates was also corrected before the accepted runs.

**Real-porting caveat:** this experimental C4 entry point still loads GT motion metadata and segmentation, normalizes trajectory loss with GT amplitude, and evaluates a GT-based reprojection loss. These are additional oracle dependencies that must be replaced with measured-track equivalents before real training; supplying a real track file alone is not sufficient.

## Cross-seed recovery

| Metric | C4 seed 6666 | C4 seed 6667 |
|---|---:|---:|
| Amplitude ratio | **0.9111** | **0.9151** |
| Absolute phase error | **0.806°** | **1.290°** |
| Direction cosine | **0.99979** | **0.99978** |
| Waveform NRMSE | **0.0919** | **0.0897** |
| Static leakage | **0.00698** | **0.00724** |
| Recovery gate | **PASS** | **PASS** |

Both runs satisfy amplitude 0.80–1.25, phase ≤10°, direction ≥0.95, waveform NRMSE ≤0.40, and static leakage <10%.

## Rendering and learned trajectory

| Metric | C4 seed 6666 | C4 seed 6667 |
|---|---:|---:|
| Housing L1 | 0.014130 | 0.014134 |
| Background L1 | 0.004863 | 0.004835 |
| Full-image L1 | 0.005760 | 0.005735 |
| Full-image PSNR | **33.991 dB** | **34.053 dB** |

C2's best 30k result was 76.27% amplitude and 33.547 dB PSNR. C4 improves both motion recovery and image quality. Learned shared amplitudes are 0.003606 and 0.003622 scene units, with nearly identical dominant axes and one harmonic.

## Conclusion

Dense shared multi-view trajectory optimization resolves the full-sequence synthetic failure across two seeds. The remaining failure was motion parameterization and multi-view consistency, not an inability of HexPlanes or Gaussian splatting to represent the motion.

The next production step is an optional, explicitly gated structured shared-motion head with normalized physical parameters and controlled residual behavior. Real footage still requires independently validated optical tracks and observability checks; these synthetic results do not establish real-scene recovery.

Artifacts: `hex_deform_eval/runs/C4_shared_dense/` and `C4_shared_dense_seed6667/`.
