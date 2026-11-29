# 20 — Corrected real-observability protocol and transfer verdict

**Status:** OBSERVABILITY GATE FAIL — real C4 remains blocked; no real model or three-way comparison produced

## Why the synthetic result did not transfer

The accepted C4 result is a **GT-projected oracle positive control**, not an end-to-end optical tracking demonstration. `triangulated_tracks.py` generates the synthetic 2D observations by projecting known 3D motion into the cameras. C4 training also loads GT motion, GT segmentation, and GT amplitude normalization and evaluates a GT reprojection objective. The real scene has none of those inputs.

Consequently, the synthetic cross-seed pass establishes that the shared Fourier translation parameterization can recover motion when supplied with accurate trajectories and memberships. It does not establish that those trajectories can be measured from the real footage.

The first real attempt also used an inadequate measurement bridge: a broad voxel ROI was treated as housing membership, Gaussian centers were treated as image landmarks without occlusion/visibility or cross-view correspondence validation, and static controls were subjected to the moving-track amplitude test. Its zero-track result was therefore inconclusive rather than proof of no real motion.

## Corrected smoke protocol

`hex_deform_eval/real_observability.py` now provides an isolated, CPU-only audit with:

- explicit moving/static image ROIs and exclusions (`configs/real_turbine_rois.json`);
- small textured feature patches rather than arbitrary projected Gaussian centers;
- exact per-camera sidecar offset, drift, and mid-exposure timestamps;
- fixed-template and forward/backward pyramidal Lucas–Kanade tracking;
- full-sequence and two disjoint-window harmonic fits at 5.690745 Hz;
- raw and static-common-mode-corrected housing signals;
- separate moving-track acceptance and static null/stability tests;
- boundedness, correlation or forward/backward-error, frequency-scan, and phase-coherence diagnostics;
- first-frame ROI and motion-extrema overlays.

Moving supervision still requires amplitude ≥0.05 px, full R² ≥0.50, and both window R² ≥0.50 with amplitude ≥0.05 px. Static controls instead require stable tracks and no coherent target-band motion. No threshold was relaxed.

Smoke views were cam01, cam05, and cam09 over all 261 frames, with 40 moving and 40 static candidates per view. After the fixed-template result, one planned measurement correction (forward/backward LK) was run. No full ten-camera pass or C4 training was used as a debugging mechanism.

## Results

| Camera | Method | Moving valid | Median amplitude | Median R² | Maximum R² | Static valid | Static leakage |
|---|---|---:|---:|---:|---:|---:|---:|
| cam01 | Template | 0 | 0.846 px | 0.321 | 0.477 | 40 | 0 |
| cam01 | LK | 0 | 0.706 px | 0.284 | 0.467 | 40 | 0 |
| cam05 | Template | 0 | 1.768 px | 0.434 | 0.481 | 40 | 0 |
| cam05 | LK | 0 | 1.780 px | 0.318 | 0.470 | 40 | 0 |
| cam09 | Template | 0 | 0.111 px | 0.105 | 0.473 | 40 | 0 |
| cam09 | LK | 0 | 0.321 px | 0.080 | 0.479 | 40 | 0 |

The explicit ROIs recover much larger target-band amplitudes than the previous Gaussian-center attempt and place the median best-fit frequency at 5.7 Hz. This shows that the earlier candidate-selection protocol was a substantial problem. It does **not** produce valid supervision: every full-track R² remains below 0.50, no track passes the repeatability gate, and the smoke ROIs still include some background/base features that would need stricter semantic rejection before multi-view correspondence.

Static common-mode correction has negligible effect and static controls show no target-band leakage. The best-frequency scans occasionally reach R² ≈0.6, but those are diagnostic post-hoc scans, not passing fixed-frequency measurements and cannot be used to waive the gate.

Artifacts:

- `hex_deform_eval/runs/real_observability_template_smoke_v2/`
- `hex_deform_eval/runs/real_observability_lk_smoke/`

## Decision and correction path

The observability gate fails in all three views with both methods. Under the smoke stop rule, triangulation, shared fitting, real C4 training, and the requested three-way comparison are blocked. Rendering an unvalidated model would not answer the physical recovery question.

The next useful action is **better observation**, not more HexPlane capacity or lower thresholds:

1. Recapture with high-contrast fiducials attached to the rigid housing/shaft and separate static fiducials in every usable view.
2. Increase effective spatial resolution and use lossless or high-bitrate capture, fixed exposure/lighting, stable cameras, and a shorter shutter where lighting permits.
3. Increase temporal sampling above the current approximately 3.5 samples per cycle and retain hardware timestamps; use an independent tachometer or vibration sensor where possible.
4. If physically permissible, use a larger calibrated excitation to establish a positive measurement control.
5. Repeat the same fixed-frequency, split-window gate before any C4 port. Only genuine shared physical landmarks with passing tracks may enter triangulation.

If a future measurement gate passes, the remaining software work is to replace C4's GT metadata, labels, loss normalization, and reprojection targets with measured equivalents and to validate on held-out cameras/time windows before rendering a real comparison.
