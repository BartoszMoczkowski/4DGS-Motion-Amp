# 08 — Verified projection, canonical-coordinate, and timing audit

**Status:** complete — camera/point conversion passes; capture timing mismatch confirmed

## Method

Compare four trajectories on the same per-camera timeline:

1. observed housing-mask centroids;
2. analytic GT housing-center projection through the source OpenCV cameras;
3. GT housing-center projection through production `Camera` objects;
4. projected GT-labeled initial Gaussian centers, with corrected and uncorrected physical times.

The sampled housing points were also checked against the scaled GT housing bounding box. Runtime camera rotations, translations, and centers were compared directly with source values.

An initial version of this audit used an extra matrix transpose and produced false camera-misalignment overlays. That diagnostic was invalid and its outputs have been removed. A focused regression test now verifies production projection against direct OpenCV projection.

## Camera and point-cloud results

- Sampled housing-point min/max match the scaled GT housing bounding box; only 0.137% of samples lie outside it due to numerical precision.
- Runtime camera rotation and translation errors are at floating-point round-off for all ten cameras.
- Corrected production projection of the GT center matches the source projection with amplitude ratio **1.0**, phase error **0°**, direction cosine **1.0**, and mean position error approximately **0–0.00003 px** in every view.
- Verified overlays place source GT, production GT center, and projected housing-point means on the housing. Differences between visible-mask centroids and all-point means are expected from surface distribution and occlusion.

**Camera conversion, image assignment, point-cloud scale, and canonical world coordinates are exonerated.**

## Confirmed timing findings

The capture harness authors motion at:

```text
t_capture = i/fps + camera_offset + 5 ms
```

The production loader/oracle uses:

```text
t_model = i/fps + camera_offset  # plus small configured drift where present
```

At 5.690745 Hz, the missing 5 ms is **10.24° of phase**. The uncorrected-versus-mask phase residuals are about 18°, while corrected-versus-mask residuals are about 8°.

The remaining mask-only residual is explained by capture code: RGB is averaged over five subframes, but `seg_anno.get_data()` is called after that loop. Instance masks therefore describe the final **+4 ms** subframe, not the exposure-averaged RGB image. They remain valid spatial membership masks, but their centroid phase must not be treated as mid-exposure RGB motion truth without this correction.

## Interpretation and next gate

Camera/point misalignment is not the cause of motion collapse. The known-motion oracle and all instant/exposure amplitude sweeps used the uncorrected RGB timeline. Re-evaluating the old checkpoint at +5 ms still prefers partial motion, but this is not decisive because its canonical appearance was optimized under the wrong phase.

The next discriminating experiment was a **new known-motion oracle fit from the frozen initial population using +5 ms physical mid-exposure timestamps and the five-sample RGB exposure integral during training**. Its user-selected 12,000-step checkpoint was evaluated and still fails the gate; see `09-corrected-oracle-verdict.md`. Timing correction is therefore not sufficient.

Verified artifacts: `hex_deform_eval/runs/alignment_audit_corrected/result.json`, `report.md`, and previews.
