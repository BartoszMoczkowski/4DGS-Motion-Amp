# 10 — Canonical identity and housing ownership audit

**Status:** complete — housing labels own the surface; canonical drift and footprints are large relative to motion

## Method

Use the accepted corrected known-motion checkpoint at 12,000 iterations. The population remained fixed at 150,000 Gaussians with 30,001 GT housing labels.

Measure per-label canonical displacement from initialization, activated scale, opacity, projected visibility, and footprint. Render full-scene, housing-only, and housing-removed variants at zero and full GT motion for frames 1/10/20 in every camera, using +5 ms timing and five-sample exposure integration.

Artifact: `hex_deform_eval/runs/canonical_identity_audit_verified/result.json`, `report.md`, and ownership sheets. An initial separate view-depth calculation was inconsistent with the verified clip projection; it was replaced by clip depth and the invalid output was removed.

## Canonical drift

| Population | Displacement p50 | Displacement p99 | Maximum | Opacity >0.5 |
|---|---:|---:|---:|---:|
| Housing | 16.78 mm | 69.05 mm | 236.70 mm | 36.14% |
| Static | 0 mm | 91.40 mm | 364.09 mm | 10.75% |

The GT oscillation amplitude is only **0.477 mm**. Housing canonical centers therefore drifted a median of about **35× the physical motion amplitude**, despite the imposed trajectory being known.

## Housing ownership

- Removing housing-labeled Gaussians increases housing-region error by approximately **18–59×**, depending on camera.
- Housing-only renders preserve a recognizable housing and have housing-region L1 only about **1.13–1.41×** the full-scene value.
- Ownership sheets visually confirm that the housing disappears when its labeled population is removed.
- The full-GT/zero-motion error ratio remains view-dependent: cam03, cam04, cam08, and cam09 improve slightly, while the others worsen.

**The model is not offloading housing appearance onto the wrong Gaussian population.** GT-housing Gaussians genuinely render the object.

## Projected footprints

After correcting visibility to use clip depth:

- approximately 99.87% of housing points project into the images across the audited views;
- housing footprint p50 is approximately **8.7 px**;
- housing footprint p99 is approximately **99–102 px**;
- static footprints are larger still, with p99 around **267–290 px**.

These footprints dwarf the **0.1–0.7 px** physical motion. Large overlapping Gaussians can fit a near-static temporal average with weak sensitivity to the true small translation, while their growing opacity/coverage also explains increasing rasterization cost.

## Next decisive experiment

Run a corrected known-motion oracle with **housing canonical positions, scales, and rotations frozen at GT initialization**, optimizing appearance only. Compare its amplitude/loss curve with the existing free-canonical result.

- If full GT becomes optimal, canonical geometric freedom is the binding problem; introduce geometry/scale regularization or staged freezing.
- If full GT still is not optimal, the fixed-geometry photometric evidence itself is insufficient or ambiguous; direct trajectory/reprojection supervision becomes the appropriate next step.
