# 19 — Real turbine optical-track gate

**Status:** FAIL — C4 real-scene execution blocked by insufficient valid optical evidence

## Requested scene

`turbine_r1_missing_6`, using the fixed-sidecar-time E1a reconstruction as the source of projected canonical landmarks.

Existing `trajectory_tracks.json` could not be used: it is synthesized from `optical_offsets.json`, whose validation summary rejects all ten cameras with R² below 0.50. It is not independent measured multi-view evidence.

## New optical attempts

Two fixed-template multi-patch passes were run across all 261 frames and ten cameras.

1. Motion-mask-filtered selection produced 200 static candidates and no housing candidates, so it could not test the moving surface.
2. ROI-only selection produced **400 housing candidates and 200 static controls**, with multi-view landmark overlays verified visually.

Artifacts: `hex_deform_eval/runs/real_optical_tracks_roi/` (and the initial diagnostic in `real_optical_tracks/`).

Validity required:

- harmonic fit R² ≥ 0.50 at 5.690745 Hz;
- amplitude ≥ 0.05 px;
- median template correlation ≥ 0.50;
- finite, bounded trajectories;
- at least two valid views per landmark for triangulation.

## Result

| Camera | Valid tracks | Median R² | Median amplitude |
|---|---:|---:|---:|
| cam01 | 0 | 0.0010 | 0.0271 px |
| cam02 | 0 | 0.0005 | 0.0070 px |
| cam03 | 0 | 0.0003 | 0.0065 px |
| cam04 | 0 | 0.0007 | 0.0162 px |
| cam05 | 0 | 0.0013 | 0.0292 px |
| cam06 | 0 | 0.0005 | 0.0147 px |
| cam07 | 0 | 0.0021 | 0.0422 px |
| cam08 | 0 | 0.0006 | 0.0165 px |
| cam09 | 0 | 0.0022 | 0.0403 px |
| cam10 | 0 | 0.0006 | 0.0151 px |

Valid housing landmarks in two or more views: **0**. Optical gate: **FAIL**.

## Consequence

Triangulation and C4 shared-track supervision cannot be run without inventing unsupported correspondences or lowering the preregistered quality gates. Therefore no real-data C4 model, physical recovery claim, or updated three-way comparison was produced.

This is an **inconclusive real-observability result**, not proof that the real scene contains no motion. A valid next attempt needs a different tracking/observation protocol, independently supported housing/shaft patches, and static/common-mode controls. Rendering a three-way comparison from an unvalidated model would not answer the real-scene recovery question.

Follow-up: `20-real-observability-protocol-result.md` implements that protocol with explicit ROIs, exact timestamps, separate static controls, and two tracking methods. It finds stronger 5.7 Hz evidence but still no tracks passing the full and split-window quality gates, so real C4 remains blocked.
