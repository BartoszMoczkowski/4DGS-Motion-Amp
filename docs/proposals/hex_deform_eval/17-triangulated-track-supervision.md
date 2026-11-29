# 17 — Multi-view triangulated-track supervision

**Status:** measurement gate passes; C3 recovery gate FAILS

## Measurement stage

Tracks are built from **GT-projected oracle 2D observations** and calibrated cameras, not from optical tracking on rendered images. `triangulated_tracks.py` first constructs `gt_xyz` from the known 3D trajectory and then projects it into each camera. The implementation uses NDC-consistent DLT, reprojection-outlier rejection, nonlinear float64 refinement, 90%-coverage track selection, and gap interpolation. This stage validates triangulation and optimization under perfect 2D observations; it does not validate real image-based measurement.

Final artifact: `hex_deform_eval/runs/triangulated_tracks_refined_all/`.

- Supported tracks: **187** — 128 housing and 59 static
- Amplitude ratio: **0.9999995**
- Absolute phase error: **0.000023°**
- Direction cosine: approximately **1.0**
- Median triangulation error: **0.000038 mm**
- p90 triangulation error: **0.00349 mm**
- Measurement gate: **PASS**

The passing set is the only track artifact used for supervision.

## C3 training

C3 fine-tunes C2's best 30k model for 5,000 iterations using triangulated displacement with the same normalized weight as C1 (0.01). Supervision is displacement relative to current canonical positions, not absolute canonical anchors.

A first attempt produced unchanged deformation because PLY loading left `spatial_lr_scale=0`. That attempt was discarded. The corrected run restores `scene.cameras_extent` before optimizer setup and confirms nonzero deformation updates.

## Recovery and rendering

| Model | Amplitude ratio | Phase error | Direction cosine | Static leakage | PSNR | Verdict |
|---|---:|---:|---:|---:|---:|---|
| C2 best 30k | 0.7627 | 0.993° | 0.99762 | 0.0123 | 33.547 dB | FAIL |
| C3 triangulated, 35k | 0.7523 | 1.254° | 0.99982 | 0.0107 | 33.897 dB | FAIL |

C3 slightly reduces amplitude recovery while improving image quality. It does not reach the 0.80 threshold and is not a production fix.

## Decision

The multi-view triangulated measurements are accurate enough for supervision, but they do not by themselves resolve full-sequence motion discovery. Further budget-only extension is not justified after C2's 45k regression and C3's failure.

The next appropriate investigation is **shared multi-view trajectory optimization with denser track coverage**, rather than more independent reprojection loss tuning, additional capacity, or camera/timing changes. C1 direct 3D trajectory supervision remains the validated positive control.
