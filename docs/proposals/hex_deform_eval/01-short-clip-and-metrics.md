# 01 — Short-clip contract and metrics

**Status:** complete — 20-frame subset, physical-time evaluator, and acceptance metrics verified

## Subset contract

Derive frames 1–20 for all ten cameras from the accepted W11 S1 v4 capture and converted scene. Do not recapture or alter the source.

Inputs:

- capture: `assets/w11_s1_v4/capture/`
- converted scene: `runs/w11_s1_v4-2da9330d/convert_out/data/multipleview/w11_s1_v4/`
- recovery reference: `runs/w11_s1_v4-30050ee9/`

Output: `hex_deform_eval/data/w11_s1_v4_short20/`.

Preserve camera calibration, the original point cloud and GT labels, scene scale, offsets/drift, and per-frame housing instance masks. Record source hashes in a subset manifest. The source images and GT arrays are read-only.

The subset contains exactly 200 images. Housing masks must be non-empty in every camera and selected frame. The original physical frame indices are retained in metadata.

## Physical time

For camera `k` and zero-based frame index `i`, physical mid-exposure time is

```text
t_phys = (1 + drift_k) * i / fps + offset_k.
```

Normalized model time uses the subset length, `image_length=20`, exactly as the production loader does. Evaluation must convert using the subset's 20-frame metadata, never the original 164-frame duration. The first-to-last reference-camera span is `19/fps`, approximately 0.9498 s.

Shortening also increases the number of temporal-grid bins per oscillation cycle. Record this as a changed experimental factor; do not describe E0 as only a reduction in image count.

## Common readouts

- housing population complex amplitude and phase at 5.690745 Hz;
- amplitude ratio, absolute phase residual, direction cosine, and waveform NRMSE;
- per-time trajectory error and per-point SNR as secondary diagnostics;
- static-population target-band leakage;
- per-camera housing and background L1, plus full-image L1/PSNR as guardrails;
- population count, identity/membership convention, time basis, and deformation branch;
- zero/partial/full imposed-amplitude photometric comparisons where applicable.

Trajectory exports include the actual 20 frame times and off-grid times. Rendering quality cannot substitute for trajectory accuracy.

## Gates

Direct supervised deformation screen:

- amplitude ratio 0.90–1.10;
- absolute phase residual below 5 degrees;
- waveform NRMSE below 0.10.

Known-motion rendering gate:

- full GT motion lowers housing error relative to zero motion;
- known-motion training supports image quality comparable to the matched collapsed baseline;
- background error is not materially worse than the collapsed control.

End-to-end recovery screen:

- amplitude ratio 0.80–1.25;
- absolute phase residual at most 10 degrees;
- direction cosine at least 0.95;
- static target-band leakage below 10% of housing amplitude;
- no material photometric regression versus the matched collapsed baseline.

A decisive direct-fit failure is repeated with another seed and a longer optimization budget. A decisive GPU outcome is repeated with a second seed. Otherwise the result is `INCONCLUSIVE`.
