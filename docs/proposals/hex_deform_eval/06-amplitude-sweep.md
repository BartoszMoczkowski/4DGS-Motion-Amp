# 06 — Instantaneous amplitude/loss sweep

**Status:** complete — all ten cameras prefer partial GT motion

## Method

Render the controlled known-motion checkpoint at 0, 0.25, 0.5, 0.75, 1.0, and 1.25 times the GT amplitude for all 200 short-clip images. Measure housing, eroded housing interior, silhouette, background, and full-image errors independently.

Artifacts: `hex_deform_eval/runs/amplitude_sweep_instant/result.json`, `report.md`, and high-signal preview grids.

## Results

| Camera | Projected GT amplitude | Best housing amplitude | Best interior amplitude | Best silhouette amplitude | Housing loss range/mean |
|---|---:|---:|---:|---:|---:|
| cam01 | 0.100 px | 0.25 | 0.25 | 0.25 | 3.35% |
| cam02 | 0.286 px | 0.25 | 0.25 | 0.25 | 2.57% |
| cam03 | 0.569 px | 0.25 | 0.25 | 0.50 | 6.55% |
| cam04 | 0.670 px | 0.50 | 0.50 | 0.75 | 4.25% |
| cam05 | 0.202 px | 0.25 | 0.25 | 0.50 | 4.19% |
| cam06 | 0.104 px | 0.25 | 0.25 | 0.25 | 1.38% |
| cam07 | 0.485 px | 0.25 | 0.25 | 0.50 | 4.32% |
| cam08 | 0.255 px | 0.25 | 0.25 | 0.50 | 2.80% |
| cam09 | 0.313 px | 0.25 | 0.25 | 0.25 | 1.72% |
| cam10 | 0.700 px | 0.50 | 0.50 | 0.75 | 3.58% |

High-signal cameras jointly have their minimum at **0.5× GT**, not 1× GT. All cameras jointly have nearly tied minima at 0.25×/0.5×; 1× and 1.25× are progressively worse. The background remains nearly constant, as expected.

## Interpretation

Weak cameras do not explain the known-motion failure. The preference is systematic and remains present in the highest-signal views. Housing-interior and silhouette errors agree on partial motion, although silhouettes sometimes tolerate a slightly larger amplitude.

This points to a systematic amplitude, projection, canonical-geometry, or image-formation mismatch rather than simple loss dominance by uninformative views. The next discriminating render is the same sweep with the exact five-sample 10 ms exposure integral. If that does not move the minimum toward GT, projected-trajectory and canonical-coordinate alignment should be audited directly.
