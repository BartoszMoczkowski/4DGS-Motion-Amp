# 07 — Exposure-integrated amplitude sweep

**Status:** complete — exposure integration does not explain the amplitude bias

## Method

Repeat all six amplitudes over all 200 images using the exact five sub-exposure timestamps: −4, −2, 0, +2, and +4 ms. The five renders are averaged before image-error measurement, matching the accepted synthetic capture's nominal 10 ms observation model.

Artifacts: `hex_deform_eval/runs/amplitude_sweep_exposure/result.json`, `report.md`, and preview grids. The offset/averaging wrapper has a focused passing unit test.

## Results

Every camera retains exactly the same best housing amplitude as in the instantaneous sweep:

- cam01/02/03/05/06/07/08/09: 0.25× GT;
- cam04 and cam10: 0.5× GT;
- no camera: 1× GT.

| Motion | Instantaneous housing L1 | Exposure-integrated housing L1 |
|---|---:|---:|
| 0× | 0.00991063 | 0.00991063 |
| 0.25× | 0.00985261 | 0.00985262 |
| 0.5× | 0.00985329 | 0.00985275 |
| 0.75× | 0.00991218 | 0.00991052 |
| 1× | 0.01002385 | 0.01002068 |
| 1.25× | 0.01018046 | 0.01017547 |

High-signal cameras still minimize at 0.5× GT. Differences between instantaneous and integrated errors are tiny and do not change any ranking.

## Interpretation

The nominal 10 ms exposure model is **not** the cause of the partial-amplitude preference. Adding exposure-aware rendering to training is not justified by this evidence.

The next discriminating check is direct projected-trajectory and canonical-coordinate alignment: verify that GT-labeled Gaussians, the converted scene coordinates, camera projections, image instance masks, and observed motion all agree in sign, direction, and amplitude. This is now higher priority than further loss or capacity ablations.
