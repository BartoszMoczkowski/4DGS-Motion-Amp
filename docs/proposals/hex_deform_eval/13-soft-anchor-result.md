# 13 — Soft-anchored canonical fine-tune

**Status:** complete — better image quality and less drift, but no motion-recovery improvement

## Method

Resume the free-canonical corrected 12,000-step checkpoint for 3,000 additional iterations with:

- housing position L2 weight 0.01 toward GT initialization;
- housing log-scale L2 weight 0.001 toward GT initialization;
- instantaneous +5 ms training and expandable memory segments;
- exact five-sample exposure evaluation.

The fine-tune completed in approximately nine minutes. Results: `hex_deform_eval/runs/known_motion_soft_anchor15k_seed0/result.json` and `hex_deform_eval/runs/canonical_soft_anchor/result.json`.

## Model comparison

| Model | Full-GT/zero housing L1 | Zero-motion housing L1 | Half-GT housing L1 | Full-GT housing L1 | Zero-motion PSNR |
|---|---:|---:|---:|---:|---:|
| Free canonical, 12k | 1.01010 | 0.0101923 | 0.0101436 | 0.0102952 | 35.848 dB |
| Hard-frozen housing, 12k | 1.00037 | 0.0293519 | 0.0293486 | 0.0293628 | 30.343 dB |
| Soft-anchored, 15k | 1.01106 | 0.0106214 | 0.0105802 | 0.0107389 | 36.402 dB |

The soft anchor improves zero-motion PSNR by approximately **0.55 dB** over the free model and **6.06 dB** over the hard freeze. It does not improve the full-GT/zero ratio, which becomes slightly worse than the free model.

## Canonical drift

| Housing statistic | Free canonical | Soft-anchored |
|---|---:|---:|
| Displacement p50 | 16.78 mm | **2.06 mm** |
| Displacement mean | 19.81 mm | **9.39 mm** |
| Displacement p90 | 36.45 mm | **26.94 mm** |
| Displacement p99 | 69.05 mm | 64.36 mm |
| Scale p50 | 0.0357 | 0.0311 |
| Scale p99 | 0.4091 | 0.3202 |

The position and scale penalties substantially reduce canonical drift and improve image quality. They do not make full GT motion preferable.

## Decision

Canonical drift is real and contributes to reconstruction/runtime pathology, but it is **not the sole cause of the motion-recovery failure**. A hard freeze nearly neutralizes the bias at unacceptable image-quality cost, while a soft constraint preserves image quality without solving the bias.

The next justified step is **direct trajectory/reprojection supervision** against known synthetic housing motion. Further timing, exposure, HexPlane-capacity, or geometry-only ablations are not supported as the primary direction by these results.
