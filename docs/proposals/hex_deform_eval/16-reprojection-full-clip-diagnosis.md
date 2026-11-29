# 16 — Full-clip reprojection diagnosis and budget test

**Status:** complete — best C2 remains below gate; further budget is stopped

## Checkpoint audit

C2 recovery increased monotonically through 15,000 iterations:

| Iteration | Amplitude ratio |
|---:|---:|
| 3,000 | 0.0343 |
| 6,000 | 0.0398 |
| 9,000 | 0.0390 |
| 12,000 | 0.0868 |
| 15,000 | 0.2120 |

The largest gain occurred late in training, so C2 was first extended unchanged rather than normalized or redesigned.

Per-camera analysis at 15k found no single high-signal-view explanation. Recovery remained low across all views (approximately 0.20–0.65 projected amplitude ratio), and early/late-frame reprojection residuals were similar. This did not support a view-normalization experiment.

## Continued-budget outcomes

| Run | Amplitude ratio | Phase error | Direction cosine | Static leakage | PSNR |
|---|---:|---:|---:|---:|---:|
| C2, 15k | 0.2120 | 5.476° | 0.98715 | 0.0360 | 32.640 dB |
| C2, 30k | **0.7627** | **0.993°** | **0.99762** | **0.0123** | 33.547 dB |
| C2, 45k | 0.6980 | 5.893° | 0.99675 | 0.0200 | 33.923 dB |

The 30k checkpoint approaches but does not reach the 0.80 amplitude threshold. The 45k checkpoint regresses in amplitude, phase, and waveform error while PSNR continues to improve. Additional training is therefore stopped.

The best 30k checkpoint and metrics are preserved separately in `hex_deform_eval/runs/C2_full164_best30k/`; the main C2 directory retains the 45k diagnostic.

## Decision

C2 was under-trained at 15k, but budget is not a complete solution. Recovery improves sharply to 30k and then degrades while the photometric fit improves. This is another example of image quality and motion quality diverging.

Per-camera normalization is not supported by the audit because every view remains under-recovered. The remaining issue is the 2D reprojection objective's identifiability/stability over the full sequence, not HexPlane capacity or a single dominant camera subset.

**C2 is not production-ready.** The next appropriate direction is multi-view-consistent or triangulated-track supervision, or direct 3D trajectory supervision where available. C1's validated full-sequence result remains the positive control. No further budget-only extension is justified.
