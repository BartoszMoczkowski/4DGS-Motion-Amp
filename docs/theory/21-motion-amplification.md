---
title: Motion amplification
tags: [4dgs, theory, motion-amplification, fft, eulerian]
status: current-code
---

# Motion amplification

## Purpose

Extract pre-rasterization Gaussian parameters over a video time sequence, band-pass their temporal deviations, scale selected parameter channels, and render the modified sequence.

**Implementation anchors:** `core/render_amp.py`, `core/motion_amp/renderer.py`, `orchestrator/pipeline/vendored/cuda/amp.py`, `orchestrator/pipeline/stages/amp.py`.

## Mean-anchored Eulerian displacement amplification

For one scalar component of one Gaussian parameter, let $v_t$ be its value at frame $t=0,\ldots,T-1$ and

$$
\bar v=\frac1T\sum_tv_t,\qquad d_t=v_t-\bar v.
$$

For relative lower/upper bounds $(f_l,f_h)$, define a mask $M$ over real-FFT bins and compute

$$
\widetilde d=\mathcal F^{-1}\left(M_{[f_l,f_h]}\mathcal F(d)\right),
$$

$$
\boxed{\widetilde v_t=\bar v+a\widetilde d_t.}
$$

The implementation uses orthonormal `rfft`/`irfft` and passes `n=T` on inverse transform so odd frame counts work. With a full-band filter and $a=1$, the operation is an exact identity up to numerical precision and domain sanitization.

Because $d_t$ has zero mean, its DC coefficient is zero even when the lower bound includes DC. The mean is preserved separately.

## Frequency convention

`rfftfreq(T)` uses cycles per sample, with maximum bin frequency $f_{max}$ (0.5 for even $T$). User bounds are relative:

$$
f_l^{abs}=f_l f_{max},\qquad f_h^{abs}=f_h f_{max}.
$$

Bins satisfying both inclusive comparisons survive:

$$
f_l^{abs}\le f_b\le f_h^{abs}.
$$

Bounds are not physical Hz unless converted using the output/video sampling rate. Length-one bounds broadcast to all channels; otherwise eight entries are required.

## Parameter channels

Exactly eight factors are required in this order:

| Slot | Name | Amplified quantity |
|---:|---|---|
| 0 | `pos3d` | final deformed 3D centers |
| 1 | `pos2d` | screen-space auxiliary means |
| 2 | `scale` | activated physical scales |
| 3 | `rotation` | activated quaternions |
| 4 | `opacity` | sigmoid-activated opacities |
| 5 | `SHs` | deformed SH features |
| 6 | `color` | precomputed RGB, if present |
| 7 | `cov3D` | precomputed covariance, if present |

`-1` is the only permitted negative value and skips a channel. Zero collapses the filtered deviation to its temporal mean; it does not mean “skip.” If every frame value in a channel is `None`, that channel is also skipped.

Amplification happens **after** deformation and after scale/rotation/opacity activation, unlike the residual arithmetic in [[04-deformation-network]].

## Four current method names

| Method | Mathematical operation | Memory/processing distinction |
|---|---|---|
| `eulerian` | mean-anchored equation above | full Gaussian tensor |
| `eulerian_abs` | same equation | legacy name; no longer distinct math |
| `eulerian_mod` | same equation | chunks Gaussian axis into blocks of 1,024 |
| `eulerian_abs_mod` | same equation | chunked, with a different full-tensor staging order |

Chunking is exact because temporal means and FFTs are independent per Gaussian. “Segmented” in older descriptions means memory chunks, not semantic motion segments.

## Domain repair

After filtering:

$$
\mathbf s\leftarrow\max(\mathbf s,10^{-8}),
$$

$$
\alpha\leftarrow\operatorname{clamp}(\alpha,0,1),
$$

$$
\mathbf q\leftarrow
\frac{\mathbf q}{\max(\|\mathbf q\|_2,10^{-12})}.
$$

These repairs are necessary because amplification occurs after activation and the CUDA fork does not normalize quaternions itself.

## Low-VRAM and camera variants

`low_vram_mode` moves extracted frame data off GPU and transfers tensors as needed. It changes placement and performance, not the amplification equation. Low VRAM is also forwarded into frame extraction.

`frozen_cam` reuses frame zero’s rasterizer settings for every output frame while using each frame’s amplified parameters. This isolates motion from camera changes.

## CLI and orchestrator constraints

Frequency lists must both have length one or eight. Unknown methods raise an error. The script’s `--amp_factors` parser is integer-typed; the orchestrator therefore rejects non-integer resolved factors before container execution, even though its config schema stores numbers as floats.

The stage writes the video to `<model_path>/video/<video_path>` plus rendered frames and GT frames under the model’s video output tree.

> [!warning] No per-part segmentation input
> `amp.default` has only `inputs = ("model",)`. It does not read `segmentation_*.npz` or ROI labels. Consequently the four FFT methods amplify selected parameter channels for every eligible Gaussian, not selected motion parts.
>
> [[05-deformation-dispatch]] has a separate `component_gain` for structured soft components, but the current `render_amp.py` path does not expose it.

## Related notes

[[05-deformation-dispatch]] · [[07-soft-motion-components]] · [[12-rendering-and-rasterization]] · [[20-segmentation-evaluation]] · [[22-orchestrator-and-artifacts]]
