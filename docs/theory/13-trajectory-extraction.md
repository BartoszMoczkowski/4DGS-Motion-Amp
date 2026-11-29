---
title: Trajectory extraction
tags: [4dgs, theory, trajectories, segmentation, sampling]
status: current-code
---

# Trajectory extraction

## Purpose

Turn a trained continuous deformation model into a dense, finite per-Gaussian trajectory tensor suitable for CPU motion-segmentation algorithms and MultiBodySync inference.

**Implementation anchors:** `orchestrator/pipeline/vendored/cuda/seg_extract.py`, `core/utils/render_utils.py::get_state_at_time`, `orchestrator/pipeline/stages/seg_extract.py`.

## Time samples

For `n_times` $=T$, extraction uses

$$
t_j=\frac{j}{T},\qquad j=0,\ldots,T-1,
$$

implemented as `np.linspace(0, 1, T, endpoint=False)`. No camera rasterization is needed: a lightweight object carrying only `.time` is passed to the shared state evaluator.

## Deformed trajectory

At each $t_j$, the fine-stage dispatcher returns final positions $\mathbf p_i(t_j)$, including active soft components or the legacy Fourier fallback. The output arrays are

$$
X=\operatorname{canonical\_xyz}\in\mathbb R^{N\times3},
$$

$$
\mathcal P=\operatorname{traj}\in\mathbb R^{N\times T\times3},
\qquad
\mathcal P_{i,j,:}=\mathbf p_i(t_j),
$$

plus activated opacity $\boldsymbol\alpha\in[0,1]^N$ and sample times $\mathbf t\in\mathbb R^T$.

Extraction runs with gradients disabled. Canonical positions and sigmoid-activated opacity are saved separately from the time series.

## Artifact contract

The stage writes `runs/<run_id>/trajectories.npz` with:

| Key | Shape | Meaning |
|---|---|---|
| `canonical_xyz` | $[N,3]$ | canonical Gaussian centers |
| `traj` | $[N,T,3]$ | deformed positions |
| `opacity` | $[N]$ | sigmoid-activated canonical opacity |
| `times` | $[T]$ | normalized sample times |

All five segmentation implementations consume the first three arrays as needed; MBS also consumes `times`. Segmentation outputs generally use `points = canonical_xyz`.

## Sampling and aliasing

The deformation field may be continuous, but every downstream FFT operates on this sampled sequence. A periodic signal with $c$ cycles per clip appears in bin $c$ only if sampling resolves it. The practical Nyquist condition is

$$
c<\frac{T}{2}.
$$

The stage warns when `n_times` is below the capture’s frame count. Grid scenes use `grid_seg` with $T=240$ rather than the earlier 60 samples, because 60-sample extraction aliased fast periodic motion and invalidated frequency-calibrated denoising, Kabsch initialization, and related diagnostics.

Increasing $T$ cannot recover information absent from the trained model, but it prevents an additional sampling bottleneck after training.

## Consistency guarantee

Trajectory extraction calls the same [[05-deformation-dispatch]] as training and rendering. It therefore includes active structured position/rotation motion rather than querying only HexPlane. Offline component inference uses ramp $\alpha=1$.

## Related notes

[[01-scene-inputs-and-time]] · [[05-deformation-dispatch]] · [[14-rigidity-graph-segmentation]] · [[15-rigid2-spectral-segmentation]] · [[18-multibodysync-segmentation]] · [[22-orchestrator-and-artifacts]]
