---
title: Deformation dispatch
tags: [4dgs, theory, deformation, dispatch, ablation]
status: current-code
---

# Deformation dispatch

## Purpose

Provide one deformation path for training, ordinary rendering, trajectory extraction, and motion amplification so that offline motion analysis cannot silently use a different model than training.

**Implementation anchor:** `core/scene/deformation_dispatch.py::dispatch_deformation`.

## Shared call sites

The dispatcher is used by:

1. `core/gaussian_renderer/__init__.py::render`;
2. `core/utils/render_utils.py::get_state_at_time`;
3. `core/motion_amp/renderer.py::render_mod`;
4. structured-residual computation in `core/train.py` and its identical vendored copy.

It accepts raw stored parameters and returns final position, scale, rotation, opacity, and SH values before the usual activations.

## Stage selection

### Ordinary coarse stage

Without `gated_coarse`, all parameters are returned unchanged:

$$
\mathcal D_{\mathrm{coarse}}(\theta,t)=\theta.
$$

The coarse model therefore learns a static canonical reconstruction even though the decoder exists.

### Gated coarse diagnostic

With `pipe.gated_coarse`, an ROI is resolved and only selected Gaussians are deformed. If no usable ROI is found, the implementation falls back to deforming the whole set. Position, scale, rotation, opacity, and SH are all affected by this coarse query; structured motion components are not applied in the coarse branch.

### Fine stage

The normal order is:

1. evaluate the HexPlane residual decoder for every channel;
2. if active soft [[07-soft-motion-components]] exist, apply their position and rotation contribution;
3. otherwise, if a [[06-fourier-rigid-head]] exists, apply it as the legacy fallback.

MotionComponents take precedence. The Fourier head is not stacked on top of an active MotionComponents instance.

## Branch ablations

`motion_branch` supports four implemented branches.

| Branch | Position path | Other channels | Status |
|---|---|---|---|
| `combined` | HexPlane + active structured motion | HexPlane residuals | default |
| `canonical` | canonical values | canonical values | diagnostic |
| `hexplane_only` | HexPlane only | HexPlane residuals | fine-stage diagnostic |
| `component_only` | structured component applied to canonical position/rotation | canonical scale, opacity, SH | fine-stage diagnostic |

`hexplane_only` and `component_only` reject coarse-stage use. `canonical` returns a zero HexPlane residual if residual output was requested.

For `component_only`, the HexPlane position is set to canonical position before MotionComponents are evaluated, and the legacy Fourier head can still act as fallback when components are absent.

## Component gain

When soft components are active, the dispatcher forwards a scalar `component_gain` $\gamma$:

$$
\boldsymbol\mu_i(t)=
\boldsymbol\mu_i^{hex}(t)
+\gamma\alpha(\tau)\sum_{k=1}^{K}q_{ik}\mathbf g_{ik}(t).
$$

Rotations use the same scaled tangent-space component. $\gamma=1$ is the trained path; $\gamma=0$ exactly removes the component contribution. This is useful for gain-invariance tests and selective structured-motion amplification.

> [!warning] Not the `render_amp.py` factor list
> The current amplification CLI does not expose `component_gain`. Its eight factors operate on whole parameter channels after deformation. See [[21-motion-amplification]].

## ROI resolution for gated/legacy paths

The renderer resolves an ROI in this order:

1. per-point `_roi_mask`;
2. positional voxel grid `_roi_grid`;
3. axis-aligned `pipe.roi_bbox`;
4. no ROI.

The voxel grid is preferred for training because it survives densification. See [[11-roi-and-supervision]].

## Residual return

`return_residual=True` additionally returns

$$
\mathbf h_i(t)=\boldsymbol\mu_i^{hex}(t)-\boldsymbol\mu_i.
$$

This is the free-form residual used by soft-component residual regularization and warm-start logic. It does not include the structured contribution.

## Related notes

[[04-deformation-network]] · [[06-fourier-rigid-head]] · [[07-soft-motion-components]] · [[12-rendering-and-rasterization]] · [[13-trajectory-extraction]] · [[21-motion-amplification]]
