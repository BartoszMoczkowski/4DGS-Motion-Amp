---
title: Rendering and rasterization
tags: [4dgs, theory, rendering, rasterization, splatting]
status: current-code
---

# Rendering and rasterization

## Purpose

Project the deformed Gaussian set into a camera, evaluate view-dependent appearance, and composite depth-sorted Gaussian footprints into RGB and depth images.

**Implementation anchors:** `core/gaussian_renderer/__init__.py`, `submodules/depth-diff-gaussian-rasterization/cuda_rasterizer/forward.cu`, `core/render.py`.

## Render-time sequence

For a camera and timestamp:

1. construct rasterization settings from intrinsics, extrinsics, image size, background, and active SH degree;
2. obtain deformed parameters through [[05-deformation-dispatch]];
3. activate scales by $\exp$, rotations by normalization, and opacity by sigmoid;
4. pass SH features or precomputed RGB to the rasterizer;
5. rasterize RGB, per-Gaussian screen radii, and depth;
6. retain screen-space gradients and visibility for densification.

A zero-valued `means2D` tensor with retained gradients supplies the screen-space derivative used by [[09-training-and-densification]].

## Projection and 2D covariance

For a 3D covariance $\Sigma$ and camera rotation $W$, the rasterizer uses the local projective Jacobian $J$:

$$
\Sigma_{2D}=J^\top W^\top\Sigma WJ.
$$

For view-space point $(x,y,z)$ and focal lengths $(f_x,f_y)$:

$$
J=
\begin{bmatrix}
f_x/z&0&-f_xx/z^2\\
0&f_y/z&-f_yy/z^2\\
0&0&0
\end{bmatrix}.
$$

The implementation clamps normalized $x/z$ and $y/z$ to $\pm1.3\tan(FoV/2)$ before evaluating $J$. It adds 0.3 to both diagonal entries of the retained $2\times2$ covariance as an antialiasing/low-pass term.

For pixel displacement $\Delta\mathbf u$ from the projected center, the unnormalized Gaussian weight is

$$
G(\Delta\mathbf u)=
\exp\left(-\frac12\Delta\mathbf u^\top
\Sigma_{2D}^{-1}\Delta\mathbf u\right).
$$

## Opacity and front-to-back compositing

With Gaussian maximum opacity $\alpha_i^{max}$:

$$
\alpha_i=\min\left(0.99,\alpha_i^{max}G_i(\Delta\mathbf u)\right).
$$

Contributions below $1/255$ are skipped. Processing Gaussians front to back, transmittance and color are

$$
T_0=1,\qquad
C=\sum_iT_i\alpha_i\mathbf c_i,
\qquad
T_{i+1}=T_i(1-\alpha_i).
$$

With background color $\mathbf b$ and final transmittance $T$:

$$
C_{out}=C+T\mathbf b.
$$

The rasterizer stops adding contributions when $T(1-\alpha)<10^{-4}$. It also computes alpha-weighted view-space depth:

$$
D=\sum_iT_i\alpha_i z_i.
$$

This $D$ is not divided by accumulated opacity. [[19-roi-generation]] uses it for mask-lifting occlusion tests.

## Appearance paths

- Default: the CUDA rasterizer evaluates active SH coefficients along the view direction.
- `convert_SHs_python`: Python evaluates SH and clamps RGB to nonnegative values. This optional branch uses `pc.get_features` and canonical centers, so it ignores SH deformation and computes view directions from canonical rather than deformed positions.
- `override_color`: supplied RGB replaces SH evaluation; used for cluster coloring.

When `pipe.compute_cov3D_python` is enabled, `pc.get_covariance(...)` is evaluated before deformation dispatch; that optional precomputed-covariance path therefore uses canonical scale and rotation. The scale/rotation path instead applies their deformed values.

For the SH color convention, see [[02-gaussian-representation]].

## Standard versus amplified rendering

`core/render.py` evaluates and rasterizes each requested view directly. [[21-motion-amplification]] instead uses `core/motion_amp/renderer.py::render_mod` to extract all pre-rasterization parameter frames, modifies them, and only then invokes the rasterizer. Both use the shared deformation dispatcher.

`frozen_cam` in amplification reuses frame zero’s rasterizer settings while retaining each frame’s Gaussian parameters. Ordinary rendering does not implicitly freeze cameras.

## Gradients and visibility

Gaussians with radius zero are treated as culled/invisible. Their densification statistics are not updated. RGB, depth, final means, radii, visibility, and screen-space tensors are returned in the render package; trajectory supervision consumes `means3D_final` directly.

## Related notes

[[02-gaussian-representation]] · [[05-deformation-dispatch]] · [[09-training-and-densification]] · [[20-segmentation-evaluation]] · [[21-motion-amplification]]
