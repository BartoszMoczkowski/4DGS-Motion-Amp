---
title: Gaussian representation
tags: [4dgs, theory, gaussians, spherical-harmonics]
status: current-code
---

# Gaussian representation

## Purpose

Represent the canonical scene as an anisotropic 3D Gaussian mixture whose geometry, appearance, and opacity can be optimized and deformed over time.

**Implementation anchors:** `core/scene/gaussian_model.py`, `core/utils/general_utils.py`, `core/utils/sh_utils.py`.

## Per-Gaussian state

For Gaussian $i$, the trainable canonical state is

$$
\theta_i=(\boldsymbol\mu_i,\mathbf s_i^{\log},\mathbf q_i,o_i,\mathbf f_i^{dc},\mathbf F_i^{rest}).
$$

| Stored quantity | Shape | Render-time interpretation |
|---|---:|---|
| Center $\boldsymbol\mu_i$ | $3$ | direct 3D position |
| Log-scale $\mathbf s_i^{\log}$ | $3$ | $\mathbf s_i=\exp(\mathbf s_i^{\log})$ |
| Quaternion $\mathbf q_i$ | $4$ | normalized before standard rendering |
| Opacity logit $o_i$ | $1$ | $\alpha_i^{max}=\sigma(o_i)$ |
| DC SH features | $1\times3$ | view-independent color term |
| Remaining SH features | $15\times3$ | view-dependent color at maximum degree 3 |

The SH tensor exposed to deformation has shape $[N,16,3]$. During training the active SH degree starts at zero and increases every 1,000 iterations until the configured maximum is reached.

## Covariance

With physical scales $\mathbf s_i$ and rotation matrix $R(\mathbf q_i)$, define

$$
S_i=\operatorname{diag}(\mathbf s_i),\qquad
L_i=R_iS_i,
$$

so the world-space covariance is

$$
\Sigma_i=L_iL_i^\top=R_iS_i^2R_i^\top.
$$

The renderer can either compute covariance in Python or pass scales and rotations to the CUDA rasterizer. A `scaling_modifier` multiplies all three scales.

> [!note] Quaternion normalization detail
> Standard Python rendering normalizes quaternions after deformation. The current CUDA helper does **not** normalize them again internally. Motion amplification therefore explicitly re-normalizes amplified quaternions before rasterization.

## Initialization from the point cloud

For initial RGB color $\mathbf c_i$, the DC coefficient is initialized by the RGB-to-SH conversion; all higher coefficients start at zero. Initial rotations are identity quaternions $(1,0,0,0)$ and initial opacity is

$$
\sigma(o_i)=0.1
\quad\Longleftrightarrow\quad
o_i=\operatorname{logit}(0.1).
$$

Nearest-neighbor squared distances $d_i^2$ determine isotropic initial scales:

$$
d_i^2\leftarrow\max(d_i^2,10^{-7}),\qquad
\mathbf s_i^{\log}=
\begin{bmatrix}
\tfrac12\log d_i^2\\
\tfrac12\log d_i^2\\
\tfrac12\log d_i^2
\end{bmatrix}.
$$

Centers and colors come directly from the converted cloud. The deformation network is moved to the same CUDA device and receives the scene AABB.

## Deformed state

At time $t$, the deformation system produces

$$
\theta_i(t)=\mathcal D(\theta_i,t).
$$

The base decoder outputs residual values in the **stored parameter domains**: a position offset, log-scale offset, quaternion offset or product, opacity-logit offset, and SH-feature offset. Only afterwards does standard rendering apply $\exp$, quaternion normalization, and sigmoid. This ordering matters for [[21-motion-amplification]], which instead filters activated scales, normalized rotations, and sigmoid opacities.

## Appearance evaluation

For view direction $\mathbf d$, color is a degree-$L$ SH expansion:

$$
\mathbf c_i(\mathbf d)=
\max\left(\mathbf 0,\;0.5+\sum_{\ell=0}^{L}\sum_{m=-\ell}^{\ell}
\mathbf f_{i,\ell m}Y_{\ell m}(\mathbf d)\right).
$$

Here $L\le3$ during progressive training. The rasterizer can evaluate SH itself, or Python can precompute colors. An `override_color` bypasses learned SH and is used by cluster visualization.

## Persistence

A saved model includes:

- `point_cloud/iteration_<N>/point_cloud.ply` for canonical Gaussian parameters;
- `deformation.pth` for the HexPlane and decoder;
- optional deformation statistics;
- optional `motion_components.pth`, `motion_components_state.json`, and `motion_component_logits.pth`;
- optional `fourier_head.pth` and `fourier_head_state.json`.

Densification changes $N$, so any per-point state must be extended, inherited, or recomputed. Voxel ROIs avoid index fragility by testing position instead of storing point IDs.

## Related notes

[[01-scene-inputs-and-time]] · [[03-hexplane-field]] · [[04-deformation-network]] · [[09-training-and-densification]] · [[12-rendering-and-rasterization]]
