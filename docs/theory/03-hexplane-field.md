---
title: HexPlane field
tags: [4dgs, theory, hexplane, factorization]
status: current-code
---

# HexPlane field

## Purpose

Encode a continuous four-dimensional spacetime feature field using six learned two-dimensional planes instead of a dense 4D grid.

**Implementation anchors:** `core/scene/hexplane.py`, construction in `core/scene/deformation.py`.

## Coordinate normalization

A canonical point $\mathbf x=(x,y,z)$ is mapped into the scene AABB:

$$
\widetilde{\mathbf x}
=2\frac{\mathbf x-\mathbf b_{\min}}
{\mathbf b_{\max}-\mathbf b_{\min}}-\mathbf 1.
$$

The field query is $\mathbf v=(\widetilde x,\widetilde y,\widetilde z,t)$. Time is appended without AABB normalization; the model convention already places it near $[0,1)$.

## Six-plane factorization

For input dimension four and plane dimension two, `itertools.combinations(range(4), 2)` yields the fixed order

$$
(xy,\;xz,\;xt,\;yz,\;yt,\;zt).
$$

Each plane $P_j^{(s)}$ at scale $s$ stores $F$ feature channels. Bilinear interpolation produces

$$
\mathbf p_j^{(s)}(\mathbf v)=
\operatorname{bilinear}\left(P_j^{(s)},\mathbf v_{a_jb_j}\right)
\in\mathbb R^F,
$$

where $(a_j,b_j)$ is the plane’s coordinate pair. Out-of-grid samples use border padding.

Features are multiplied elementwise **within** a scale:

$$
\mathbf h^{(s)}(\mathbf x,t)=
\bigodot_{j=1}^{6}\mathbf p_j^{(s)}(\mathbf v).
$$

They are concatenated **across** scales:

$$
\mathbf h(\mathbf x,t)=
\operatorname{concat}_{s=1}^{S}\mathbf h^{(s)}
\in\mathbb R^{SF}.
$$

The multiplicative interaction lets spatial-only planes modulate time-containing planes while retaining a compact parameterization.

## Base shapes and resolutions

The base `multipleview` preset uses

$$
F=16,\qquad S=2,\qquad \text{multires}=[1,2],
$$

so $\mathbf h\in\mathbb R^{32}$. For multiplier $r_s$, the plane resolution is

$$
[64r_s,\;64r_s,\;64r_s,\;150].
$$

Only spatial axes are scaled. Temporal resolution stays 150 at every scale.

Each plane tensor has batch dimension one and $F$ feature channels. Its two spatial array axes are stored in reversed coordinate-pair order to match `grid_sample` conventions.

## Initialization

- Purely spatial planes $xy,xz,yz$: independent uniform values in $[0.1,0.5]$.
- Time-containing planes $xt,yt,zt$: initialized to one.

Initializing time planes to one makes them initially act like neutral multiplicative gates rather than injecting arbitrary temporal variation. The $L1$ time-plane regularizer in [[10-losses-and-regularization]] attracts them back toward one during fine training.

## Role in the full model

HexPlane does not directly output position or color. Its feature vector is the input to [[04-deformation-network]], whose heads predict Gaussian parameter residuals. Coarse training normally bypasses this query; fine training and all fine-stage inference use it.

## Alternative: `no_grid`

The decoder has an opt-in `no_grid` branch that replaces HexPlane features with the raw four-vector $(x,y,z,t)$ after positional encoding is applied to $xyz$. This is a different low-capacity path, not the base model. `empty_voxel` and `static_mlp` do not replace HexPlane; they alter decoder masks and are documented with the decoder.

## Complexity and inductive bias

A dense 4D grid would scale as $R_xR_yR_zR_t$ cells per feature. HexPlane instead stores

$$
F\sum_{s}\left(
R_{xy}^{(s)}+R_{xz}^{(s)}+R_{xt}^{(s)}
+R_{yz}^{(s)}+R_{yt}^{(s)}+R_{zt}^{(s)}
\right)
$$

values, where each term is the area of the corresponding plane. The factorization assumes that local 2D interactions are sufficient to explain the scene’s 4D variation. Highly independent motion at many unrelated locations can therefore leak spatially through shared planes; the structured alternatives in [[06-fourier-rigid-head]] and [[07-soft-motion-components]] address that limitation with stronger motion priors.

## Related notes

[[01-scene-inputs-and-time]] · [[04-deformation-network]] · [[05-deformation-dispatch]] · [[10-losses-and-regularization]]
