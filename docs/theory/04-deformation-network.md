---
title: Deformation network
tags: [4dgs, theory, deformation, mlp]
status: current-code
---

# Deformation network

## Purpose

Decode HexPlane spacetime features into time-dependent residuals for every Gaussian parameter channel.

**Implementation anchors:** `core/scene/deformation.py`, `core/scene/grid.py`.

## Fourier feature encoding

Position, stored log-scale, and stored quaternion are encoded as

$$
\gamma(v)=
\left[v,\;\sin(2^0v),\ldots,\sin(2^{L-1}v),\;
\cos(2^0v),\ldots,\cos(2^{L-1}v)\right],
$$

applied elementwise by `poc_fre`. Opacity and SH features are passed without this encoding. The HexPlane query itself uses the original 3D position, not the expanded position encoding.

## Base network topology

With base settings `defor_depth: 0`, `net_width: 128`, and two HexPlane scales, the feature trunk is simply

$$
\mathbf z_i(t)=W_h\mathbf h_i(t)+\mathbf b_h,
\qquad \mathbf h_i(t)\in\mathbb R^{32},\quad
\mathbf z_i(t)\in\mathbb R^{128}.
$$

Each output head has the form

$$
\mathbf y=W_2\operatorname{ReLU}
\left(W_1\operatorname{ReLU}(\mathbf z)+\mathbf b_1\right)+\mathbf b_2.
$$

| Head | Output width | Target |
|---|---:|---|
| `pos_deform` | 3 | center residual |
| `scales_deform` | 3 | log-scale residual |
| `rotations_deform` | 4 | quaternion residual or multiplicative quaternion |
| `opacity_deform` | 1 | opacity-logit residual |
| `shs_deform` | 48 | $16\times3$ SH residual |

If `defor_depth > 0`, additional ReLU/linear blocks are inserted into the trunk. Linear layers use Xavier-uniform initialization.

## Residual composition

Let $m_i$ be the deformation mask, normally $m_i=1$. With all channel toggles enabled, the base equations are

$$
\boldsymbol\mu_i^{hex}=\boldsymbol\mu_i m_i+\Delta\boldsymbol\mu_i(t),
$$

$$
\mathbf s_i^{\log,hex}=\mathbf s_i^{\log}m_i+\Delta\mathbf s_i^{\log}(t),
$$

$$
o_i^{hex}=o_i m_i+\Delta o_i(t),
$$

$$
\mathbf f_i^{hex}=\mathbf f_i m_i+\Delta\mathbf f_i(t).
$$

With the default all-ones mask these are ordinary additive residuals. Scale, opacity, and SH heads are disabled by `no_ds`, `no_do`, and `no_dshs`; `no_dx` disables position deformation.

### Rotation variants

Default additive quaternion deformation:

$$
\mathbf q_i^{hex}=\mathbf q_i+\Delta\mathbf q_i(t).
$$

When `apply_rotation` is enabled:

$$
\mathbf q_i^{hex}=\Delta\mathbf q_i(t)\otimes\mathbf q_i.
$$

Standard rendering normalizes the resulting quaternion. These quaternion offsets are not an axis-angle parameterization.

## Optional masks and alternate paths

### `empty_voxel`

A trainable dense $64^3$ one-channel grid is trilinearly sampled at canonical position to produce $m_i$. It multiplies the **canonical** terms in position, scale, opacity, and SH composition while residuals are added. Rotation composition does not use this mask. The grid is initialized to one. The source argument labels this experimental path “useless”; it is disabled in current base and scene presets.

### `static_mlp`

A small ReLU MLP maps the hidden feature to a scalar mask $m_i$. Despite its name, it is not the base static-scene model and is disabled in current presets. The separate `forward_static` method is not used by the shared fine-stage dispatch.

### `no_grid`

The feature trunk receives $(\gamma(\mathbf x),t)$ through a four-dimensional linear input instead of querying HexPlane. The output heads remain present.

### Channel switches

`no_dx`, `no_ds`, `no_dr`, `no_do`, and `no_dshs` independently bypass position, scale, rotation, opacity, and SH deformation. The base `multipleview` preset enables position, scale, rotation, opacity, and SH changes (`no_do` and `no_dshs` are false, and the other inherited switches are false).

## Dormant time network

`deform_network` constructs `timenet`, a small MLP for encoded timestamps, and includes its parameters in the MLP optimizer group. However, the active forward path comments out both time encoding and `timenet` evaluation. Time reaches the model through HexPlane or the `no_grid` input instead. Do not count `timenet` as an active temporal decoder.

## Inputs and outputs

**Inputs:** canonical center, log-scale, quaternion, opacity logit, SH features, and normalized time.

**Outputs:** deformed values in those same stored domains. Activation functions and rasterization happen later. Structured position/rotation motion may then be added by [[05-deformation-dispatch]].

## Related notes

[[02-gaussian-representation]] · [[03-hexplane-field]] · [[05-deformation-dispatch]] · [[06-fourier-rigid-head]] · [[07-soft-motion-components]]
