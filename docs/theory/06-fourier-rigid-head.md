---
title: Fourier rigid head
tags: [4dgs, theory, structured-motion, fourier, roi]
status: opt-in
---

# Fourier rigid head

## Purpose

Replace or augment free-form deformation inside an ROI with one auditable, shared, periodic rigid-body transform. This is the legacy structured-motion path, currently used by the `turbine_r1_missing_6_r11` preset family.

**Implementation anchors:** `core/scene/fourier_rigid.py`, initialization in `core/train.py`, invocation in `core/scene/deformation_dispatch.py`.

## Physical trajectory

Normalized model time is converted to seconds using the configured capture length $F$ and FPS $f_s$:

$$
t_{\mathrm{sec}}=t_{\mathrm{norm}}\frac{F}{f_s}
$$

when the input maximum is at most 1.05; otherwise input is interpreted as seconds.

The head learns orthonormal dominant and transverse translation axes $\mathbf u,\mathbf v$ and a unit rotation axis $\mathbf w$. For harmonics $n=1,\ldots,H$:

$$
a_u(t)=\sum_{n=1}^{H}A_n\sin(2\pi n f t_{\mathrm{sec}}+\phi_n),
$$

$$
a_v(t)=\sum_{n=1}^{H}B_n\sin(2\pi n f t_{\mathrm{sec}}+\psi_n),
$$

$$
\vartheta(t)=\sum_{n=1}^{H}\Theta_n\sin(2\pi n f t_{\mathrm{sec}}+\chi_n),
$$

$$
\mathbf T(t)=a_u(t)\mathbf u+a_v(t)\mathbf v.
$$

The transverse parameter vector is orthogonalized against $\mathbf u$ before normalization. If frequency learning is enabled, $f=f_0+\operatorname{clamp}(\Delta f,-0.5,0.5)$ Hz; otherwise $f=f_0$.

## Rigid point transform

For canonical point $\mathbf x_i$ and learned pivot $\mathbf c$, Rodrigues’ formula gives

$$
R(t)\mathbf y=
\mathbf y\cos\vartheta
+(\mathbf w\times\mathbf y)\sin\vartheta
+\mathbf w(\mathbf w^\top\mathbf y)(1-\cos\vartheta),
$$

where $\mathbf y=\mathbf x_i-\mathbf c$. The candidate rigid position and displacement are

$$
\mathbf x_i^{rig}(t)=\mathbf c+R(t)(\mathbf x_i-\mathbf c)+\mathbf T(t),
$$

$$
\mathbf g_i(t)=\mathbf x_i^{rig}(t)-\mathbf x_i.
$$

The corresponding unit quaternion is

$$
q_R(t)=
\begin{bmatrix}
\cos(\vartheta/2)\\
\mathbf w\sin(\vartheta/2)
\end{bmatrix}.
$$

All Gaussians in the ROI share $R(t)$ and $\mathbf T(t)$; only their canonical positions differ.

## Three composition modes

### Additive hybrid — default for this head

Inside the ROI:

$$
\boldsymbol\mu_i^{out}=\boldsymbol\mu_i^{hex}+\mathbf g_i,
\qquad
\mathbf q_i^{out}=q_R\otimes\mathbf q_i^{hex}.
$$

Outside the ROI, HexPlane output is unchanged. Both systems can explain the same oscillation, which can permit spatial leakage through HexPlane.

### Pure rigid — `fourier_head_pure_rigid: true`

Inside the ROI, HexPlane position and rotation are replaced:

$$
\boldsymbol\mu_i^{out}=\mathbf x_i^{rig},
\qquad
\mathbf q_i^{out}=q_R\otimes\mathbf q_i.
$$

Scale, opacity, and SH still come from the HexPlane decoder because this head only returns position and rotation.

### Static background — `fourier_head_static_background: true`

Meaningful together with pure rigid mode:

- inside ROI: pure rigid position and rotation;
- outside ROI: canonical position and rotation.

This closes the position/rotation HexPlane image-gradient path both inside and outside the ROI. It is a hard prior: ROI omissions become reconstruction error rather than learned background motion. The `r14` preflight and corrective `r11` turbine preset use this combination.

## ROI and training

ROI selection uses the shared mask → voxel → bbox chain in [[05-deformation-dispatch]]. A bbox can also be stored directly on the head as fallback. The head samples one timestamp per invocation, so the shared transform is well-defined for the current camera sample.

Initialization may read `trajectory_tracks.json` or `optical_offsets.json` to seed frequency, dominant-axis direction, and amplitude. The head has its own Adam optimizer, normally starting updates at `fourier_head_freeze_iter`.

The `turbine_r1_missing_6_r11` preset currently enables:

- fixed $f_0=5.691$ Hz and three harmonics;
- pure rigid + static background;
- voxel ROI;
- fixed sidecar offsets, with learnable offsets and trajectory loss disabled.

## Artifacts and interpretability

`fourier_head.pth` stores trainable parameters. `fourier_head_state.json` reports frequency, axes, pivot, harmonic amplitudes/phases, and composition flags. Amplitudes are directly readable in scene units and phases in degrees, unlike the distributed HexPlane representation.

## Limitations

- One shared rigid transform cannot represent multiple independently moving parts.
- It is a fallback only when active soft MotionComponents are absent.
- Pure/static flags constrain position and rotation, not every Gaussian channel.
- A poor ROI directly limits the model, especially in static-background mode.

## Related notes

[[05-deformation-dispatch]] · [[07-soft-motion-components]] · [[10-losses-and-regularization]] · [[11-roi-and-supervision]]
