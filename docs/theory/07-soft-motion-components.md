---
title: Soft motion components
tags: [4dgs, theory, structured-motion, components, em]
status: opt-in
---

# Soft motion components

## Purpose

Learn a small set of shared rigid trajectories while allowing every Gaussian to retain its free-form HexPlane residual. Soft responsibilities avoid a hard ROI and permit gradual reassignment during training.

**Implementation anchors:** `core/scene/motion_components.py`, `core/train.py::_initialize_components_from_residuals`, `core/scene/deformation_dispatch.py`.

## Responsibility simplex

Each Gaussian has $K$ trainable logits $z_{i1},\ldots,z_{iK}$ and a fixed null logit $z_{i0}=0$:

$$
[q_{i0},q_{i1},\ldots,q_{iK}]
=\operatorname{softmax}([0,z_{i1},\ldots,z_{iK}]),
$$

$$
q_{i0}+\sum_{k=1}^{K}q_{ik}=1.
$$

The null responsibility means **unassigned to a shared component**, not static. A point with $q_{i0}=1$ still moves through HexPlane.

## Candidate rigid displacement

Each component $k$ has pivot $\mathbf c_k$, translation $\mathbf T_k(t)$, and axis-angle rotation $\boldsymbol\omega_k(t)$. With $R_k(t)=\exp([\boldsymbol\omega_k(t)]_\times)$:

$$
\mathbf g_{ik}(t)
=(R_k(t)-I)(\mathbf x_i-\mathbf c_k)+\mathbf T_k(t).
$$

Rodrigues rotation uses a second-order Taylor expansion for very small angles. Axis-angle vectors are converted to normalized quaternions with stable small-angle series.

## Combined deformation

For training iteration $\tau$, a linear ramp is

$$
\alpha(\tau)=
\begin{cases}
0,&\tau<\tau_0,\\
(\tau-\tau_0)/\max(\tau_1-\tau_0,1),&\tau_0\le\tau<\tau_1,\\
1,&\tau\ge\tau_1.
\end{cases}
$$

Offline inference uses $\alpha=1$. The final position and rotation are

$$
\boldsymbol\mu_i(t)=\boldsymbol\mu_i^{hex}(t)
+\gamma\alpha(\tau)\sum_kq_{ik}\mathbf g_{ik}(t),
$$

$$
\overline{\boldsymbol\omega}_i(t)
=\gamma\alpha(\tau)\sum_kq_{ik}\boldsymbol\omega_k(t),
\qquad
\mathbf q_i(t)=\operatorname{quat}(\overline{\boldsymbol\omega}_i(t))
\otimes\mathbf q_i^{hex}(t).
$$

Here $\gamma$ is the dispatch-level `component_gain`, normally one. Components modify position and rotation; scale, opacity, and SH remain HexPlane outputs.

## Trajectory variant A: Fourier

A periodic component uses normalized translation axis $\mathbf u_k$, rotation axis $\mathbf v_k$, base frequency $f_k$, and harmonics $h=1,\ldots,H$:

$$
\mathbf T_k(t)=
\sum_h\left(a_{kh}^{eff}\cos(2\pi h f_k t_{\mathrm{sec}})
+b_{kh}^{eff}\sin(2\pi h f_k t_{\mathrm{sec}})\right)\mathbf u_k,
$$

$$
\boldsymbol\omega_k(t)=
\sum_h\left(c_{kh}\cos(2\pi h f_k t_{\mathrm{sec}})
+d_{kh}\sin(2\pi h f_k t_{\mathrm{sec}})\right)\mathbf v_k.
$$

Physical time is $t_{\mathrm{sec}}=t_{\mathrm{norm}}F/f_s$. Construction rejects any harmonic meeting or exceeding Nyquist:

$$
hf_0<\frac{f_s}{2}.
$$

### Smooth amplitude bound

For raw harmonic amplitude $\rho=\sqrt{a^2+b^2+10^{-12}}$ and maximum $A_{max}$:

$$
\rho_{eff}=A_{max}\tanh\left(\frac{\rho}{A_{max}}\right),
\qquad
(a^{eff},b^{eff})=\frac{\rho_{eff}}{\rho}(a,b).
$$

This bounds each harmonic smoothly without a nondifferentiable parameter clamp. If enabled, frequency learning is bounded to $\pm15\%$ of $f_0$ by a `tanh` offset.

## Trajectory variant B: Chebyshev

For non-periodic smooth motion, normalized time is

$$
u=\operatorname{clamp}\left(2\frac{t-t_{min}}{t_{max}-t_{min}}-1,-1,1\right).
$$

The basis satisfies

$$
B_0(u)=1,\qquad B_1(u)=u,\qquad
B_m(u)=2uB_{m-1}(u)-B_{m-2}(u).
$$

Independent coefficient matrices produce

$$
\mathbf T_k(t)=\sum_{m=0}^{D}\mathbf a_{km}B_m(u),
\qquad
\boldsymbol\omega_k(t)=\sum_{m=0}^{D}\mathbf b_{km}B_m(u).
$$

## Warm start and optimization

At `ramp_start_iter`, the current trainer samples 16 HexPlane residual times, computes mean absolute residual magnitude per point, and marks approximately the top 15% as movers. It estimates a dominant axis with SVD and fits the first Fourier harmonic by least squares. Amplitude is clipped during initialization to $[0.002,0.025]$ scene units. Mover logits are set to $+1$, others to $-5$.

Component trajectories and per-point logits have separate learning rates. Component gradients are norm-clipped. Runtime telemetry asserts finite gradients and raises on configured shared-amplitude or per-point-displacement safety breaches.

## Residual and amplitude losses

The residual penalty encourages component-assigned points to leave less motion to HexPlane:

$$
L_{res}=\lambda_{max}\alpha
\frac{\sum_i(1-\operatorname{sg}(q_{i0}))\|\mathbf h_i\|_2^2}
{\sum_i(1-\operatorname{sg}(q_{i0}))+10^{-6}}.
$$

Responsibilities are detached in this weighting so the optimizer cannot reduce the loss merely by making $q_0$ large.

For effective harmonic amplitude $A_{kh}$ and reference $A_{ref}$:

$$
L_{amp}=\lambda_{amp}\sum_{k,h}
\left(\frac{\max(0,A_{kh}-A_{ref})}{A_{ref}}\right)^2.
$$

## EMA responsibility variant

At configured intervals, the trainer can compare HexPlane residuals with candidate component displacements:

$$
E_{i0}=\operatorname{mean}_t\|\mathbf h_i(t)\|^2,\qquad
E_{ik}=\operatorname{mean}_t\|\mathbf h_i(t)-\mathbf g_{ik}(t)\|^2,
$$

$$
q^{target}_{i\cdot}=\operatorname{softmax}(-E_{i\cdot}/(2\sigma^2)),
\qquad
q^{new}_{ik}=(1-\beta)q_{ik}+\beta q^{target}_{ik},
$$

then recover logits as $z_{ik}=\log(q^{new}_{ik}/q^{new}_{i0})$. The W4 preset uses $\beta=0.1$ every 250 iterations after ramp start.

## Current status

- `turbine_r1_missing_6_w4_e3`: fixed $K=1$, Fourier, ramp 1,000–3,000, HexPlane residual retained.
- `turbine_r1_missing_6_w5_e4`: adds split hypotheses from [[08-component-split-merge]].
- Fourier and Chebyshev modules coexist; a run selects one type for all initial components.
- Loading reconstructs saved component types and state. Configuration-specific constructor limits should still be checked when comparing across differently configured runs.

## Related notes

[[05-deformation-dispatch]] · [[06-fourier-rigid-head]] · [[08-component-split-merge]] · [[10-losses-and-regularization]] · [[21-motion-amplification]]
