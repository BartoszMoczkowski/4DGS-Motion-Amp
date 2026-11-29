---
title: Losses and regularization
tags: [4dgs, theory, losses, regularization, training]
status: current-code
---

# Losses and regularization

## Purpose

Define the scalar objective optimized during coarse and fine reconstruction, including the currently active optional supervision and structured-motion priors.

**Implementation anchors:** `core/train.py`, `core/utils/loss_utils.py`, `core/scene/regulation.py`, `core/utils/general_utils.py::get_regularization_weights`.

## Total objective

A useful abstraction of the implemented fine-stage loss is

$$
L=L_{photo}
+\lambda_{DSSIM}(1-\operatorname{SSIM})
+L_{grid}
+L_{offset}
+L_{components}
+\lambda_{traj}L_{traj}.
$$

Only enabled terms are evaluated. Coarse training uses the image terms but not the fine-only regularizers/supervision. LPIPS code exists but its contribution is commented out.

## Photometric L1

For predicted and target pixel/channel values $\hat y_p,y_p$:

$$
L_1=\frac1P\sum_p|\hat y_p-y_p|.
$$

With continuous motion-mask weights $w_p$, it becomes sum-normalized:

$$
L_{photo}=\frac{\sum_pw_p|\hat y_p-y_p|}
{\max(\sum_pw_p,10^{-8})}.
$$

Weights are detached, so the mask itself is not optimized. See [[11-roi-and-supervision]] for weight construction.

## DSSIM

When `lambda_dssim` is nonzero, the trainer adds

$$
\lambda_{DSSIM}(1-\operatorname{SSIM}(\hat I,I)).
$$

The implementation uses an $11\times11$ Gaussian window with $\sigma=1.5$, $C_1=0.01^2$, and $C_2=0.03^2$:

$$
\operatorname{SSIM}=
\frac{(2\mu_1\mu_2+C_1)(2\sigma_{12}+C_2)}
{(\mu_1^2+\mu_2^2+C_1)(\sigma_1^2+\sigma_2^2+C_2)}.
$$

PSNR is computed for reporting and split/merge decisions, not added to the loss.

## HexPlane regularization

For a plane $P$, `compute_plane_smoothness` takes second differences along its first grid axis:

$$
D^2_{h}P_{c,u,v}=P_{c,u+2,v}-2P_{c,u+1,v}+P_{c,u,v},
$$

$$
S(P)=\operatorname{mean}_{c,u,v}(D^2_hP_{c,u,v})^2.
$$

Despite general TV terminology elsewhere, the active helper penalizes the mean squared **second difference along one axis**, not isotropic first-difference total variation.

The fine-stage grid loss is

$$
L_{grid}=
\lambda_{spatial}\sum_{s}\sum_{P\in\{xy,xz,yz\}}S(P)
+\lambda_{time}\sum_{s}\sum_{P\in\{xt,yt,zt\}}S(P)
+\lambda_1\sum_{s}\sum_{P\in\{xt,yt,zt\}}
\operatorname{mean}|1-P|.
$$

Base weights are $0.0002$, $0.001$, and $0.0001$ respectively. When pure rigid + static background fully bypasses HexPlane position/rotation, the trainer also skips this grid regularization path.

## Weight schedules

Before `regularizer_anneal_iter`, initial weights are retained. Afterwards:

- `step` switches immediately to configured final weights;
- `linear` interpolates from initial to final until `regularizer_anneal_end_iter`.

For interpolation fraction

$$
u=\frac{\tau-\tau_{start}}{\tau_{end}-\tau_{start}},
$$

each weight is $\lambda(u)=(1-u)\lambda_{init}+u\lambda_{final}$, clamped to the final value after the end. Negative or unset final values preserve the corresponding initial weight.

## Camera-offset prior

After the offset freeze iteration:

$$
L_{offset}=\lambda_{offset}
\sum_{k\ne ref}\left(\frac{\Delta\delta_k}{\sigma_{offset}}\right)^2.
$$

It penalizes deviation from fixed sidecar timing, not the absolute offset itself. The reference camera has structurally zero residual.

## Soft-component terms

The responsibility-weighted HexPlane residual $L_{res}$ and excess-amplitude prior $L_{amp}$ are defined in [[07-soft-motion-components]]. They are ramped or enabled only while components are active:

$$
L_{components}=L_{res}+L_{amp}.
$$

The current trainer also runs finite-gradient assertions and displacement/amplitude safety gates; these affect execution rather than adding differentiable penalties.

## Trajectory reprojection

When `lambda_trajectory > 0`, projected mean 2D displacement is compared with measured tracks, using Smooth L1 with $\beta=0.5$ by default:

$$
\operatorname{SmoothL1}(d)=
\begin{cases}
\frac{d^2}{2\beta},&|d|<\beta,\\
|d|-\frac\beta2,&\text{otherwise}.
\end{cases}
$$

Its full projection and data-source conventions are in [[11-roi-and-supervision]].

## Related notes

[[03-hexplane-field]] · [[07-soft-motion-components]] · [[09-training-and-densification]] · [[11-roi-and-supervision]]
