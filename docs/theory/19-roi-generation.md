---
title: ROI generation
tags: [4dgs, theory, segmentation, roi, masks]
status: current-code
---

# ROI generation

## Purpose

Produce a per-Gaussian `roi_mask.npz` that restricts segmentation to a machine/moving region. Three concurrent implementations exist: trajectory motion gating, multi-view mask lifting, and a ground-truth oracle.

**Implementation anchors:** `orchestrator/pipeline/stages/roi_*.py`, `orchestrator/pipeline/vendored/host/motion_gate.py`, `orchestrator/pipeline/vendored/cuda/mask_lift.py`.

## Shared artifact and gating convention

The artifact contains:

- `roi_mask`: boolean $[N]$;
- `snr`: floating diagnostic $[N]$.

After a segmentation algorithm has produced labels, non-floater points outside the ROI are set to **`-2`**. Existing `-1` labels remain unchanged. ROI gating does not rerun clustering inside the mask; it overwrites labels outside it.

> [!note] Not the training voxel ROI
> This post-training artifact is distinct from `roi_voxels.npz` in [[11-roi-and-supervision]], which gates deformation during training.

## Variant A: `roi.motion_gate`

### Band-limited energy

Trajectories are band-passed around an automatically detected or supplied drive bin and its harmonics. For denoised trajectory $\widetilde{\mathbf p}_i(t)$:

$$
E_i=\sum_{a\in\{x,y,z\}}\operatorname{Var}_t\widetilde p_{i,a}(t).
$$

A log-Otsu threshold $\tau_E$ gives the initial moving set $M=\{i:E_i>\tau_E\}$ and reported SNR $E_i/\tau_E$.

### Degenerate/no-signal fallback

The gate returns all-true if thresholding is degenerate, no point passes, more than 95% pass, or

$$
\max_iE_i<r_{min}\operatorname{quantile}_{0.25}(E),
$$

with default $r_{min}=10$. This avoids splitting pure noise in an all-static scene. In this fallback, reported SNR is set to one rather than computed from an invalid threshold.

### Graph dilation

A canonical kNN graph expands the moving set by `dilation_hops`: every edge touching the current ROI adds both endpoints. Default hops in the core function is zero; presets/wrappers can request more.

### Rigidity-lock readmission

Noise $\sigma_d$ is calibrated from raw trajectories on initially static-static edges. Candidate edges connect an initially moving point to a point still outside the dilated ROI. An outside endpoint is readmitted if any candidate edge satisfies

$$
s_{ij}<r_{readmit}\sigma_d,
$$

with default $r_{readmit}=3$. Anchoring candidates on the original moving set prevents readmission from cascading through static-static edges introduced by dilation.

## Variant B: `roi.mask_lift`

### Projection and visibility

At reference time, deformed centers are projected into every camera with an available 2D mask. A point is in the candidate image set if its NDC coordinates and rounded pixel coordinates are in bounds.

The renderer supplies depth $D_c(u,v)$. A point passes the occlusion test when

$$
|z_i^{view}-D_c(u_i,v_i)|<\tau_z,
$$

with default $\tau_z=0.02$. Only visible points enter the vote denominator.

### Multi-view voting

For camera $c$:

$$
n_i=\sum_c\mathbb1[visible_{ic}\land mask_c(u_i,v_i)],
$$

$$
d_i=\sum_c\mathbb1[visible_{ic}],\qquad
v_i=\frac{n_i}{\max(d_i,10^{-8})}.
$$

The initial ROI is $v_i>v_{thresh}$, strictly greater than the configured threshold (default 0.5). Points never visible in a masked camera have vote zero. Canonical kNN graph dilation then fills interior holes, default one hop.

This variant needs trained-model depth rendering and therefore runs in the CUDA environment.

## Variant C: `roi.mask_oracle`

GT points and labels are nearest-neighbor aligned to canonical trajectory points:

$$
\ell_i=\ell^{GT}_{\operatorname{NN}(\mathbf x_i)}.
$$

The oracle ROI uses a dataset-specific background convention:

- if GT contains label `-1`, ROI means mapped label $\ne-1$;
- otherwise ROI means mapped label $>0$.

`snr` is simply 1 inside and 0 outside. This is a validation ceiling, not a deployable estimator. It measures how segmentation performs with perfect region knowledge, independently of motion- or mask-gating errors.

## Choosing among variants

| Variant | Required evidence | GPU | Main assumption |
|---|---|---:|---|
| `motion_gate` | trajectories | no | motion is band-limited and spatially connected |
| `mask_lift` | trained model, cameras, 2D masks | yes | rendered depth gives useful visibility |
| `mask_oracle` | GT point labels | no | dataset background-label convention is known |

All three can feed any segmentation implementation and optional `ari_within_roi` evaluation.

## Related notes

[[11-roi-and-supervision]] · [[13-trajectory-extraction]] · [[14-rigidity-graph-segmentation]] · [[15-rigid2-spectral-segmentation]] · [[20-segmentation-evaluation]]
