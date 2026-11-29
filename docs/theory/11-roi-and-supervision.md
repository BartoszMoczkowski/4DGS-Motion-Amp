---
title: ROI and supervision
tags: [4dgs, theory, roi, motion-mask, trajectory-loss]
status: current-code
---

# ROI and supervision

## Purpose

Distinguish the three mechanisms that are easy to conflate: continuous image-loss weights, sparse trajectory supervision, and Gaussian-space ROIs used by deformation variants.

**Implementation anchors:** `core/utils/loss_utils.py`, `core/utils/trajectory_loss.py`, `core/scene/roi_grid.py`, ROI resolution in `core/gaussian_renderer/__init__.py`.

## Continuous motion-mask weighting

Per-camera evidence $e(u,v)$ is loaded as described in [[01-scene-inputs-and-time]]. If its maximum is at most 1.01, it is mapped to

$$
w(u,v)=w_{floor}+(w_{max}-w_{floor})e(u,v).
$$

Otherwise values are used as already-scaled weights. Weights are detached and clamped:

$$
w\leftarrow\operatorname{clamp}(w,w_{floor},w_{max}).
$$

The training defaults in this path are floor 1 and maximum 50. With `normalize_motion_mask`, each map is divided by its spatial mean, clamped below by $10^{-8}$. Masks are bilinearly resized to the ground-truth image size. Cameras without a mask receive unit weights.

The resulting sum-normalized L1 is in [[10-losses-and-regularization]]. These weights change pixel importance; they do not assign a Gaussian to a rigid component.

## Trajectory reprojection supervision

### Projection

For canonical or deformed homogeneous point $\widetilde{\mathbf x}=[\mathbf x,1]$ and the renderer’s transposed full projection matrix $P$:

$$
\mathbf c=\widetilde{\mathbf x}P,\qquad
(x_{ndc},y_{ndc})=(c_x/c_w,c_y/c_w),
$$

$$
(u,v)=\left(\frac{x_{ndc}+1}{2}W,
\frac{y_{ndc}+1}{2}H\right).
$$

The denominator is guarded near zero. Note that this trajectory-loss projection does not flip the image $y$ axis; it follows its own implemented convention.

### Mean displacement loss

For selected points $\mathcal R$:

$$
\widehat{\mathbf d}
=\frac1{|\mathcal R|}\sum_{i\in\mathcal R}
\left[\pi(\boldsymbol\mu_i(t))-\pi(\boldsymbol\mu_i)\right].
$$

The loss compares $\widehat{\mathbf d}$ with the camera/frame’s measured displacement $\mathbf d^{meas}$ using Smooth L1 ($\beta=0.5$), L1, or L2. It supervises **mean projected displacement of identified points**, not dense optical flow or individual correspondence of every Gaussian.

Track sources are searched in this order:

1. explicit `trajectory_track_file`;
2. `trajectory_tracks.json`;
3. `optical_offsets.json`;
4. `gt_motion_info.json`.

The latter two can be converted from analytical sinusoidal metadata into per-frame tracks. Missing data produces zero measured tracks rather than a fabricated dense target.

If no ROI is active, at most about 500 points are uniformly subsampled for efficiency.

## Gaussian-space ROI forms

### Positional voxel grid — authoritative training form

`roi_voxels.npz` stores:

- boolean `grid[nx,ny,nz]`;
- world `origin[3]`;
- scalar `voxel_size`.

Loading computes

$$
o_{vox}=\left\lfloor\frac{origin}{voxel\_size}\right\rfloor.
$$

For each current Gaussian center $\mathbf x_i$:

$$
j_i=\left\lfloor\frac{\mathbf x_i}{voxel\_size}\right\rfloor-o_{vox},
$$

$$
m_i=
\begin{cases}
grid[j_i],&j_i\text{ is in bounds},\\
0,&\text{otherwise}.
\end{cases}
$$

Because membership is recomputed from position, cloned, split, and pruned Gaussians do not invalidate the ROI.

### Bounding box

A six-value box $[x_{min},y_{min},z_{min},x_{max},y_{max},z_{max}]$ selects centers inside inclusive bounds. It is simple but may include much of a surrounding static scene.

### Per-point mask

A stored boolean mask can be supplied programmatically. It has highest precedence but is index-sensitive under densification, so voxel ROI is preferred during training.

### Resolution order

Per-point mask → voxel grid → bbox → none. This ROI is used by gated coarse deformation, the Fourier head, and trajectory-loss point selection.

## Relationship to segmentation ROIs

[[19-roi-generation]] produces a different artifact, `roi_mask.npz`, from trained trajectories, lifted image masks, or GT labels. That artifact post-gates segmentation labels (`-2` outside ROI). It is not automatically the same as the training-time `roi_voxels.npz`, even though both are called ROI masks.

## Current status

Motion-mask weighting, trajectory loss, and voxel ROIs are opt-in. The corrective `r11` turbine preset uses voxel ROI + structured Fourier motion but disables trajectory loss; W4/W5 soft components avoid mandatory hard ROIs.

## Related notes

[[01-scene-inputs-and-time]] · [[05-deformation-dispatch]] · [[06-fourier-rigid-head]] · [[10-losses-and-regularization]] · [[19-roi-generation]]
