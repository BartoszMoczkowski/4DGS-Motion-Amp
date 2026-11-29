---
title: Scene inputs and time
tags: [4dgs, theory, input, cameras, time]
status: current-code
---

# Scene inputs and time

## Purpose

Convert an already prepared capture into camera samples, an initial point cloud, and a consistent time coordinate for training and inference. This note starts **after** capture conversion.

**Implementation anchors:** `core/scene/__init__.py`, `core/scene/dataset_readers.py`, `core/scene/multipleview_dataset.py`, `core/scene/dataset.py`, `core/scene/camera_offsets.py`.

## Primary `MultipleView` layout

A scene is recognized as `MultipleView` when `points3D_multipleview.ply` exists. The loader consumes:

```text
<scene>/
├── sparse_/
│   ├── cameras.bin
│   └── images.bin
├── points3D_multipleview.ply       # preferred initial cloud
├── points3D_multipleview.bin/txt   # converted on first load if needed
├── cam01/frame_*.jpg
├── cam02/frame_*.jpg
├── ...
├── offsets.json                    # optional fixed timing sidecar
├── optical_offsets.json            # optional fallback timing/track data
├── motion_masks/ or masks/         # optional per-camera loss weights
└── roi_voxels.npz                  # optional training-time ROI
```

The binary camera/image records provide intrinsics, extrinsics, and image associations. Quaternion extrinsics are converted to rotation matrices; focal length and image size determine the horizontal and vertical fields of view. The initial cloud supplies positions and RGB values for [[02-gaussian-representation]].

`core/scene/__init__.py` also contains Colmap, Blender, DyNeRF, Nerfies, and PanopticSports dispatch branches. They are functional loader alternatives, but the Omniverse/orchestrator workflow centers on `MultipleView`.

## Camera sets

The scene creates training, test, and video datasets. Camera objects carry:

- world-to-view and full projection transforms;
- camera center and intrinsics-derived FoV;
- image width, height, and ground-truth image;
- normalized time, frame index, and camera name;
- an optional motion mask.

The initial point-cloud axis-aligned bounds are passed to the deformation field:

$$
\mathbf b_{\min}=\min_i\boldsymbol\mu_i,\qquad
\mathbf b_{\max}=\max_i\boldsymbol\mu_i.
$$

These bounds normalize HexPlane coordinates; they are not a motion ROI.

## Nominal frame time

For frame index $i$ in a clip of $F$ frames, the canonical normalized time is

$$
t_{\mathrm{norm}}=\frac{i}{F},\qquad i=0,\ldots,F-1.
$$

The interval is therefore $[0,1)$, not a closed interval containing both endpoints. Video cameras and trajectory extraction use their own explicit sample sequences but share the same normalized deformation coordinate.

## Physical timing and sidecar offsets

For camera $k$, let $\delta_k$ be its relative offset in seconds, $d_k$ its clock drift, and $f_s$ the capture frame rate. The implemented physical and normalized times are

$$
t_{\mathrm{phys}}(k,i)=(1+d_k)\frac{i}{f_s}+\delta_k,
$$

$$
t_{\mathrm{norm}}(k,i)
=\frac{t_{\mathrm{phys}}f_s}{F}
=\frac{(1+d_k)i+\delta_kf_s}{F}.
$$

All offsets are rebased to the reference camera, normally `cam01`, whose offset is zero. A common mid-exposure correction does not change pairwise offsets and is not added a second time.

Timing lookup order when offsets are enabled is:

1. an explicitly configured `offsets_file`;
2. `offsets.json` under strict mode, with no fallback;
3. otherwise `offsets.json`, then `optical_offsets.json`.

Malformed present timing files and missing required cameras raise errors instead of being silently ignored. `PIPELINE_USE_CAMERA_OFFSETS=0` can disable sidecar use.

## Learnable offset variant

When `learnable_camera_offsets` is enabled, the total offset is a fixed sidecar baseline plus a trainable residual:

$$
\delta_k=\delta_k^{\mathrm{base}}+\Delta\delta_k,
\qquad \Delta\delta_{\mathrm{ref}}=0.
$$

The reference residual is anchored in both the forward graph and its gradient hook. Fine-stage timestamps are detached before `learnable_offsets_freeze_iter`; afterwards offsets receive gradients. The total offset is clamped to the configured safety interval, normally $\pm0.040$ s. The quadratic prior is given in [[10-losses-and-regularization]].

This changes the time queried for each camera, not the camera’s spatial extrinsics.

## Motion-mask inputs

Per-camera arrays are loaded from `motion_masks/` or `masks/` as `<camNN>.npy`, `<camNN>.png`, or `<camNN>_mask.png`. They are continuous evidence maps used for photometric weighting in [[11-roi-and-supervision]]. They are not automatically segmentation labels or Gaussian ROIs.

## Outputs to the next stage

- canonical initial positions and RGB;
- train/test/video cameras with projection data;
- normalized per-view timestamps;
- scene extent used for learning-rate scaling and densification;
- optional timing, motion-mask, and voxel-ROI state.

## Caveats

- `image_length` is derived from the `cam01` directory; inconsistent per-camera frame counts can therefore produce inconsistent timing assumptions.
- Sidecar time and the structured Fourier heads use the same normalized-time convention, but each head converts it to seconds using its configured FPS and frame count.
- The source cloud’s coordinate units are preserved. Parameters named `_m` assume the scene is expressed in metres.

## Related notes

[[00-pipeline-overview]] · [[02-gaussian-representation]] · [[03-hexplane-field]] · [[11-roi-and-supervision]] · [[13-trajectory-extraction]]
