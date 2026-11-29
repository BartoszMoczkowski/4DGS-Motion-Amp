---
title: MultiBodySync segmentation
tags: [4dgs, theory, segmentation, mbs, motnet, pretrained]
status: current-code
---

# MultiBodySync segmentation — `mbs`

## Purpose

Adapt pretrained MultiBodySync/MotNet motion segmentation to 4DGS by replacing learned scene flow with exact temporal displacement extracted from the trained deformation field.

**Implementation anchors:** `orchestrator/pipeline/vendored/cuda/mbs_infer.py`, `orchestrator/pipeline/stages/segment_mbs.py`, `submodules/multibody-sync-4dgs/`.

## Working-set selection

Points are filtered by activated opacity $>0.1$, then randomly subsampled without replacement to at most `n_points` (default 4,000). Points outside this working set receive label **`-1`**, meaning unprocessed, rather than a motion segment.

The pretrained checkpoint is loaded from `submodules/multibody-sync-4dgs/ckpt/mbs_full.pth.tar`; the unused `motion-seg/motion_seg/checkpoint-best.pth.tar` is not the production checkpoint.

## Temporal views and exact flow

For `n_views` $=V$ (default 4), target normalized times are

$$
\tau_v=\frac{v}{V},\qquad v=0,\ldots,V-1.
$$

The nearest available indices in extracted `times` are selected. Thus each “view” is the same physical Gaussian set at another time, not another camera.

For every pair $i<j$, exact bidirectional flow is

$$
F_{i\to j}=\mathcal P_{:,j,:}-\mathcal P_{:,i,:},
\qquad
F_{j\to i}=-F_{i\to j}.
$$

This replaces MultiBodySync’s usual estimated FlowNet input with analytic temporal flow.

## Shared FPS and MotNet inference

Farthest-point sampling is performed once on the first temporal view and shared across all views, default `n_sub = 256`. This guarantees point correspondence and removes the permutation alignment needed by vanilla MultiBodySync.

For each pair, MotNet receives the two point clouds, exact flow, and shared subsample indices. Its motion logits are sigmoid-activated and clamped to $[0,1]$. Pairwise motion maps are rescaled to the mean scale of the first pair before composition.

## Spectral synchronization and view averaging

`compose_dense` assembles pairwise motion affinities. `sync_motion_seg` performs spectral synchronization with threshold `alpha` (default 0.05), producing soft segment assignments. Assignments are normalized across the segment axis.

Because a subsampled point has the same identity in every temporal view, the implementation reshapes to

$$
[1,V,n_{sub},S]
$$

and averages soft assignments over $V$. Hard subsample labels are the argmax over $S$.

## Propagation to the working set

MultiBodySync’s `feature_propagation` interpolates soft labels from the 256 canonical-space FPS points to the full working set. Argmax produces one static label per Gaussian, valid across time.

Output arrays contain:

- labels $0,\ldots,S-1$ inside the working set;
- `-1` for low-opacity or otherwise unselected points;
- optional `-2` for non-floater points outside a supplied ROI.

The working indices are also returned for diagnostics. Evaluation must account for the `-1` population explicitly.

## Interpretation caveats

- MotNet is pretrained and operates out of its original scene-flow setting; exact 4DGS flow changes the input distribution.
- The default working subset is small relative to a full trained cloud. With `drop_floaters=False`, all `-1` points form one label in ARI/IoU computations and can dominate scores.
- Re-score with `drop_floaters=True` to isolate the processed subset, and report the number/fraction removed. Neither option recovers labels for unprocessed points.
- The method needs the CUDA environment and external pretrained weights; the other four segmentation families are CPU host stages.

## Related notes

[[13-trajectory-extraction]] · [[14-rigidity-graph-segmentation]] · [[15-rigid2-spectral-segmentation]] · [[20-segmentation-evaluation]] · [[22-orchestrator-and-artifacts]]
