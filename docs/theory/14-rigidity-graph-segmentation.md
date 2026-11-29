---
title: Rigidity-graph segmentation — rigid
tags: [4dgs, theory, segmentation, rigid, graph]
status: current-code
---

# Rigidity-graph segmentation — `rigid`

## Purpose

Partition Gaussians into locally rigid groups by cutting canonical k-nearest-neighbor edges whose endpoint distance changes over time. This is the CPU Option-B baseline.

**Implementation anchors:** `orchestrator/pipeline/vendored/host/rigidity_graph.py`, `orchestrator/pipeline/vendored/host/segment_rigid.py`, `orchestrator/pipeline/stages/segment_rigid.py`.

## Canonical kNN graph

For canonical positions $X=\{\mathbf x_i\}$, build a k-d tree, query $k+1$ neighbors including self, discard self, and deduplicate undirected edges:

$$
\mathcal E=\{(i,j):j\in\operatorname{kNN}(i)\text{ or }i\in\operatorname{kNN}(j)\}.
$$

Default $k=12$. Restricting to local neighbors avoids an $O(N^2)$ graph and assumes rigid parts are spatially contiguous.

## Edge rigidity score

For extracted positions $\mathbf p_i(t)$, define endpoint distance and its temporal standard deviation:

$$
d_{ij}(t)=\|\mathbf p_i(t)-\mathbf p_j(t)\|_2,
$$

$$
s_{ij}=\operatorname{std}_{t\in\mathcal T}d_{ij}(t).
$$

A perfect shared rigid transform gives $s_{ij}=0$. Reconstruction jitter and independently moving parts produce positive scores.

## Log-Otsu threshold

If no absolute threshold is supplied, scores are transformed to log space:

$$
v_{ij}=\log(s_{ij}+\epsilon),
$$

where $\epsilon$ is $10^{-3}$ times the smallest positive score. Otsu’s method chooses $\tau_v$ maximizing between-class variance:

$$
\tau_v=\arg\max_\tau\;\omega_0(\tau)\omega_1(\tau)
[\mu_0(\tau)-\mu_1(\tau)]^2.
$$

The threshold is mapped back as $\tau_s=\exp(\tau_v)-\epsilon$ and multiplied by `threshold_mult`. When several bins attain exactly the maximum, the implementation uses the **midpoint of the whole plateau**, not the first bin.

Log spacing prevents a few extreme outlier scores from stretching a linear histogram and hiding the rigid/non-rigid separation.

## Graph partition and cleanup

Keep edges satisfying

$$
s_{ij}\le\tau_s.
$$

Connected components of the retained undirected graph are the raw labels. Components smaller than `min_size` (default 15) are folded into the large component whose member is nearest to the small component’s canonical centroid. Labels are then compacted to $0,\ldots,K-1$.

Isolated points remain valid one-point components before small-component merging.

## Opacity and ROI sentinels

The stage wrapper applies additional conventions:

- opacity below `opacity_thresh` (default 0.1) receives label **`-1`**: floater/unprocessed;
- if an ROI artifact is supplied, a non-floater outside ROI receives **`-2`**: outside-ROI/static sentinel.

`-2` is not `-1`; `drop_floaters` removes only `-1` during evaluation.

Output is `segmentation_rigid.npz` with `points[N,3]` and integer `labels[N]`.

## Current vendored divergence

The orchestrated vendored baseline documents several reference-side robustness fixes not yet ported: non-finite trajectory guards, expanded merge diagnostics, and a degenerate-input guard in log-Otsu. The plateau-midpoint fix **is** present. This note describes the vendored production path, not an assumption that reference and vendored files are identical.

## Strengths and failure modes

- **Strengths:** simple, scale-adaptive threshold, no GPU or pretrained model, directly encodes distance preservation.
- **Failure modes:** one noisy edge can split a component; a few bridging edges can merge parts; highly right-skewed or unimodal scores make global thresholding unstable; non-rigid motion violates the central assumption.

`rigid2` addresses these with band-limited denoising, noise calibration, and optional graph statistics.

## Related notes

[[13-trajectory-extraction]] · [[15-rigid2-spectral-segmentation]] · [[16-kabsch-em-segmentation]] · [[19-roi-generation]] · [[20-segmentation-evaluation]]
