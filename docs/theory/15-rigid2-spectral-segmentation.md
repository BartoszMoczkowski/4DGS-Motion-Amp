---
title: Rigid2 denoised and spectral segmentation
tags: [4dgs, theory, segmentation, rigid2, spectral, fft]
status: current-code
---

# Rigid2 denoised and spectral segmentation

## Purpose

Improve the rigidity graph by suppressing broadband reconstruction jitter, calibrating edge scores to a per-scene noise floor, and optionally partitioning with aggregated graph evidence instead of isolated edge cuts.

**Implementation anchors:** `orchestrator/pipeline/vendored/host/rigidity_graph2.py`, `trajectory_denoise.py`, `orchestrator/pipeline/stages/segment_rigid2.py`.

## Shared denoising vocabulary

For trajectory $\mathbf p_i(t)$, total temporal variance is

$$
E_i=\sum_{a\in\{x,y,z\}}\operatorname{Var}_t(p_{i,a}(t)).
$$

Drive-frequency detection averages non-DC rFFT power over the top 10% of points by $E_i$ and selects the strongest bin $f_0$ in cycles per clip.

### Band-pass variant

With drive bin $f_0$ and $H$ harmonics, the filter keeps DC and bins

$$
\mathcal B=\{0\}\cup\bigcup_{h=1}^{H}
[hf_0-w,hf_0+w],
$$

clipped to valid non-DC/Nyquist bounds. Default half-width $w=0$ and $H=3$. The denoised trajectory is

$$
\widetilde{\mathbf p}_i=
\mathcal F^{-1}\left(M_{\mathcal B}\mathcal F(\mathbf p_i)\right).
$$

Keeping DC preserves mean position. This denoising assumes true motion is narrowband and reconstruction jitter is comparatively white.

## Noise-calibrated edge score

An initial static set is selected by $E_i\le\tau_E$, where $\tau_E$ is log-Otsu on raw trajectory energy. For edges with both endpoints static, compute the original [[14-rigidity-graph-segmentation]] score $s_{ij}$ and set

$$
\sigma_d=\max\left(\operatorname{median}_{static-static}s_{ij},10^{-12}\right).
$$

If no static-static edge exists, all edges are used. Denoised edge scores become

$$
z_{ij}=\operatorname{clip}
\left(\frac{\operatorname{std}_t\|\widetilde{\mathbf p}_i(t)-\widetilde{\mathbf p}_j(t)\|_2}{\sigma_d},0,10^6\right).
$$

If calibration is disabled, the denominator is one and the legacy log-Otsu path can be used.

## Adaptive cut

For median $m=\operatorname{median}(z)$ and $\operatorname{MAD}=\operatorname{median}|z-m|$:

$$
z_{cut}=\min(z_{thresh},m+6\operatorname{MAD}).
$$

Default $z_{thresh}=3$. The minimum selects the stricter of an absolute significance gate and a robust scene-adaptive gate.

## Partition variant A: connected components

With calibration, retain $z_{ij}\le z_{cut}$ and take connected components. Without calibration, retain raw denoised scores below log-Otsu times `threshold_mult`. Small components are merged as in `rigid`.

This is the default `partition="components"` shape: denoising and calibration change, but the graph-cut logic remains familiar.

## Partition variant B: gated spectral partition

### Affinity and coarse components

Each edge receives

$$
w_{ij}=\exp\left(-\frac12z_{ij}^2\right),
$$

but is hard-gated to zero when $z_{ij}>z_{cut}$. Connected components of the gated graph become coarse clusters.

### Normalized spectral embedding

For each sufficiently large connected component with affinity $W$, degrees $d_i=\sum_jW_{ij}$ define

$$
S=D^{-1/2}WD^{-1/2}.
$$

The implementation obtains leading eigenpairs of $S$ and converts them to normalized-Laplacian eigenvalues $\lambda=1-\lambda_S$. If $K$ is not fixed, an eigengap selects it within configured bounds. The first $K$ eigenvectors are row-normalized and clustered with a local k-means++ implementation.

### Split acceptance guard

A proposed spectral sub-split is accepted only if its cut edges are clearly less rigid than the component average:

$$
\operatorname{mean}(z_{cut\ edges})
\ge r_{split}\operatorname{mean}(z_{component}),
$$

with default $r_{split}=1.5$. Otherwise the component is left intact. This prevents geometric bottlenecks in a single rigid/static cloud from becoming false motion parts.

## Scaling variant

With `n_subsample > 0`, farthest-point sampling in canonical space selects a working set. Segmentation runs there and labels propagate to all points by $q$-NN majority vote (default $q=3$). This changes compute cost and can alter labels; it is not an exact full-graph shortcut.

## Diagnostics and output

Optional GT labels are used only to compute edge-separability AUROC, never to choose clusters. AUROC is evaluated for denoised $z$ and raw rigidity scores. Output and `-1`/`-2` handling follow the other segmentation stages; small components are merged before final contiguous relabeling.

## Related notes

[[13-trajectory-extraction]] · [[14-rigidity-graph-segmentation]] · [[16-kabsch-em-segmentation]] · [[19-roi-generation]] · [[20-segmentation-evaluation]]
