---
title: Multicut segmentation
tags: [4dgs, theory, segmentation, multicut, correlation-clustering]
status: current-code
---

# Multicut segmentation

## Purpose

Fuse spatial adjacency, SH-derived appearance, and trajectory phasors into signed edge affinities, then partition the graph with correlation-clustering heuristics. Optional lifted edges connect spatially distant but motion-similar points.

**Implementation anchors:** `orchestrator/pipeline/vendored/host/multicut.py`, `orchestrator/pipeline/stages/segment_multicut.py`.

## Local and lifted graph

Local edges come from canonical kNN and are limited by `radius_max`. Default $k=12$ and radius 0.05 scene units.

Motion features begin with centered trajectories $\widetilde{\mathbf p}_i(t)=\mathbf p_i(t)-\bar{\mathbf p}_i$. At drive bin $f_0$:

$$
\mathbf z_i=\sum_t\widetilde{\mathbf p}_i(t)
\exp(-2\pi jf_0t/T)\in\mathbb C^3.
$$

Real and imaginary parts form a 6D phasor, which is $L2$-normalized. The entire centered trajectory is also flattened and normalized. If lifted edges are enabled, nearest neighbors in normalized-phasor space supply candidate long-range pairs with spatial distance at least `lifted_min_dist`.

## Edge features

For edge $e=(u,v)$, the graph extracts:

$$
d_{xyz}=\|\mathbf x_u-\mathbf x_v\|_2,
$$

$$
d_{rgb}=\|\mathbf c_u-\mathbf c_v\|_2,
$$

$$
d_{phasor}=\|\widehat{\mathbf z}_u-\widehat{\mathbf z}_v\|_2,
$$

$$
\delta_{phasor}=\operatorname{clip}
(1-\widehat{\mathbf z}_u^\top\widehat{\mathbf z}_v,0,2),
$$

$$
\delta_{traj}=\operatorname{clip}
(1-\widehat{\mathcal P}_u^\top\widehat{\mathcal P}_v,0,2),
$$

plus a lifted-edge indicator. The active logit uses $d_{xyz}$, $d_{rgb}$, $\delta_{phasor}$, and the lifted indicator. $d_{phasor}$ and $\delta_{traj}$ are computed but do not currently enter the logit.

Appearance is read from the latest training PLY when available. SH-DC values convert to RGB as

$$
\mathbf c=\operatorname{clip}
(0.5+0.28209479177387814\mathbf f_{dc},0,1).
$$

## Signed affinity logit

The implemented edge weight is

$$
w_e=b\left(1-\frac{d_{xyz}}{r_s}\right)
-4\left(\frac{d_{rgb}}{c_s}\right)^2
-2\frac{\delta_{phasor}}{p_s}
+\mathbb1_{lifted}w_{lifted}.
$$

Default values are $b=4$, $r_s=0.005$, $c_s=0.18$, $p_s=0.30$, and $w_{lifted}=-1$.

Positive weights favor joining endpoints; negative weights favor separation. Optional GT calibration changes $r_s$ to the 80th percentile of same-part spatial distances and $c_s$ to the 25th percentile of positive cross-part color distances, with lower clamps. This calibration is diagnostic and disabled by default.

## Correlation-clustering interpretation

For a partition with cut set $\mathcal C=\{(u,v):y_u\ne y_v\}$, the implementation reports

$$
E_{cut}=\sum_{e\in\mathcal C}w_e,
\qquad
E_{uncut}=\sum_{e\notin\mathcal C}w_e.
$$

The solvers seek partitions that keep strong positive affinities internal and place negative affinities across boundaries. The code does not claim a globally optimal multicut solve.

## Solver variants

### RAMA when installed

The wrapper first tries `rama_py.multicut` on GPU-compatible inputs. Any import or execution exception falls back to the CPU implementation. A successful RAMA path does not run the subsequent KL refinement in `solve_multicut`.

### GAEC fallback

Greedy Additive Edge Contraction:

1. contract connected components of positive edges into supernodes;
2. sum inter-supernode edge weights;
3. repeatedly contract the highest positive edge;
4. update neighbor affinities additively with lazy priority-queue versioning.

### Kernighan–Lin-style refinement

Optional boundary passes move a node to a neighboring cluster when the summed incident affinity exceeds its current-cluster affinity by more than $10^{-3}$. Default is up to three passes.

## Postprocessing and current interface

Clusters smaller than `min_size` are reassigned point-by-point to the nearest member of a valid cluster in canonical space. Low opacity becomes `-1`; optional ROI exclusion becomes `-2`.

The stage’s optional ROI artifact is applied **after** solving. Although the graph builder has an `roi_mask` argument, the current wrapper does not use it as an edge feature. Output is `segmentation_multicut.npz`; optional GT diagnostics include edge AUROC and `separability.json`.

## Related notes

[[02-gaussian-representation]] · [[13-trajectory-extraction]] · [[15-rigid2-spectral-segmentation]] · [[16-kabsch-em-segmentation]] · [[20-segmentation-evaluation]]
