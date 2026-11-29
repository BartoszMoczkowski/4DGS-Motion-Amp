---
title: Segmentation evaluation and visualization
tags: [4dgs, theory, segmentation, evaluation, ari, iou]
status: current-code
---

# Segmentation evaluation and visualization

## Purpose

Compare predicted Gaussian partitions with mesh/part ground truth using nearest-neighbor alignment, permutation-invariant clustering metrics, one-to-one part matching, and diagnostic visualizations.

**Implementation anchors:** `orchestrator/pipeline/vendored/host/seg_eval.py`, `metrics.py`, `orchestrator/pipeline/stages/seg_eval.py`, `core/render_cluster_video.py`.

## GT-to-Gaussian alignment

For each predicted point $\mathbf x_i$, find its nearest GT point and transfer that point’s label:

$$
j_i=\arg\min_j\|\mathbf x_i-\mathbf x_j^{GT}\|_2,
\qquad
g_i=\ell^{GT}_{j_i}.
$$

Metrics compare transferred $g_i$ with predicted $\ell_i$ on the Gaussian cloud. No distance threshold or one-to-one point assignment is applied, so repeated GT labels and densified clouds are supported but spatial mismatch is not separately penalized.

## Adjusted Rand Index

Let $n_{ab}$ be the contingency table, $a_b$ its row sums, and $b_a$ its column sums. Define $\binom{x}{2}=x(x-1)/2$. Then

$$
ARI=
\frac{\sum_{ab}\binom{n_{ab}}2-
\frac{\sum_a\binom{a_b}2\sum_b\binom{b_a}2}{\binom n2}}
{\frac12\left[\sum_a\binom{a_b}2+\sum_b\binom{b_a}2\right]
-\frac{\sum_a\binom{a_b}2\sum_b\binom{b_a}2}{\binom n2}}.
$$

ARI is label-permutation invariant. One is perfect agreement, approximately zero is chance-level agreement, and negative values are possible. Degenerate conventions follow `metrics.py`.

## Hungarian IoU and F1

For GT class $a$ and predicted cluster $b$:

$$
IoU_{ab}=\frac{|G_a\cap P_b|}{|G_a\cup P_b|}.
$$

Hungarian assignment maximizes total IoU over one-to-one pairs. `mean_iou` averages over **all GT classes**; an unmatched GT class contributes zero. This prevents under-segmentation from inflating the average by scoring only matched pairs.

Part-level Dice/F1 is derived from matched IoU:

$$
F1_a=\frac{2IoU_a}{1+IoU_a}.
$$

The evaluator reports macro F1 and small/medium/large means using GT-size terciles (33.33% and 66.67%), plus mean/median per-part IoU. Empty strata fall back to the overall mean. For these per-part statistics, label zero is heuristically treated as background when present with more than two GT classes, unless an explicit background label overrides it.

## Cluster-count metrics

For $K_{gt}$ GT classes and $K_{pred}$ predicted non-floater labels:

$$
K_{align}=\frac{\min(K_{gt},K_{pred})}{\max(K_{gt},K_{pred})},
\qquad
K_{ratio}=\frac{K_{pred}}{K_{gt}}.
$$

`n_pred_nonfloater` excludes `-1`; `-2` remains an ordinary label unless separately filtered by the evaluation setup.

## Floaters and ROI scores

`drop_floaters=True` removes only points whose predicted label is `-1` before GT transfer and scoring. It does **not** remove `-2`.

This distinction is essential for MBS, where unprocessed points are `-1`: leaving them in scores them as one large segment, while dropping them evaluates only the processed subset. Always interpret ARI together with `n_floater_points` and total point count.

### `ari_within_roi`

An explicit ROI mask computes ARI only on selected points. Alternatively, `bg_label=<integer>` derives that ROI by excluding a specified transferred GT label.

`bg_label=auto` reproduces the legacy label-zero heuristic, but label zero has no universal background semantics—it may simply be the first USD mesh. No ROI score is computed by default when neither an ROI mask nor background label is provided.

## Pump-specific pair splitting

For a fixed set of 141 GT part-pairs merged by a spatial connected-component baseline, the evaluator assigns each GT part its majority predicted cluster, excluding `-1` if alternatives exist, and reports

$$
pairs\_split\_rate=
\frac{\#\{(a,b):cluster(a)\ne cluster(b)\}}
{\#evaluated\ pairs}.
$$

Only pairs whose two GT labels are present contribute. This is a pump01 diagnostic, not a generic segmentation metric.

## Outputs

`seg_eval.default` writes `seg_eval_result_<impl>.json` so several implementations can coexist in one run. It includes ARI, mean IoU, counts, stratified metrics, pair splitting, top matches, and optional ROI metrics. An optional recolored PLY uses deterministic pseudo-colors and gray for `-1`.

## Cluster-video visualization

`core/render_cluster_video.py` and `render.cluster` color Gaussians from predicted segmentation labels and render the same deformation model through `override_color`. Optional side-by-side output places segmentation colors next to ordinary RGB.

This stage does not optimize, relabel, or amplify motion. It is a visual inspection of an existing segmentation artifact.

## Related notes

[[13-trajectory-extraction]] · [[14-rigidity-graph-segmentation]] · [[15-rigid2-spectral-segmentation]] · [[16-kabsch-em-segmentation]] · [[17-multicut-segmentation]] · [[18-multibodysync-segmentation]] · [[19-roi-generation]]
