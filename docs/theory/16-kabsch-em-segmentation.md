---
title: Kabsch EM segmentation
tags: [4dgs, theory, segmentation, kabsch, em, bic]
status: current-code
---

# Kabsch EM segmentation

## Purpose

Fit a mixture of full rigid-body trajectories directly. Each body has its own rotation and translation at every frame, and each Gaussian receives soft membership responsibilities.

**Implementation anchors:** `orchestrator/pipeline/vendored/host/kabsch_em.py`, `orchestrator/pipeline/stages/segment_kabsch.py`.

## Generative residual

For canonical point $\boldsymbol\mu_i$, observed trajectory $\mathbf p_i(t)$, and body $k$:

$$
\widehat{\mathbf p}_{ik}(t)=R_k(t)\boldsymbol\mu_i+\boldsymbol\tau_k(t).
$$

The squared residual pools all coordinates and frames:

$$
r_{ik}^2=\sum_{t=1}^{T}
\|\mathbf p_i(t)-\widehat{\mathbf p}_{ik}(t)\|_2^2.
$$

This uses whole-trajectory evidence rather than independent pairwise edge tests.

## E-step

With per-coordinate noise standard deviation $\sigma$ and body priors $\pi_k$:

$$
\gamma_{ik}=
\frac{\pi_k\exp(-r_{ik}^2/(2\sigma^2))}
{\sum_\ell\pi_\ell\exp(-r_{i\ell}^2/(2\sigma^2))}.
$$

The implementation subtracts maximum log-responsibility for stability and clips responsibilities to at least $10^{-6}$ before renormalizing. Current priors are uniform.

If `sigma` is omitted, it is estimated from median trajectory energy:

$$
\sigma=\sqrt{\frac{\operatorname{median}_iE_i}{3T}},
\qquad
E_i=\sum_a\operatorname{Var}_t(p_{i,a}(t)).
$$

## M-step: weighted Kabsch per body and frame

For each body, normalize weights $w_i=\gamma_{ik}/\sum_j\gamma_{jk}$. The canonical and frame-$t$ target centroids are

$$
\bar{\boldsymbol\mu}_k=\sum_iw_i\boldsymbol\mu_i,
\qquad
\bar{\mathbf p}_k(t)=\sum_iw_i\mathbf p_i(t).
$$

The cross-covariance is

$$
H_k(t)=\sum_iw_i
(\boldsymbol\mu_i-\bar{\boldsymbol\mu}_k)
(\mathbf p_i(t)-\bar{\mathbf p}_k(t))^\top.
$$

For $H=U\operatorname{diag}(s)V^\top$ and $d=\operatorname{sign}\det(VU^\top)$:

$$
R_k(t)=V\operatorname{diag}(1,1,d)U^\top,
$$

$$
\boldsymbol\tau_k(t)=\bar{\mathbf p}_k(t)-R_k(t)\bar{\boldsymbol\mu}_k.
$$

The diagonal correction prevents reflection. Bodies with insufficient total weight reset to identity rotation and zero translation. EM stops when the maximum responsibility change is below tolerance or `max_iter` is reached.

## Initialization variants

| `init` | Procedure | Intended use |
|---|---|---|
| `fft` | Complex drive/harmonic coefficients → magnitude, cosine phase, sine phase → k-means++ | periodic scenes |
| `spectral` | `rigid2` spectral partition, then fold overflow clusters to requested $K$ | stronger spatial/rigidity seed |
| other / `kmeans` | canonical-position k-means++ | fallback without motion fingerprint |

Each hard initialization becomes one-hot $\gamma$, followed by an M-step before EM iteration.

## BIC model selection

The Gaussian maximum-likelihood variance estimate is

$$
\widehat\sigma^2=
\frac{\sum_{i,k}\gamma_{ik}r_{ik}^2}{3TN}.
$$

The implemented BIC is

$$
\operatorname{BIC}(K)=3TN\log\widehat\sigma^2
+(6TK+K)\log(3TN).
$$

$6TK$ counts per-frame rigid degrees of freedom and $K$ counts body parameters in the implemented penalty. Lower is better.

If $K$ is fixed, only that value is run. Otherwise the current code evaluates a geometric candidate sequence from `k_range`:

$$
K_{next}=\max(K+1,\lfloor1.5K\rfloor).
$$

The default range is $[2,200]$. There is no additional fine-search loop in the active function.

## Optional greedy split

After convergence, the body with largest mean within-body residual can be split by spatial 2-means and short local EM, provided it has at least 30 assigned points. The new $K+1$ model is accepted only if its BIC decreases. This is one greedy split attempt per candidate run, not recursive splitting until optimality.

## Scaling, limitations, and labels

Farthest-point subsampling plus $q$-NN majority propagation is available. Tiny final clusters are merged using the baseline centroid-neighbor rule. `spatial_prior` is explicitly **not implemented**; enabling the argument does not add Potts smoothing.

Final hard labels are $\arg\max_k\gamma_{ik}$. The stage applies the standard opacity `-1` and optional ROI `-2` conventions and writes `segmentation_kabsch.npz`.

## Related notes

[[13-trajectory-extraction]] · [[15-rigid2-spectral-segmentation]] · [[17-multicut-segmentation]] · [[20-segmentation-evaluation]]
