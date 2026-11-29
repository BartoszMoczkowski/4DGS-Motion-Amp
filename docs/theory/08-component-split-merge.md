---
title: Component split and merge
tags: [4dgs, theory, structured-motion, model-selection]
status: opt-in
---

# Component split and merge

## Purpose

Treat changes in the number $K$ of soft motion components as reversible structural hypotheses rather than irreversible architecture edits.

**Implementation anchors:** `core/scene/component_split_merge.py`, scheduling in `core/train.py`.

> [!warning] Actual scheduling versus available API
> The module implements both `propose_split` and `propose_merge`. The active `core/train.py` loop calls **only `propose_split`**. Merge is available to direct API users but is not scheduled by the current trainer. Evaluation receives the current training PSNR; no motion-coherence argument is passed by the loop.

## Proposal timing and support gate

Proposals are due when

$$
\tau\ge\tau_{start},\qquad
(\tau-\tau_{start})\bmod I=0,
$$

and no other hypothesis is active. A split is rejected immediately if $K$ already equals `max_components`, if its signature is in rejection cooldown, or if parent support is too small:

$$
\sum_iq_{ik}<S_{min}.
$$

At least one point must also have $q_{ik}>0.05$.

## Split hypothesis

### 1. Snapshot

Before modification, the controller deep-copies canonical Gaussian tensors, deformation state, motion-component state and configurations, responsibility logits, both optimizer states, and CPU/CUDA RNG states. This enables rollback after the evaluation window.

### 2. Residual-direction partition

For supported points, residuals are centered and reduced to a dominant direction $\mathbf d$ by rank-one PCA/SVD. Projecting each residual gives

$$
r_i=\mathbf h_i^\top\mathbf d,
$$

which is standardized using the supported mean $\bar r$ and standard deviation $\sigma_r$:

$$
s_i=\operatorname{sigmoid}\left(\frac{r_i-\bar r}{\max(\sigma_r,10^{-4})}\right).
$$

Parent responsibility is divided continuously:

$$
q_{i,k_a}=s_iq_{ik},\qquad
q_{i,k_b}=(1-s_i)q_{ik}.
$$

Thus $q_{i,k_a}+q_{i,k_b}=q_{ik}$ up to the implementation’s small lower clamp, and the null responsibility is retained. New logits are $z_{ij}=\log(q_{ij}/q_{i0})$.

### 3. Child trajectories

Both children start as deep copies of the parent. Fourier children receive small opposite dominant-axis perturbations $\pm0.1\mathbf d$. Chebyshev children receive small opposite translation-coefficient perturbations. The target component is replaced by child $a$, and child $b$ is appended.

### 4. Optimizer rebuild

The motion-component optimizer is rebuilt for the new parameter list and responsibility tensor. The hypothesis remains active for `eval_window` training iterations.

## Merge API

For direct API calls, merging $k_1,k_2$ sums their responsibilities:

$$
q_{i,merged}=q_{i,k_1}+q_{i,k_2}.
$$

The lower-indexed component supplies the merged trajectory, the other is removed, and optimizer groups are rebuilt. This is not a learned averaging of the two trajectories.

## Acceptance rule

After the evaluation window:

$$
\Delta M=M_{current}-M_{baseline}.
$$

Acceptance requires

$$
\Delta M\ge\Delta M_{min}
$$

and, **if supplied**, motion coherence above its threshold. Otherwise the snapshot is restored and the structural signature enters cooldown.

In the current training call, $M$ is `psnr_.item()` computed from the current training batch. It is not a separately computed held-out metric, despite the broader “held-out evidence” terminology in the module docstring. `motion_coherence=None`, so only the PSNR threshold participates.

## Rollback and ledger

Rejection restores model tensors, deformation weights, component count/state, responsibilities, optimizer moments, and random-number states. The ledger records proposal/decision iterations, metric change, acceptance or rejection reason, cooldown, and resulting $K$. `split_merge_state.json` persists this summary.

The snapshot covers the listed optimization state; it is not a general snapshot of every possible external artifact or densification side effect. Interpret “exact rollback” within the captured model/optimizer/RNG scope.

## Current preset

`turbine_r1_missing_6_w5_e4` enables split/merge control on the W4 fixed-component model with:

- start 1,500, interval 1,000;
- maximum $K=4$;
- minimum support 10;
- evaluation window 300;
- minimum PSNR improvement 0.05;
- rejection cooldown 2,000 iterations.

Only split proposals arise from this trainer path.

## Related notes

[[07-soft-motion-components]] · [[09-training-and-densification]] · [[10-losses-and-regularization]]
