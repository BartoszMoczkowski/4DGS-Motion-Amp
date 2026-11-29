---
title: Training and densification
tags: [4dgs, theory, training, optimization, densification]
status: current-code
---

# Training and densification

## Purpose

Jointly optimize canonical Gaussians and their deformation model, first obtaining stable static geometry and then fitting temporal variation while adapting the Gaussian population.

**Implementation anchors:** `core/train.py`, `core/scene/gaussian_model.py`. The orchestrated `orchestrator/pipeline/vendored/cuda/train.py` is currently byte-identical to `core/train.py`.

## Two-stage schedule

### Coarse stage

Base: 3,000 iterations. Ordinary coarse rendering bypasses deformation, so image gradients optimize canonical geometry and appearance. `gated_coarse` is an explicit diagnostic exception described in [[05-deformation-dispatch]].

### Fine stage

Base: 15,000 iterations, with a fresh stage-local iteration counter. The shared dispatcher evaluates HexPlane and any active structured motion. Fine-only regularizers, camera-offset learning, trajectory supervision, component losses, and structural hypotheses are activated here.

Every 1,000 iterations the active SH degree increases until degree 3. Camera batches are sampled from the training set; the base batch size is one.

## Optimized parameter groups

Adam receives separate groups for:

- canonical positions;
- deformation MLP parameters;
- HexPlane grid parameters;
- DC and non-DC SH features;
- opacity logits;
- log-scales;
- quaternions;
- optional motion-component logits.

Position, deformation, and grid learning rates use exponential schedules. Non-DC SH features use $1/20$ of the DC feature learning rate. Optional camera offsets, Fourier-head parameters, and motion-component trajectories have separate optimizers and update rules.

## Densification statistic

For each visible Gaussian, screen-space mean gradients are accumulated:

$$
A_i\leftarrow A_i+\|\mathbf g_i^{xy}\|_2,
\qquad n_i\leftarrow n_i+1,
$$

and densification uses

$$
\bar g_i=\frac{A_i}{n_i},
$$

with NaN entries replaced by zero. Gradients from all cameras in the batch are summed before statistics are updated. Visibility and maximum screen radius are merged across the batch.

Base densification ends at fine iteration 10,000. Densification is interval-gated and only runs below the configured point cap, normally 360,000.

## Clone rule

Small, high-gradient Gaussians are cloned:

$$
\bar g_i\ge\tau_{densify},
\qquad
\max(\mathbf s_i)\le\kappa E,
$$

where $\kappa=$ `percent_dense` and $E$ is scene extent. The clone inherits position, color, opacity, scale, rotation, deformation-table entry, and optional motion-component logits. Optimizer moments for existing points are preserved; new entries are initialized.

## Split rule

Large, high-gradient Gaussians satisfy

$$
\bar g_i\ge\tau_{densify},
\qquad
\max(\mathbf s_i)>\kappa E.
$$

For $N=2$ children, samples are drawn in local Gaussian coordinates:

$$
\boldsymbol\epsilon_j\sim\mathcal N(\mathbf 0,\operatorname{diag}(\mathbf s_i)^2),
\qquad
\boldsymbol\mu_j=\boldsymbol\mu_i+R_i\boldsymbol\epsilon_j,
$$

and child log-scales are set from

$$
\mathbf s_j=\frac{\mathbf s_i}{0.8N}.
$$

The original Gaussian is pruned after its children are appended. Other parameters and component logits are replicated.

## Pruning and opacity resets

The explicit pruning path removes Gaussians with low opacity, excessive screen radius, or excessive world scale:

$$
\alpha_i<\tau_{opacity}
\;\lor\;
r_i^{2D}>r_{max}
\;\lor\;
\max(\mathbf s_i)>0.1E.
$$

Standalone pruning is interval-gated and, in the current loop, requires more than 200,000 points. Densification also removes split originals.

At each configured opacity-reset interval, opacity logits are reduced toward near-transparent values so useless geometry can be pruned while useful geometry recovers. `pump01` raises this interval to 60,000 to avoid resetting exactly at the coarse/fine boundary.

Fine-stage densification and opacity thresholds interpolate linearly between their initial and final configured values; the base keeps both at 0.005.

## Structured-motion additions

During fine training:

- Fourier-head updates start after their freeze iteration;
- component responsibilities may be warm-started and EMA-updated;
- component gradients are clipped and checked against runaway gates;
- split proposals are evaluated in the outer training loop;
- densification propagates motion-component logits to clones/children.

These additions share the same photometric objective but have separate state and safety logic.

## NaN handling and outputs

A NaN loss closes the GUI listener and re-executes the training process. Checkpoints store Gaussian/deformation state and optimizer state. Final and scheduled saves write PLY plus `deformation.pth`; structured heads, timing telemetry, training curves, and ledgers have separate JSON/PTH files.

## Related notes

[[02-gaussian-representation]] · [[05-deformation-dispatch]] · [[07-soft-motion-components]] · [[08-component-split-merge]] · [[10-losses-and-regularization]]
