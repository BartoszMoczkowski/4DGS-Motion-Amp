# W13 (T61) — Alternating soft membership and delayed residual selection

**Status:** proposed  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W12 (T60)  
**Experiment:** H2 (alternating trajectory/membership estimation and paired residual ablation)  
**Gate before W14:** Soft responsibilities improve held-out evidence without gauge drift, and unexplained motion can be modeled without the residual owning, duplicating, or cancelling the component's fundamental.

---

## 1. Objective

Give the normalized shared component a statistically explicit soft-membership estimation procedure, then restore enough residual capacity for unexplained motion without allowing the most flexible branch to absorb the target by default.

The comparison is not a search for the universally best dynamic backbone. It is a controlled test of which residual structure preserves an identifiable shared turbine trajectory under identical images, timestamps, supervision, Gaussian population, and evaluation.

## 2. Alternating trajectory and responsibility estimation

Run outer iterations with an explicit fixed counterpart in each step.

### 2.1 Trajectory step

Hold responsibilities $r_{ik}$ fixed and fit:

- shared $R_k(t),T_k(t)$ and component center $c_k$;
- normalized fundamental Fourier/phasor coefficients;
- scalar amplitude $a_k$ under the W12 normalization convention;
- optional robust outlier scale and support weights.

Use weighted Procrustes/Kabsch for the rigid part where applicable and linear or constrained optimization for phasors. Freeze camera offsets and residual capacity unless a dedicated W15 test explicitly releases them.

### 2.2 Membership step

Hold trajectory parameters fixed and update soft responsibilities using:

- per-Gaussian rigid/trajectory residual;
- differentiable multi-view rendering loss;
- alpha/transmittance, expected depth, observation count, and direct visibility;
- independent 2D modal support when available;
- motion-aware neighborhood agreement;
- explicit null and robust outlier likelihoods.

Do not use unconditional spatial smoothing. Neighbors should encourage similar responsibilities only when their motion evidence is compatible. Hidden or weakly visible Gaussians must be identifiable as primarily neighborhood-inferred rather than directly observed.

### 2.3 Outer-loop audit

After every outer iteration, report:

- amplitude, phase, support, null mass, and responsibility entropy;
- direct-evidence versus inferred membership mass;
- component/residual/combined target-band energy;
- static-region phasors and common-mode controls;
- held-out camera/time-window complex error;
- residual equal-and-opposite phasors or other cancellation evidence.

Stop or reject the run if amplitude grows as support collapses, if static leakage increases materially, or if the component becomes an empty label while the residual carries the target.

## 3. Delayed residual activation

Begin H2 from a validated H1 structured fit. Release the residual only after the shared trajectory and membership have had an opportunity to explain the target.

Compare four conditions:

| Residual condition | Purpose | Main risk to measure |
|---|---|---|
| Off | Structured-motion control | Unexplained non-rigid/background motion contaminates membership |
| Native HexPlane | Existing W4 baseline and flexible residual | Target theft, distributed jitter, temporal-grid conditioning |
| Low-rank trajectory residual | Compact global/modal unexplained motion | Mixing rigid and non-rigid effects into shared bases |
| Sparse-control residual | Local editable 6-DoF unexplained motion | Control-point motion without mechanical meaning |

All variants must use identical supervision, weights, physical timestamps, frozen Gaussian population, random seeds where possible, optimization budgets, and W8/W10 evaluation. The residual remains available to null-assigned Gaussians when enabled; null never means frozen.

## 4. Residual regularization and schedule

- Ramp residual capacity only after structured initialization, rather than keeping the most flexible branch fully dominant from iteration zero.
- Retain the non-duplicating responsibility-aware residual penalty where useful, but do not assume detached responsibility removes gauge freedom.
- Test robust/localized residual regularization if W9 attributes noise to free-residual outliers.
- Bound or penalize implausible residual trajectories only through mechanism-specific evidence, not through a global prune.
- Keep off-band energy and static-region response visible in every report.

A weaker residual is not automatically better. Selection requires both component retention and adequate modeling of unrelated motion.

## 5. Model selection criteria

Rank residual variants by:

1. stable component amplitude, phase, and support;
2. small residual fundamental relative to component and uncertainty;
3. no component/residual cancellation or duplication;
4. static-region safety and low off-band trajectory noise;
5. held-out optical and independent 2D mode agreement;
6. membership stability across camera/time/seed/Gaussian bootstraps;
7. PSNR/SSIM and computational cost as secondary measures.

A residual that improves PSNR while removing the target from the controllable component fails H2's primary objective.

## 6. Verification and tests

- **Fixed-counterpart test:** trajectory updates cannot change responsibilities; membership updates cannot change trajectories.
- **Alternation equivalence:** zero iterations reproduce H1 exactly.
- **Outlier/null test:** robust outliers remain unassigned without being frozen or forced into the turbine component.
- **Visibility test:** hidden Gaussians report low direct evidence and do not receive unsupported high-confidence labels.
- **Component-theft test:** an injected shared fundamental remains in the component after each residual release unless the run is explicitly failed.
- **Cancellation test:** equal-and-opposite component/residual phasors are detected and rejected.
- **Paired-ablation test:** resolved configs differ only in residual structure/schedule.
- **Resume/provenance test:** checkpoint/resume preserves alternation state, responsibilities, residual schedule, and IDs.

## 7. Deliverables and stop conditions

**Deliverables:**

- alternating trajectory/membership optimizer with audit ledger;
- visibility-aware null/outlier responsibility updates;
- delayed native/low-rank/sparse-control residual implementations or adapters;
- paired H2 ablation report and selected residual role;
- regression tests for gauge stability, branch attribution, and resume.

**Stop conditions:** amplitude/support runaway, residual target theft/cancellation, unsupported membership from neighborhood smoothing, static-region motion, or non-paired ablations blocks W14 and any increase in model order.
